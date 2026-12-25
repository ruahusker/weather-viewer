"""Unit tests for 3DEP SpatialDownscaler and QPFDistNet."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.qpf_dist import (
    N_CLASSES,
    N_THR,
    THRESHOLDS,
    QPFDistNet,
    exceedance_probs,
    load_checkpoint as load_qpf,
    qpf_dist_loss,
    reconstruct_amount,
    reconstruct_amount_v2,
    save_checkpoint as save_qpf,
)
from pipeline.plains.spatial_downscale import (
    FEATURES,
    LIMIT_T,
    LIMIT_TD,
    SpatialDownscaler,
    apply_correction,
    assemble_features,
    build_station_terrain_table,
    compute_terrain_descriptors,
    load_checkpoint as load_sd,
    save_checkpoint as save_sd,
)


class SpatialAndQPFTests(unittest.TestCase):
    def test_terrain_descriptors_flat_vs_valley(self) -> None:
        flat = np.full((32, 32), 500.0, dtype=np.float32)
        df = compute_terrain_descriptors(flat)
        self.assertAlmostEqual(float(np.abs(df["tpi_6km"]).max()), 0.0, places=4)
        self.assertAlmostEqual(float(df["rough_9km"].max()), 0.0, places=4)

        # Carve a valley at center: TPI must be negative at valley bottom.
        valley = np.full((32, 32), 800.0, dtype=np.float32)
        valley[14:18, 14:18] = 400.0
        dv = compute_terrain_descriptors(valley)
        self.assertLess(float(dv["tpi_6km"][16, 16]), -50.0)
        # Roughness peaks along the valley wall [14, 16] rather than flat center.
        self.assertGreater(float(dv["rough_9km"][14, 16]), 10.0)

    def test_spatial_downscaler_bounded_and_preserves_td_le_t(self) -> None:
        rng = np.random.default_rng(11)
        ref_xy = rng.uniform(-100, 100, (20, 2)).astype(np.float32)
        ref_elev = rng.uniform(100, 1200, 20).astype(np.float32)
        q_xy = ref_xy[:5]
        z = np.zeros(5, dtype=np.float32)
        nb_idx, nb_w, static = build_station_terrain_table(
            q_xy, ref_elev[:5], z, z, z, z, z, z, z, ref_xy, ref_elev, skip_self=True
        )
        base = np.zeros((5, 10), dtype=np.float32)
        base[:, 0] = 60.0
        base[:, 1] = 59.0
        x = assemble_features(
            base,
            np.full((5, 12), 60.0, dtype=np.float32),
            np.full((5, 12), 55.0, dtype=np.float32),
            ref_elev[nb_idx],
            nb_w,
            static,
            np.full(5, -96.0, dtype=np.float32),
            np.full(5, 490000.0, dtype=np.float32),
            np.full(5, 12.0, dtype=np.float32),
        )
        self.assertEqual(x.shape, (5, FEATURES))
        self.assertTrue(np.isfinite(x).all())

        model = SpatialDownscaler(width=32, dropout=0.0).eval()
        with torch.inference_mode():
            d = model(torch.from_numpy(x)).numpy()
        self.assertTrue(np.all(np.abs(d[:, 0]) <= LIMIT_T + 1e-5))
        self.assertTrue(np.all(np.abs(d[:, 1]) <= LIMIT_TD + 1e-5))
        t_out, td_out = apply_correction(base[:, 0], base[:, 1], np.array([[ -2.0, 6.0 ]] * 5))
        self.assertTrue(np.all(td_out <= t_out))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sd.pt"
            save_sd(model, p, {"best_step": 5})
            loaded, meta = load_sd(p, "cpu")
            self.assertEqual(meta["best_step"], 5)
            with torch.inference_mode():
                torch.testing.assert_close(model(torch.from_numpy(x)), loaded(torch.from_numpy(x)))

    def test_qpf_dist_monotonic_loss_and_drizzle_suppression(self) -> None:
        model = QPFDistNet(width=64, dropout=0.0)
        x = torch.randn(32, 87)
        prior = torch.rand(32, 5) * 0.2
        logits, rate = model(x, prior)
        self.assertEqual(logits.shape, (32, N_CLASSES))
        self.assertEqual(rate.shape, (32,))
        p = exceedance_probs(logits)
        self.assertEqual(p.shape, (32, N_THR))
        self.assertTrue((p[:, :-1] >= p[:, 1:] - 1e-6).all())
        self.assertTrue((rate > 0).all())

        wet = torch.zeros(32)
        amt = torch.zeros(32)
        wet[:4] = 1.0
        amt[:4] = torch.tensor([0.02, 0.15, 0.45, 0.90])
        wet[30:] = float("nan")
        loss = qpf_dist_loss(logits, rate, wet, amt)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Verify drizzle suppression below wet_cutoff and heavy-tail recovery above.
        p_np = np.zeros((2, len(THRESHOLDS)), dtype=np.float32)
        p_np[0, 0] = 0.08  # low probability drizzle
        p_np[1, :] = [0.95, 0.90, 0.85, 0.75, 0.55, 0.40, 0.30, 0.18]
        r_np = np.array([0.05, 1.15], dtype=np.float32)
        out = reconstruct_amount(p_np, r_np, wet_cutoff=0.25, scale_factor=1.0)
        self.assertEqual(float(out[0]), 0.0)
        self.assertGreater(float(out[1]), 0.30)

        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "qpf.pt"
            save_qpf(model, path, {"step": 12})
            loaded, meta = load_qpf(path, "cpu")
            self.assertEqual(meta["step"], 12)
            with torch.inference_mode():
                torch.testing.assert_close(model(x, prior)[0], loaded(x, prior)[0])

    def test_reconstruct_amount_v2_zero_floor_smooth_gate(self) -> None:
        # 0: completely dry, 1: light snow marginal (p_wet=0.10), 2: heavy rain (p_wet=0.95)
        p_np = np.zeros((3, len(THRESHOLDS)), dtype=np.float32)
        p_np[0, 0] = 0.01
        p_np[1, 0] = 0.10
        p_np[1, 1] = 0.01
        p_np[2, :] = [0.95, 0.90, 0.85, 0.75, 0.55, 0.40, 0.30, 0.18]
        r_np = np.array([0.02, 0.02, 1.15], dtype=np.float32)
        # Pure unclipped expectation: no 0.01 in/hr floor on dry hours.
        pure = reconstruct_amount_v2(p_np, r_np, soft_lo=0.0, soft_hi=0.0, scale_factor=1.0)
        self.assertLess(float(pure[0]), 0.001)
        self.assertLess(float(pure[1]), 0.005)
        self.assertGreater(float(pure[2]), 0.30)
        # Smooth Hermite gate: zeroes out p_wet <= soft_lo, preserves marginal light wet, leaves heavy intact.
        gated = reconstruct_amount_v2(p_np, r_np, soft_lo=0.04, soft_hi=0.20, scale_factor=1.0)
        self.assertEqual(float(gated[0]), 0.0)
        self.assertGreater(float(gated[1]), 0.0)
        self.assertLess(float(gated[1]), float(pure[1]))
        self.assertAlmostEqual(float(gated[2]), float(pure[2]), places=5)

    def test_derive_surface_uses_optional_precip_rate_without_touching_pop(self) -> None:
        from pipeline.plains.products import Derive

        elev = np.zeros(2, dtype=np.float32)
        d_base = Derive(elev)
        d_qpf = Derive(elev)
        s0 = np.zeros((2, 18), dtype=np.float32)
        s0[:, 0] = 50.0
        s0[:, 1] = 40.0
        s0[:, 6] = 13.0
        d_base.surface(0, s0)
        d_qpf.surface(0, s0)

        s1 = s0.copy()
        s1[:, 10] = 0.40  # P(wet)
        s1[:, 11] = 0.10  # conditional rate -> base = 0.04 in
        override = np.array([0.12, 0.00], dtype=np.float32)
        h_base = d_base.surface(1, s1)
        h_qpf = d_qpf.surface(1, s1, precip_rate=override)

        np.testing.assert_allclose(h_base.fields["precip"], [0.04, 0.04], atol=1e-6)
        np.testing.assert_allclose(h_qpf.fields["precip"], [0.12, 0.00], atol=1e-6)
        np.testing.assert_allclose(h_qpf.fields["pop_1h"], h_base.fields["pop_1h"], atol=1e-6)
        np.testing.assert_allclose(h_qpf.fields["precip_total"], [0.12, 0.00], atol=1e-6)

    def test_qpf_companion_check_and_predict(self) -> None:
        import json
        from pipeline.plains import companions
        from pipeline.plains.conditions import QPFCompanion

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            parent.mkdir()
            (parent / "manifest.json").write_text('{"version":"base"}')
            parent_sha = companions.digest(parent / "manifest.json")

            rel = root / "fart-qpf-test"
            rel.mkdir()
            m = QPFDistNet(width=32, dropout=0.0).eval()
            save_qpf(m, rel / "qpf-1.pt", {"step": 1})
            save_qpf(m, rel / "qpf-2.pt", {"step": 2})
            cal = {"soft_lo": 0.06, "soft_hi": 0.12, "scale_factor": 1.6}
            (rel / "calibration_v13c.json").write_text(json.dumps(cal))
            extra_hashes = {fn: companions.digest(rel / fn) for fn in companions.EXTRA_FILES["qpf"]}
            ver = {
                "approved": True,
                "last_valid": 499000,
                "p_wet_brier_delta": 0.0,
                "parent": parent_sha,
                "files": extra_hashes,
                "calibration": cal,
                "gate_checks": {"g1": True, "g2": True},
            }
            (rel / "verification.json").write_text(json.dumps(ver))
            all_hashes = {**extra_hashes, "verification.json": companions.digest(rel / "verification.json")}
            manifest = {"version": rel.name, "kind": "qpf", "parent": parent_sha, "files": all_hashes}
            (rel / "manifest.json").write_text(json.dumps(manifest))
            pin = companions.digest(rel / "manifest.json")

            info, report = companions.check(rel, "qpf", parent, pin, now=499500)
            comp = QPFCompanion(rel, info, report)
            pred = comp.predict(np.random.randn(16, 87).astype(np.float32), np.random.rand(16, 5).astype(np.float32) * 0.2)
            self.assertEqual(pred.shape, (16,))
            self.assertTrue(np.isfinite(pred).all())
            self.assertTrue((pred >= 0.0).all() and (pred <= 8.0).all())


if __name__ == "__main__":
    unittest.main()
