"""Unit tests for standalone observation-only `pipeline.plains.refl_gen`."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
import torch

from pipeline.plains.refl_gen import (
    CLEAR_DBZ,
    CLEAR_VAL,
    COND_CH,
    SCALAR_DIM,
    TILE,
    AdvectedNoise,
    ReflFlowNet,
    ReflSharpNet,
    aggregate_tile_stats,
    correlated_noise_torch,
    coverage_calibration_loss,
    despeckle_input_dbz,
    despeckle_output_dbz,
    dry_envelope_mask,
    eval_tile_stats,
    make_scalar_cond,
    run_conus_tiles,
    smooth_prior_from_env,
)


class ReflGenTests(unittest.TestCase):
    def test_models_shapes_params_and_dry_guardrail(self) -> None:
        torch.manual_seed(0)
        flow = ReflFlowNet()
        sharp = ReflSharpNet()
        n_flow = sum(p.numel() for p in flow.parameters())
        n_sharp = sum(p.numel() for p in sharp.parameters())
        self.assertLess(n_flow, 600_000)
        self.assertLess(n_sharp, 600_000)

        cond = torch.zeros(2, COND_CH, TILE, TILE)
        cond[:, 0] = 0.35
        cond[:, 1] = 0.25
        cond[:, 2] = 0.50
        cond[:, 4] = 0.60
        sc = torch.from_numpy(np.stack([make_scalar_cond(6, 1.0, 18, 150), make_scalar_cond(36, 0.0, 6, 20)]))
        out_f = flow.sample_flow(cond, sc, steps=4)
        out_s = sharp.sample(cond, sc)
        self.assertEqual(tuple(out_f.shape), (2, 1, TILE, TILE))
        self.assertEqual(tuple(out_s.shape), (2, 1, TILE, TILE))
        self.assertTrue(torch.isfinite(out_f).all())
        self.assertTrue(torch.isfinite(out_s).all())

        # All-clear input MUST produce 100% clear air (CLEAR_VAL)
        dry_cond = torch.zeros(2, COND_CH, TILE, TILE)
        out_fd = flow.sample_flow(dry_cond, sc, steps=4)
        out_sd = sharp.sample(dry_cond, sc)
        self.assertTrue(torch.allclose(out_fd, torch.full_like(out_fd, CLEAR_VAL)))
        self.assertTrue(torch.allclose(out_sd, torch.full_like(out_sd, CLEAR_VAL)))

    def test_advected_noise_determinism_and_variance(self) -> None:
        a = AdvectedNoise(seed=12345, height=96, width=96)
        b = AdvectedNoise(seed=12345, height=96, width=96)
        self.assertTrue(np.allclose(a.field, b.field))
        self.assertAlmostEqual(float(a.field.std()), 1.0, delta=0.05)
        f1 = a.step(2.0, 1.0, rho=0.88).copy()
        f2 = b.step(2.0, 1.0, rho=0.88).copy()
        self.assertTrue(np.allclose(f1, f2))
        self.assertAlmostEqual(float(f1.std()), 1.0, delta=0.05)

    def test_metrics_exact_and_blur_detection(self) -> None:
        obs = np.full((TILE, TILE), CLEAR_DBZ, dtype=np.float32)
        for yy, xx in ((32, 32), (34, 48), (48, 36), (50, 52), (66, 40), (68, 56)):
            obs[yy : yy + 6, xx : xx + 5] = 46.0
        valid = np.ones((TILE, TILE), dtype=bool)
        exact = aggregate_tile_stats([eval_tile_stats(obs, obs, valid)])
        self.assertEqual(exact["ge20"]["csi"], 1.0)
        self.assertEqual(exact["ge20"]["edge_ratio"], 1.0)
        self.assertEqual(exact["ge20"]["fss"]["33km"], 1.0)
        self.assertEqual(exact["psd_mae"], 0.0)

        blurred = cv2.GaussianBlur(np.maximum(obs, 0.0), (15, 15), sigmaX=4.0)
        blurred = np.where(blurred >= 5.0, blurred, CLEAR_DBZ)
        bm = aggregate_tile_stats([eval_tile_stats(blurred, obs, valid)])
        self.assertLess(bm["ge35"]["edge_ratio"], 0.5)
        self.assertLess(bm["psd_highfreq_ratio_err"], -1.0)

    def test_run_conus_tiles_skips_dry_tiles(self) -> None:
        model = ReflSharpNet()
        h, w = 224, 320
        cond = np.zeros((COND_CH, h, w), dtype=np.float32)
        cond[0, 20:60, 30:70] = 0.45
        cond[1, 20:60, 30:70] = 0.30
        cond[2, 20:60, 30:70] = 0.55
        cond[4, 20:60, 30:70] = 0.75
        z0 = AdvectedNoise(seed=9, height=h, width=w).field
        sc = make_scalar_cond(18, 0.0, 12, 200)
        out, st = run_conus_tiles(model, cond, sc, z0, stride=96)
        self.assertEqual(out.shape, (h, w))
        self.assertGreater(st.total_tiles, st.active_tiles)
        self.assertGreater(st.active_tiles, 0)
        # Far dry corner must be exact clear air
        self.assertTrue(np.all(out[180:, 260:] == CLEAR_DBZ))

    def test_correlated_noise_and_coverage_loss(self) -> None:
        torch.manual_seed(0)
        z = correlated_noise_torch((4, 1, TILE, TILE), "cpu")
        self.assertEqual(tuple(z.shape), (4, 1, TILE, TILE))
        self.assertTrue(torch.isfinite(z).all())
        self.assertAlmostEqual(float(z.mean()), 0.0, delta=0.05)
        self.assertAlmostEqual(float(z.std()), 1.0, delta=0.05)

        t = torch.full((2, 1, TILE, TILE), -0.15)
        t[:, :, 20:50, 20:50] = 0.72
        v = torch.ones_like(t)
        zero_loss = coverage_calibration_loss(t, t, v)
        bad_loss = coverage_calibration_loss(torch.full_like(t, -0.15), t, v)
        self.assertLess(float(zero_loss), float(bad_loss))

    def test_clutter_despeckle_and_no_dilation(self) -> None:
        raw = np.full((64, 64), CLEAR_DBZ, dtype=np.float32)
        raw[10, 10] = 18.0
        raw[20, 20] = 14.0
        raw[20, 21] = 14.0
        clean = despeckle_input_dbz(raw)
        self.assertTrue(np.all(clean == CLEAR_DBZ))

        # Tight dry envelope must NOT dilate a single pixel into a 33 km wet blob
        cond = torch.zeros(1, COND_CH, TILE, TILE)
        cond[0, 0, 64, 64] = 12.0 / 65.0
        cond[0, 2, 59:70, 59:70] = 12.0 / 65.0  # simulated r_max dilation
        cond[0, 13] = 1.0
        wet = dry_envelope_mask(cond)
        self.assertEqual(int(wet.sum().item()), 1)

        # Output island despeckle drops weak 4-px fleck but preserves intense 4-px storm core
        out_in = np.full((64, 64), CLEAR_DBZ, dtype=np.float32)
        out_in[10:12, 10:12] = 14.0
        out_in[30:32, 30:32] = 42.0
        out_cl = despeckle_output_dbz(out_in, min_area=12, keep_peak_dbz=22.0)
        self.assertTrue(np.all(out_cl[10:12, 10:12] == CLEAR_DBZ))
        self.assertTrue(np.all(out_cl[30:32, 30:32] == 42.0))

    def test_smooth_prior_from_env(self) -> None:
        pop = np.array([[0.0, 0.3, 0.85]], dtype=np.float32)
        rate = np.array([[0.0, 0.05, 0.40]], dtype=np.float32)
        th = np.array([[0.0, 0.0, 0.60]], dtype=np.float32)
        p = smooth_prior_from_env(pop, rate, th)
        self.assertEqual(float(p[0, 0]), CLEAR_DBZ)
        self.assertGreater(float(p[0, 2]), float(p[0, 1]))

    def test_companion_end_to_end_cpu(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from pipeline.plains.domain import mask as domain_mask
        from pipeline.plains.refl_gen import ReflGenCompanion

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            m = ReflSharpNet()
            torch.save({"model": m.state_dict()}, folder / "sharp_best.pt")
            (folder / "config.json").write_text(json.dumps({
                "version": "refl-gen-v1", "noise_scale": 0.65, "rho": 0.88, "stride": 96, "batch_size": 8,
            }))
            comp = ReflGenCompanion(folder, {"version": "test"}, {}, seed=123)
            n = int(domain_mask().sum())
            w = np.zeros((n, 18), dtype=np.float32)
            w[:, 0] = 65.0
            w[:, 1] = 58.0
            w[:50000, 10] = 0.75
            w[:50000, 11] = 0.25
            w[:50000, 13] = 0.40
            u = np.zeros((n, 8, 5), dtype=np.float32)
            u[:, 1, 0] = 10.0
            u[:, 3, 0] = -12.0
            u[:, 2, 2] = 20.0
            out6 = comp.apply(6, 499500, w, u, smooth_refl=np.full(n, -32.0, dtype=np.float32))
            out24 = comp.apply(24, 499500, w, u)
            for out in (out6, out24):
                self.assertEqual(out.shape, (n,))
                self.assertTrue(np.isfinite(out).all())
                self.assertTrue(np.all((out == CLEAR_DBZ) | ((out >= 5.0) & (out <= 75.0))))


if __name__ == "__main__":
    unittest.main()
