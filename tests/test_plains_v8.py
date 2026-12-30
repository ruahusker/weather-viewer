"""Unit tests for Wave 2 `PlainsNet-v8` (`core21_v8`) and live sensor readers."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import atms_v2_live, f00_refl_v2_live
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Analyzer, NeuralAtmosV2Grid
from pipeline.plains.neural_atmos_v3 import (
    NeuralAtmosV3Core,
    decode_atms_ctx,
    decode_f00_refl_ctx,
)
from pipeline.plains.network import batch
from pipeline.plains.plains_v8 import (
    KNOT_LEADS_V8,
    NA_V3_CHANNELS,
    PlainsNetV8,
    build_na_v3_inputs_from_arrays,
    load_v8_checkpoint,
    rollout_na_v3_knots,
    save_v8_checkpoint,
)
from pipeline.plains.records import Window
from pipeline.plains.training import build


class TestPlainsV8AndLiveReaders(unittest.TestCase):
    def test_f00_refl_live_encode_decode_matches_v3(self) -> None:
        dbz = np.array([[0.0, 5.0, 35.0, 75.0]], dtype=np.float32)
        u8 = f00_refl_v2_live.encode_dbz_u8(dbz)
        self.assertEqual(int(u8[0, 0]), 0)
        self.assertEqual(int(u8[0, 1]), 1)
        self.assertEqual(int(u8[0, 3]), 255)
        dec = f00_refl_v2_live.decode_dbz_u8(u8)
        self.assertTrue(np.isnan(dec[0, 0]))
        self.assertAlmostEqual(float(dec[0, 2]), 35.0, delta=0.35)

        mask = np.full_like(u8, 255)
        stacked = np.stack((u8, mask), axis=0)[None]  # (1, 2, 1, 4)
        ctx = decode_f00_refl_ctx(torch.from_numpy(stacked))
        self.assertEqual(tuple(ctx.shape), (1, 2, 1, 4))
        self.assertTrue(torch.isfinite(ctx).all())
        self.assertAlmostEqual(float(ctx[0, 0, 0, 0]), 0.0, places=5)
        self.assertGreater(float(ctx[0, 0, 0, 2]), 0.5)
        self.assertTrue(torch.equal(ctx[0, 1], torch.ones_like(ctx[0, 1])))

    def test_atms_live_encode_decode_matches_v3(self) -> None:
        bt = np.array([[np.nan, 150.0, 255.0, 310.0]], dtype=np.float32)
        u8_bt = atms_v2_live.encode_bt_u8(bt)
        self.assertEqual(int(u8_bt[0, 0]), 0)
        self.assertEqual(int(u8_bt[0, 1]), 1)
        self.assertEqual(int(u8_bt[0, 3]), 255)
        dec_bt = atms_v2_live.decode_bt_u8(u8_bt)
        self.assertTrue(np.isnan(dec_bt[0, 0]))
        self.assertAlmostEqual(float(dec_bt[0, 2]), 255.0, delta=0.7)

        age = np.array([[0.0, 0.5, 4.0, 8.0, 9.0]], dtype=np.float32)
        u8_age = atms_v2_live.encode_age_u8(age)
        self.assertEqual(int(u8_age[0, 0]), 0)
        self.assertGreater(int(u8_age[0, 1]), 0)
        self.assertEqual(int(u8_age[0, 3]), 254)
        self.assertEqual(int(u8_age[0, 4]), 0)

        ch6 = np.zeros((1, 6, 1, 4), dtype=np.uint8)
        for bi in range(5):
            ch6[0, bi] = u8_bt
        ch6[0, 5] = u8_age[0, :4]
        ctx = decode_atms_ctx(torch.from_numpy(ch6))
        self.assertEqual(tuple(ctx.shape), (1, 7, 1, 4))
        self.assertTrue(torch.isfinite(ctx).all())
        self.assertEqual(float(ctx[0, 6, 0, 0]), 0.0)
        self.assertEqual(float(ctx[0, 6, 0, 2]), 1.0)

    def test_v3_inputs_rollout_38_buoys_and_missing_sensors(self) -> None:
        grid = NeuralAtmosV2Grid(nx=64, ny=48, dx_m=126000.0, dy_m=126000.0)
        n_s, n_r, n_as, n_ar, n_b = 12, 6, 4, 2, 38
        s_ll = np.column_stack((np.linspace(-120, -75, n_s), np.linspace(30, 48, n_s))).astype(np.float32)
        r_ll = np.column_stack((np.linspace(-118, -77, n_r), np.linspace(32, 46, n_r))).astype(np.float32)
        as_ll = np.column_stack((np.linspace(-150, -90, n_as), np.linspace(58, 66, n_as))).astype(np.float32)
        ar_ll = np.array([[-147.8, 64.8], [-114.4, 62.5]], dtype=np.float32)
        b_ll = np.column_stack((np.linspace(-145, -66, n_b), np.linspace(26, 48, n_b))).astype(np.float32)

        an = NeuralAtmosV2Analyzer(
            np.concatenate((s_ll, as_ll), axis=0),
            np.concatenate((r_ll, ar_ll), axis=0),
            buoy_lonlat=b_ll,
            grid=grid,
        )
        s_cfg = {k: torch.from_numpy(v) for k, v in an.make_extra_sample(s_ll).items()}
        r_cfg = {k: torch.from_numpy(v) for k, v in an.make_extra_sample(r_ll).items()}
        core = NeuralAtmosV3Core(grid=grid, widths=(16, 24, 32, 40, 48), cond_dim=32).eval().requires_grad_(False)

        bsz = 1
        kw = {
            "s0": np.full((bsz, n_s, 9), 50.0, dtype=np.float32),
            "sm1": np.full((bsz, n_s, 9), 49.0, dtype=np.float32),
            "sm2": np.full((bsz, n_s, 9), 48.0, dtype=np.float32),
            "sm3": np.full((bsz, n_s, 9), 47.0, dtype=np.float32),
            "sm6": np.full((bsz, n_s, 9), 46.0, dtype=np.float32),
            "u0": np.zeros((bsz, n_r, 8, 5), dtype=np.float32),
            "um1": np.zeros((bsz, n_r, 8, 5), dtype=np.float32),
            "a0": np.full((bsz, n_as, 6), 10.0, dtype=np.float32),
            "a3": np.full((bsz, n_as, 6), 10.0, dtype=np.float32),
            "a6": np.full((bsz, n_as, 6), 10.0, dtype=np.float32),
            "ar0": np.zeros((bsz, n_ar, 2, 3), dtype=np.float32),
            "ar1": np.zeros((bsz, n_ar, 2, 3), dtype=np.float32),
            "b0": np.full((bsz, n_b, 5), 1012.0, dtype=np.float32),
            "bm3": np.full((bsz, n_b, 5), 1013.0, dtype=np.float32),
            "bm6": np.full((bsz, n_b, 5), 1014.0, dtype=np.float32),
        }
        kw["s0"][..., 6] = 13.25
        kw["sm3"][..., 6] = 12.25
        kw["sm6"][..., 6] = 11.25
        kw["s0"][..., 8] = 0.0
        kw["sm1"][..., 8] = 0.0
        kw["sm2"][..., 8] = 0.0
        kw["a0"][..., 0] = 1010.0
        kw["a3"][..., 0] = 1010.0
        kw["a6"][..., 0] = 1010.0
        kw["b0"][..., 1:5] = 5.0
        kw["bm3"][..., 1:5] = 5.0
        kw["bm6"][..., 1:5] = 5.0

        goes_u8 = np.full((bsz, 6, grid.ny, grid.nx), 120, dtype=np.uint8)
        refl_u8 = np.full((bsz, 2, grid.ny, grid.nx), 100, dtype=np.uint8)
        atms_u8 = np.full((bsz, 6, grid.ny, grid.nx), 140, dtype=np.uint8)

        s0_t, ctx_t = build_na_v3_inputs_from_arrays(an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, **kw)
        sk, rk, phys = rollout_na_v3_knots(
            core, s_cfg, r_cfg, s0_t, ctx_t, torch.tensor([12]), (0, 3, 6), short_1h_until=3, return_phys=True
        )
        self.assertEqual(tuple(sk.shape), (1, 3, n_s, NA_V3_CHANNELS))
        self.assertEqual(tuple(rk.shape), (1, 3, n_r, NA_V3_CHANNELS))
        self.assertEqual(phys.shape, (3, 14, grid.ny, grid.nx))
        self.assertEqual(phys.dtype, np.float16)
        self.assertTrue(torch.isfinite(sk).all() and torch.isfinite(rk).all())
        self.assertTrue(np.isfinite(phys).all())

        # Graceful fallback when all three satellite/radar sensors are None
        s0_n, ctx_n = build_na_v3_inputs_from_arrays(an, goes_u8=None, refl_u8=None, atms_u8=None, **kw)
        sk_n, rk_n = rollout_na_v3_knots(core, s_cfg, r_cfg, s0_n, ctx_n, torch.tensor([12]), (0, 3, 6), short_1h_until=3)
        self.assertTrue(torch.isfinite(sk_n).all() and torch.isfinite(rk_n).all())

    def test_plains_v8_forward_and_checkpoint_roundtrip(self) -> None:
        from pipeline.plains import arctic, buoys
        from pipeline.plains.archive import catalog
        from pipeline.plains.observations import LEVELS, SURFACE, UPPER
        from pipeline.plains.records import coordinates

        sites = catalog()
        coords = coordinates(sites["surface"])
        radios = coordinates(sites["balloons"])
        a_meta = arctic.load_stations()
        as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
        ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
        n_s, n_r = len(coords), len(radios)
        normals = np.zeros((n_s, 2, 19), dtype=np.float32)
        mslp_normals = np.zeros((n_s, 19), dtype=np.float32)
        alt_a = np.ones(n_s, dtype=np.float32)
        alt_b = np.zeros(n_s, dtype=np.float32)

        base = build(normals, depth=2, dropout=0.0, upstream=True, adaptive=True, evolve=True)
        model = PlainsNetV8(base, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, buoy_dropout=0.0, na_dropout=0.0, raob_drop=0.0, full_arctic_drop=0.0).eval()
        bsz, n_l, n_q = 2, 3, 16
        leads = np.broadcast_to(np.array([3, 6, 12], dtype=np.int64)[None], (bsz, n_l))
        win = Window(
            hours=np.array([100, 106], dtype=np.int64),
            surface=np.zeros((bsz, 7, n_s, len(SURFACE)), dtype=np.float32),
            upper=np.zeros((bsz, 3, n_r, len(LEVELS), len(UPPER)), dtype=np.float32),
        )
        bat = batch(win, leads)
        bseq = torch.zeros((bsz, len(buoys.LAGS), len(buoys.STATIONS), 5), dtype=torch.float32)
        q = torch.arange(n_q, dtype=torch.long)
        sk = torch.zeros((bsz, len(KNOT_LEADS_V8), n_q, NA_V3_CHANNELS), dtype=torch.float32)
        rk = torch.zeros((bsz, len(KNOT_LEADS_V8), n_r, NA_V3_CHANNELS), dtype=torch.float32)
        with torch.inference_mode():
            f1, a1 = model(bat, bseq, q, sk, rk)
        self.assertEqual(tuple(f1.shape), (bsz, n_l, n_q, 18))
        self.assertTrue(torch.isfinite(f1).all() and torch.isfinite(a1).all())

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "v8.pt"
            meta = {"depth": 2, "dropout": 0.0, "upstream": True, "adaptive": True, "evolve": True}
            save_v8_checkpoint(model, ckpt, meta)
            loaded, lmeta = load_v8_checkpoint(ckpt, normals, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords)
            self.assertEqual(lmeta["depth"], 2)
            with torch.inference_mode():
                f2, a2 = loaded(bat, bseq, q, sk, rk)
            self.assertTrue(torch.allclose(f1, f2, atol=1e-5))
            self.assertTrue(torch.allclose(a1, a2, atol=1e-5))

    def test_echo_scores_dependencies_untouched(self) -> None:
        from pipeline.plains import echo_scores

        deps = set(echo_scores.DEPENDENCIES)
        self.assertEqual(len(deps), 22)
        res = subprocess.run(["git", "diff", "--name-only", "HEAD"], capture_output=True, text=True, check=True)
        changed = {line.strip() for line in res.stdout.splitlines() if line.strip()}
        self.assertEqual(changed & deps, set())


if __name__ == "__main__":
    unittest.main()
