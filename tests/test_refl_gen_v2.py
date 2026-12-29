"""Unit tests for handoff-free `ReflSharpNetV2` and `goes_v2_live` parity."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pipeline.plains import echo_scores
from pipeline.plains.goes_v2_live import encode_bt_u8
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Core, NeuralAtmosV2Grid, decode_goes_ctx
from pipeline.plains.refl_gen import CLEAR_DBZ, DBZ_SCALE, MIN_DBZ
from pipeline.plains.refl_gen_v2 import (
    ATMOS_PHYS_KEYS,
    COND_V2_CH,
    SCALAR_V2_DIM,
    ReflFlowNetV2,
    ReflSharpNetV2,
    advect_f00_radar,
    build_cond_channels_v2,
    continuous_support_v2,
    eval_v2_gate_metrics,
    extract_atmos_v2_physics,
    false_alarm_penalty_loss,
    make_scalar_cond_v2,
    radar_decay_weight,
    run_conus_tiles_v2,
    sample_atmos_v2_physics_tile,
)
from pipeline.plains.train_refl_gen_v2 import cmd_smoke as refl_v2_smoke


class ReflGenV2Tests(unittest.TestCase):
    def test_not_in_echo_scores_dependencies(self) -> None:
        self.assertNotIn("refl_gen_v2", echo_scores.DEPENDENCIES)
        self.assertNotIn("train_refl_gen_v2", echo_scores.DEPENDENCIES)
        self.assertNotIn("goes_v2_live", echo_scores.DEPENDENCIES)

    def test_continuous_decay_no_cliffs(self) -> None:
        # Check smoothness across F03->F04 and F12->F13 (no binary jump!)
        ws = [radar_decay_weight(h) for h in range(1, 25)]
        for i in range(len(ws) - 1):
            self.assertGreater(ws[i], ws[i + 1])
            self.assertLess(abs(ws[i] - ws[i + 1]), 0.25)
        self.assertAlmostEqual(radar_decay_weight(4.0), math.exp(-1.0), places=6)

        s3 = make_scalar_cond_v2(3.0, 12.0, 100.0)
        s4 = make_scalar_cond_v2(4.0, 12.0, 100.0)
        s12 = make_scalar_cond_v2(12.0, 12.0, 100.0)
        s13 = make_scalar_cond_v2(13.0, 12.0, 100.0)
        self.assertEqual(s3.shape, (SCALAR_V2_DIM,))
        self.assertLess(float(np.abs(s4 - s3).max()), 0.20)
        self.assertLess(float(np.abs(s13 - s12).max()), 0.05)

    def test_dry_air_stays_strictly_clear_and_storm_passes(self) -> None:
        h, w = 128, 128
        dry_dbz = np.full((h, w), CLEAR_DBZ, dtype=np.float32)
        z = np.zeros((h, w), dtype=np.float32)
        atmos = {k: z for k in ATMOS_PHYS_KEYS}
        cond_dry = build_cond_channels_v2(
            dry_dbz, 12.0, z, z, z, np.full((h, w), 70.0, np.float32),
            np.full((h, w), 35.0, np.float32), z, z, np.full((h, w), 1016.0, np.float32), atmos,
        )
        self.assertEqual(cond_dry.shape, (COND_V2_CH, h, w))
        sup_dry = continuous_support_v2(torch.from_numpy(cond_dry)[None])
        self.assertEqual(float(sup_dry.max()), 0.0)

        model = ReflSharpNetV2(widths=(16, 24, 32, 48)).eval()
        sc = make_scalar_cond_v2(12.0, 12.0, 120.0)
        out_dry, st_dry = run_conus_tiles_v2(model, cond_dry, sc, z, batch_size=2)
        self.assertEqual(st_dry.active_tiles, 0)
        self.assertTrue((out_dry == CLEAR_DBZ).all())

        # Active storm patch should activate continuous support smoothly
        wet_dbz = dry_dbz.copy()
        wet_dbz[40:80, 40:80] = 38.0
        pop = np.zeros((h, w), dtype=np.float32)
        pop[40:80, 40:80] = 0.75
        rate = np.zeros((h, w), dtype=np.float32)
        rate[40:80, 40:80] = 0.30
        atmos_wet = dict(atmos)
        atmos_wet["wet_logit_p"] = pop
        atmos_wet["sat700_p85"] = pop
        cond_f12 = build_cond_channels_v2(
            wet_dbz, 12.0, pop, rate, pop * 0.4, np.full((h, w), 68.0, np.float32),
            np.full((h, w), 64.0, np.float32), z, z, np.full((h, w), 1004.0, np.float32), atmos_wet,
        )
        cond_f13 = build_cond_channels_v2(
            wet_dbz, 13.0, pop, rate, pop * 0.4, np.full((h, w), 68.0, np.float32),
            np.full((h, w), 64.0, np.float32), z, z, np.full((h, w), 1004.0, np.float32), atmos_wet,
        )
        diff = float(np.abs(cond_f13 - cond_f12).max())
        self.assertLess(diff, 0.02)
        out_wet, st_wet = run_conus_tiles_v2(model, cond_f12, sc, z, batch_size=2)
        self.assertGreater(st_wet.active_tiles, 0)
        self.assertTrue(np.isfinite(out_wet).all())
        self.assertTrue((out_wet[0:10, 0:10] == CLEAR_DBZ).all())
        self.assertGreater(float(out_wet[50:70, 50:70].max()), MIN_DBZ)

    def test_advection_shifts_echo_and_goes_roundtrip(self) -> None:
        arr = np.full((32, 32), CLEAR_DBZ, dtype=np.float32)
        arr[10:15, 8:13] = 40.0
        adv = advect_f00_radar(arr, np.full((32, 32), 3.0, np.float32), np.zeros((32, 32), np.float32))
        self.assertGreater(float(adv[12, 13]), 35.0)
        self.assertEqual(float(adv[12, 8]), CLEAR_DBZ)

        # GOES uint8 encode/decode parity (zero missing sentinel)
        bt = np.array([[[np.nan, 200.0, 233.0, 270.0, 310.0]]], dtype=np.float32)
        bt6 = np.repeat(bt, 6, axis=0)
        u8 = encode_bt_u8(bt6)
        self.assertEqual(int(u8[0, 0, 0]), 0)
        ctx = decode_goes_ctx(u8[None])[0]
        self.assertEqual(ctx.shape, (7, 1, 5))
        self.assertEqual(float(ctx[6, 0, 0]), 0.0)
        self.assertEqual(float(ctx[6, 0, 3]), 1.0)
        self.assertTrue(np.isfinite(ctx).all())

    def test_extract_and_sample_atmos_v2_physics(self) -> None:
        grid = NeuralAtmosV2Grid(nx=32, ny=24, dx_m=84000.0, dy_m=84000.0)
        core = NeuralAtmosV2Core(grid=grid, widths=(16, 24, 32, 48)).eval()
        s0 = torch.randn(2, 27, 24, 32)
        s0[:, 5] = s0[:, 5].abs().clamp(0.0, 2.0)
        ctx = torch.randn(2, 30, 24, 32)
        wl = torch.randn(2, 1, 24, 32)
        sl = torch.randn(2, 2, 24, 32)
        phys = extract_atmos_v2_physics(core, s0, ctx, wl, sl)
        self.assertEqual(tuple(phys.shape), (2, len(ATMOS_PHYS_KEYS), 24, 32))
        self.assertTrue(torch.isfinite(phys).all())
        # Probability channels [1, 2, 3] strictly in (0, 1); tanh diagnostics in [-1, 1]
        for ci in (1, 2, 3):
            self.assertGreaterEqual(float(phys[:, ci].min()), 0.0)
            self.assertLessEqual(float(phys[:, ci].max()), 1.0)
        for ci in (4, 6, 7, 8, 9, 12, 13):
            self.assertGreaterEqual(float(phys[:, ci].min()), -1.0001)
            self.assertLessEqual(float(phys[:, ci].max()), 1.0001)

        tlon = np.full((32, 32), -97.0, dtype=np.float32)
        tlat = np.full((32, 32), 38.0, dtype=np.float32)
        sampled = sample_atmos_v2_physics_tile(phys[0].numpy(), grid, tlon, tlat)
        self.assertEqual(set(sampled.keys()), set(ATMOS_PHYS_KEYS))
        for k, v in sampled.items():
            self.assertEqual(v.shape, (32, 32), msg=k)
            self.assertTrue(np.isfinite(v).all(), msg=k)

    def test_false_alarm_penalty_and_gate_metrics(self) -> None:
        tgt = torch.full((1, 1, 32, 32), -0.5)
        tgt[:, :, 12:20, 12:20] = 35.0 / DBZ_SCALE
        valid = torch.ones_like(tgt)
        pred_clean = tgt.clone()
        pred_noisy = tgt.clone()
        pred_noisy[:, :, 0:10, 0:10] = 28.0 / DBZ_SCALE
        pen_clean = float(false_alarm_penalty_loss(pred_clean, tgt, valid))
        pen_noisy = float(false_alarm_penalty_loss(pred_noisy, tgt, valid))
        self.assertGreater(pen_noisy, pen_clean + 0.05)

        # Gate metrics verify exact FAR, extra false/1k clear, and F03->F04/F12->F13 continuity
        leads = np.array([3, 4, 12, 13], dtype=np.int16)
        n = len(leads)
        t_np = np.full((n, 32, 32), CLEAR_DBZ, dtype=np.float32)
        t_np[:, 10:20, 10:20] = 30.0
        p_good = t_np.copy()
        p_bad = t_np.copy()
        p_bad[:, 0:6, 0:6] = 25.0
        conds = np.zeros((n, COND_V2_CH, 32, 32), dtype=np.float32)
        valids = np.ones((n, 32, 32), dtype=bool)
        gm = eval_v2_gate_metrics(p_bad, t_np, valids, conds, leads, ref_preds=p_good)
        self.assertGreater(gm["bands"]["all"]["far_20"], 0.2)
        self.assertGreater(gm["bands"]["all"]["extra_false_per_1k_clear"], 30.0)
        self.assertIn("f03_to_f04_ge20_delta", gm["continuity"])
        self.assertIn("f12_to_f13_ge20_delta", gm["continuity"])

    def test_flow_v2_and_smoke(self) -> None:
        flow = ReflFlowNetV2(widths=(16, 24, 32, 48))
        cond = torch.zeros(1, COND_V2_CH, 32, 32)
        cond[:, 0, 8:24, 8:24] = 0.5
        cond[:, 4] = 0.6
        sc = torch.from_numpy(make_scalar_cond_v2(2.0, 12.0, 150.0))[None]
        out = flow.sample_flow(cond, sc, steps=2)
        self.assertEqual(tuple(out.shape), (1, 1, 32, 32))
        self.assertTrue(torch.isfinite(out).all())
        refl_v2_smoke()


if __name__ == "__main__":
    unittest.main()
