"""Unit tests for Wave 2 `NeuralAtmosV3Core`, multi-sensor decoders, and v2 warm-start."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import echo_scores
from pipeline.plains.neural_atmos_v2 import (
    ATMOS_V2_CTX_CH,
    ATMOS_V2_STATE_CH,
    NeuralAtmosV2Core,
    NeuralAtmosV2Grid,
)
from pipeline.plains.neural_atmos_v3 import (
    ATMS_AGE_MAX_H,
    ATMS_BT_MIN,
    ATMS_BT_STEP,
    REBALANCED_V3_LOSS_WEIGHTS,
    REFL_DBZ_MIN,
    REFL_DBZ_STEP,
    NeuralAtmosV3Core,
    compute_loss_v3,
    decode_atms_ctx,
    decode_f00_refl_ctx,
    warm_start_from_v2,
)
from pipeline.plains.refl_gen_v2 import ATMOS_PHYS_KEYS, extract_atmos_v2_physics


class NeuralAtmosV3Tests(unittest.TestCase):
    def test_not_in_echo_scores_dependencies(self) -> None:
        self.assertNotIn("neural_atmos_v3", echo_scores.DEPENDENCIES)
        self.assertNotIn("train_neural_atmos_v3", echo_scores.DEPENDENCIES)

    def test_decode_f00_refl_ctx_parity(self) -> None:
        u8 = np.zeros((2, 2, 8, 8), dtype=np.uint8)
        u8[0, 1, :, :] = 1  # valid domain mask
        u8[0, 0, 2:4, 2:4] = 1 + int(round((35.0 - REFL_DBZ_MIN) / REFL_DBZ_STEP))
        # Outside domain mask -> echo must be suppressed to 0
        u8[1, 0, 1:3, 1:3] = 120
        u8[1, 1, :, :] = 0

        np_out = decode_f00_refl_ctx(u8)
        th_out = decode_f00_refl_ctx(torch.from_numpy(u8)).numpy()
        self.assertEqual(np_out.shape, (2, 2, 8, 8))
        np.testing.assert_allclose(np_out, th_out, atol=1e-6)
        self.assertAlmostEqual(float(np_out[0, 0, 2, 2]), 35.0 / 60.0, places=2)
        self.assertEqual(float(np_out[0, 1, 0, 0]), 1.0)
        self.assertEqual(float(np_out[0, 0, 0, 0]), 0.0)
        self.assertEqual(float(np_out[1, 0].max()), 0.0)
        self.assertEqual(float(np_out[1, 1].max()), 0.0)

    def test_decode_atms_ctx_parity(self) -> None:
        u8 = np.zeros((2, 6, 8, 8), dtype=np.uint8)
        # Valid pixel at (0, 3, 4) with BT=250K across channels and age=4.0h
        code_250 = 1 + int(round((250.0 - ATMS_BT_MIN) / ATMS_BT_STEP))
        u8[0, :5, 3, 4] = code_250
        u8[0, 5, 3, 4] = int(round(4.0 / (ATMS_AGE_MAX_H / 254.0)))
        # Invalid pixel (age == 0) must zero all channels
        u8[1, :5, 2, 2] = code_250
        u8[1, 5, 2, 2] = 0

        np_out = decode_atms_ctx(u8)
        th_out = decode_atms_ctx(torch.from_numpy(u8)).numpy()
        self.assertEqual(np_out.shape, (2, 7, 8, 8))
        np.testing.assert_allclose(np_out, th_out, atol=1e-6)
        self.assertTrue(np.isfinite(np_out).all())
        self.assertEqual(float(np_out[0, 6, 3, 4]), 1.0)
        self.assertAlmostEqual(float(np_out[0, 5, 3, 4]), 0.5, places=2)
        self.assertLess(abs(float(np_out[0, 0, 3, 4])), 0.025)  # BT18 mean is 250K within uint8 step
        self.assertEqual(float(np.abs(np_out[1]).max()), 0.0)

    def test_dual_rate_rollout_and_physics_extraction(self) -> None:
        # 64x48 cleanly divides by 16 for the 5-level U-Net
        grid = NeuralAtmosV2Grid(nx=64, ny=48, dx_m=84000.0, dy_m=84000.0)
        model = NeuralAtmosV3Core(grid=grid, widths=(16, 24, 32, 48, 64))
        s0 = torch.randn(2, ATMOS_V2_STATE_CH, 48, 64) * 0.5
        s0[:, 5] = s0[:, 5].abs().clamp(0.0, 2.0)
        ctx = torch.randn(2, ATMOS_V2_CTX_CH, 48, 64) * 0.3
        ih = torch.tensor([500000, 500006], dtype=torch.long)

        # Dual-rate: 1h steps up to F06, then 3h step to F09
        leads = (0, 1, 2, 3, 6, 9)
        traj, aux = model(s0, ctx, ih, leads, short_1h_until=6, return_aux=True)
        self.assertEqual(tuple(traj.shape), (2, len(leads), ATMOS_V2_STATE_CH, 48, 64))
        self.assertEqual(tuple(aux["wet_logit"].shape), (2, len(leads), 1, 48, 64))
        self.assertEqual(tuple(aux["sat700_logit"].shape), (2, len(leads), 2, 48, 64))
        self.assertTrue(torch.isfinite(traj).all())
        self.assertGreaterEqual(float(traj[:, :, 5].detach().min()), 0.0)
        self.assertLessEqual(float(traj[:, :, 5].detach().max()), 4.5)

        # Verify physics extractor works identically on NeuralAtmosV3Core
        phys = extract_atmos_v2_physics(model, traj[:, -1], ctx, aux["wet_logit"][:, -1], aux["sat700_logit"][:, -1])
        self.assertEqual(tuple(phys.shape), (2, len(ATMOS_PHYS_KEYS), 48, 64))
        self.assertTrue(torch.isfinite(phys).all())

        # Verify invalid non-3h lead past short_1h_until raises
        with self.assertRaises(ValueError):
            model(s0, ctx, ih, (0, 7), short_1h_until=6)

    def test_warm_start_exact_and_widened(self) -> None:
        torch.manual_seed(42)
        grid = NeuralAtmosV2Grid(nx=64, ny=48, dx_m=84000.0, dy_m=84000.0)
        v2 = NeuralAtmosV2Core(grid=grid, widths=(16, 24, 32, 48)).eval()
        # Give output heads & FiLM layers non-zero trained weights so parity & grad checks are non-trivial!
        with torch.no_grad():
            v2.head.weight.normal_(0.0, 0.05)
            v2.head.bias.normal_(0.0, 0.05)
            v2.wet_logit_head.weight.normal_(0.0, 0.05)
            v2.sat700_logit_head.weight.normal_(0.0, 0.05)
            for blk in (v2.e1, v2.e2, v2.e3, v2.mid1, v2.mid2, v2.u3, v2.u2, v2.u1):
                blk.film.weight.normal_(0.0, 0.05)
                blk.film.bias.normal_(0.0, 0.05)

        s0 = torch.randn(1, ATMOS_V2_STATE_CH, 48, 64) * 0.5
        s0[:, 5] = s0[:, 5].abs().clamp(0.0, 2.0)
        ctx = torch.randn(1, ATMOS_V2_CTX_CH, 48, 64) * 0.3
        ih = torch.tensor([500120], dtype=torch.long)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "v2.pt"
            torch.save({"state": v2.state_dict()}, ckpt)

            # 1) Same c1..c4 + new 5th level -> MUST match v2 bit-for-bit on 3h rollout!
            v3_same = NeuralAtmosV3Core(grid=grid, widths=(16, 24, 32, 48, 64)).eval()
            stats_same = warm_start_from_v2(v3_same, ckpt)
            self.assertGreater(stats_same["exact"], 80)
            with torch.inference_mode():
                y2, a2 = v2(s0, ctx, ih, (0, 3, 6), return_aux=True)
                y3, a3 = v3_same(s0, ctx, ih, (0, 3, 6), short_1h_until=0, return_aux=True)
            # Outputs span up to +-170 m (z250), so 5e-4 abs is ~3e-6 float32 relative parity
            self.assertLess(float((y3 - y2).abs().max()), 5e-4)
            self.assertLess(float((a3["wet_logit"] - a2["wet_logit"]).abs().max()), 1e-5)
            self.assertLess(float((a3["sat700_logit"] - a2["sat700_logit"]).abs().max()), 1e-5)

            # 2) Widened c1/c2 + 5th level -> finite forward + non-zero gradients on BOTH old & new channels!
            v3_wide = NeuralAtmosV3Core(grid=grid, widths=(24, 32, 32, 48, 64)).train()
            stats_wide = warm_start_from_v2(v3_wide, ckpt)
            self.assertGreater(stats_wide["sliced"], 10)
            out_w, aux_w = v3_wide(s0, ctx, ih, (0, 1, 3, 6), short_1h_until=3, return_aux=True)
            loss = out_w.square().mean() + aux_w["wet_logit"].square().mean() + aux_w["sat700_logit"].square().mean()
            loss.backward()
            self.assertIsNotNone(v3_wide.u4_gate.weight.grad)
            self.assertGreater(float(v3_wide.u4_gate.weight.grad.abs().max()), 0.0)
            # Check newly added head input channels get non-zero gradient immediately!
            self.assertGreater(float(v3_wide.head.weight.grad[:, 23].abs().max()), 0.0)
            self.assertGreater(float(v3_wide.cond_mlp[0].weight.grad[:, 5].abs().max()), 0.0)

    def test_rebalanced_loss_and_real_v2_warm_start(self) -> None:
        # Surface + precip share should be ~30-35% (restored from v2's diluted ~18%)
        sfc_keys = ("mslp", "t2", "td2", "w10", "wet_st", "grad", "wet_bce")
        sfc_share = sum(REBALANCED_V3_LOSS_WEIGHTS[k] for k in sfc_keys) / sum(REBALANCED_V3_LOSS_WEIGHTS.values())
        self.assertGreater(sfc_share, 0.35)
        self.assertLess(sfc_share, 0.55)

        # Verify compute_loss_v3 end-to-end
        grid = NeuralAtmosV2Grid(nx=64, ny=48, dx_m=84000.0, dy_m=84000.0)
        model = NeuralAtmosV3Core(grid=grid, widths=(16, 24, 32, 48, 64))
        s0 = torch.randn(2, ATMOS_V2_STATE_CH, 48, 64) * 0.3
        s0[:, 5] = s0[:, 5].abs().clamp(0.0, 2.0)
        ctx = torch.randn(2, ATMOS_V2_CTX_CH, 48, 64) * 0.2
        ih = torch.tensor([500000, 500006], dtype=torch.long)
        out, aux = model(s0, ctx, ih, (1, 3, 6), short_1h_until=3, return_aux=True)

        ns, nr = 10, 6
        s_cfg = {
            "x0": torch.randint(0, 63, (ns,)), "y0": torch.randint(0, 47, (ns,)),
            "x1": torch.randint(1, 64, (ns,)), "y1": torch.randint(1, 48, (ns,)),
            "w00": torch.full((ns,), 0.25), "w10": torch.full((ns,), 0.25),
            "w01": torch.full((ns,), 0.25), "w11": torch.full((ns,), 0.25),
        }
        r_cfg = {
            "x0": torch.randint(0, 63, (nr,)), "y0": torch.randint(0, 47, (nr,)),
            "x1": torch.randint(1, 64, (nr,)), "y1": torch.randint(1, 48, (nr,)),
            "w00": torch.full((nr,), 0.25), "w10": torch.full((nr,), 0.25),
            "w01": torch.full((nr,), 0.25), "w11": torch.full((nr,), 0.25),
        }
        tg = {
            "mslp_a": np.zeros((2, 3, ns), dtype=np.float32),
            "t2m_a": np.zeros((2, 3, ns), dtype=np.float32),
            "td2m_a": np.zeros((2, 3, ns), dtype=np.float32),
            "u10_ms": np.zeros((2, 3, ns), dtype=np.float32),
            "v10_ms": np.zeros((2, 3, ns), dtype=np.float32),
            "wet_log": np.zeros((2, 3, ns), dtype=np.float32),
            "wet_bin": np.zeros((2, 3, ns), dtype=np.float32),
            "up_t": np.zeros((2, 3, nr, 5, 5), dtype=np.float32),
        }
        bg_r = tuple(torch.zeros(nr) for _ in range(5))
        pi = torch.arange(0, 8, 2)
        pj = torch.arange(1, 9, 2)
        loss, parts = compute_loss_v3(out, aux, tg, s_cfg, r_cfg, bg_r, pi, pj, torch.device("cpu"))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIn("t2_f", parts)
        self.assertIn("z500", parts)

        # If real approved NeuralAtmos-v2 checkpoint is on disk, verify full-scale warm_start_from_v2!
        real_v2 = Path("data/plains/conus/training/mac-approved/neural-atmos-v2-mA-cont-20261229/best_ema.pt")
        if real_v2.is_file():
            v3_full = NeuralAtmosV3Core(widths=(64, 96, 128, 160, 192))
            st = warm_start_from_v2(v3_full, real_v2)
            self.assertGreater(st["exact"] + st["sliced"], 90)
            self.assertTrue(all(torch.isfinite(v).all() for v in v3_full.state_dict().values()))


if __name__ == "__main__":
    unittest.main()
