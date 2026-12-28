"""Unit tests for NeuralAtmos-v1 (100% observation-only 3D rollout core)."""

from __future__ import annotations

import time
import unittest

import numpy as np
import torch

from pipeline.plains.neural_atmos import (
    ATMOS_CTX_CH,
    ATMOS_STATE_CH,
    NeuralAtmosAnalyzer,
    NeuralAtmosCore,
    NeuralAtmosGrid,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    magnus_rh,
)


def _synth_obs(bsz: int, n_s: int, n_r: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def _nan(shape, val, scale):
        a = val + rng.standard_normal(shape).astype(np.float32) * scale
        a[rng.random(shape) < 0.15] = np.nan
        return a

    return {
        "surf_mslp": _nan((bsz, n_s), 1014.0, 5.0),
        "surf_mslp_m3": _nan((bsz, n_s), 1014.0, 5.0),
        "surf_mslp_m6": _nan((bsz, n_s), 1014.0, 5.0),
        "surf_t_f": _nan((bsz, n_s), 52.0, 12.0),
        "surf_t_m3_f": _nan((bsz, n_s), 52.0, 12.0),
        "surf_td_f": _nan((bsz, n_s), 42.0, 10.0),
        "surf_u_ms": _nan((bsz, n_s), 2.0, 4.0),
        "surf_v_ms": _nan((bsz, n_s), 1.0, 4.0),
        "surf_wet3h": np.clip(_nan((bsz, n_s), 0.1, 0.3), 0.0, 3.0),
        "raob_z850": _nan((bsz, n_r), 1460.0, 40.0),
        "raob_z850_m12": _nan((bsz, n_r), 1460.0, 40.0),
        "raob_t850_c": _nan((bsz, n_r), 6.0, 6.0),
        "raob_td850_c": _nan((bsz, n_r), -2.0, 8.0),
        "raob_u850_kt": _nan((bsz, n_r), 12.0, 10.0),
        "raob_v850_kt": _nan((bsz, n_r), 2.0, 10.0),
        "raob_z700": _nan((bsz, n_r), 3020.0, 60.0),
        "raob_z700_m12": _nan((bsz, n_r), 3020.0, 60.0),
        "raob_t700_c": _nan((bsz, n_r), -4.0, 6.0),
        "raob_td700_c": _nan((bsz, n_r), -12.0, 9.0),
        "raob_u700_kt": _nan((bsz, n_r), 20.0, 12.0),
        "raob_v700_kt": _nan((bsz, n_r), 3.0, 12.0),
        "raob_z500": _nan((bsz, n_r), 5580.0, 90.0),
        "raob_z500_m12": _nan((bsz, n_r), 5580.0, 90.0),
        "raob_u500_kt": _nan((bsz, n_r), 30.0, 15.0),
        "raob_v500_kt": _nan((bsz, n_r), 5.0, 15.0),
    }


class NeuralAtmosTests(unittest.TestCase):
    def test_grid_projection_roundtrip(self) -> None:
        grid = NeuralAtmosGrid()
        lat, lon = grid.latlon()
        col, row = grid.project(lon, lat)
        gx, gy = np.meshgrid(np.arange(grid.nx), np.arange(grid.ny))
        self.assertLess(float(np.max(np.abs(col - gx))), 1e-3)
        self.assertLess(float(np.max(np.abs(row - gy))), 1e-3)

    def test_analyzer_numpy_torch_parity_and_finite(self) -> None:
        rng = np.random.default_rng(7)
        s_ll = np.column_stack((rng.uniform(-125, -70, 40), rng.uniform(25, 50, 40))).astype(np.float32)
        r_ll = np.column_stack((rng.uniform(-125, -70, 12), rng.uniform(25, 50, 12))).astype(np.float32)
        an = NeuralAtmosAnalyzer(s_ll, r_ll)
        obs = _synth_obs(2, 40, 12, seed=1)
        s_np, c_np = an.build_inputs(**obs)
        s_t, c_t = an.build_inputs_torch(**{k: torch.from_numpy(v) for k, v in obs.items()})
        self.assertEqual(s_np.shape, (2, ATMOS_STATE_CH, 120, 192))
        self.assertEqual(c_np.shape, (2, ATMOS_CTX_CH, 120, 192))
        self.assertTrue(np.isfinite(s_np).all() and np.isfinite(c_np).all())
        np.testing.assert_allclose(s_np, s_t.numpy(), atol=1e-5)
        np.testing.assert_allclose(c_np, c_t.numpy(), atol=1e-5)

    def test_magnus_rh_bounds(self) -> None:
        rh = magnus_rh(np.array([20.0, 0.0, -10.0]), np.array([20.0, -2.0, -40.0]))
        self.assertAlmostEqual(float(rh[0]), 1.0, places=4)
        self.assertGreater(float(rh[1]), 0.85)
        self.assertLess(float(rh[2]), 0.15)

    def test_rollout_60h_finite_invariants_and_zero_init(self) -> None:
        torch.set_num_threads(1)
        rng = np.random.default_rng(11)
        s_ll = np.column_stack((rng.uniform(-125, -70, 30), rng.uniform(25, 50, 30))).astype(np.float32)
        r_ll = np.column_stack((rng.uniform(-125, -70, 10), rng.uniform(25, 50, 10))).astype(np.float32)
        an = NeuralAtmosAnalyzer(s_ll, r_ll)
        obs = _synth_obs(1, 30, 10, seed=3)
        s0, ctx = an.build_inputs_torch(**{k: torch.from_numpy(v) for k, v in obs.items()})
        ih = torch.tensor([499000], dtype=torch.long)

        core = NeuralAtmosCore().eval()
        # Warmup one step
        with torch.inference_mode():
            _ = core(s0, ctx, ih, (3, 6))
            t0 = time.monotonic()
            out, aux = core(s0, ctx, ih, tuple(range(3, 61, 3)), return_aux=True)
            dt = time.monotonic() - t0

        self.assertEqual(out.shape, (1, 20, ATMOS_STATE_CH, 120, 192))
        self.assertEqual(aux["wet_logit"].shape, (1, 20, 1, 120, 192))
        self.assertEqual(aux["sat700_logit"].shape, (1, 20, 2, 120, 192))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(aux["wet_logit"]).all())
        self.assertTrue(torch.isfinite(aux["sat700_logit"]).all())

        # Thermodynamic Td <= T invariant at surface, 850, and 700 hPa
        self.assertTrue((out[:, :, 2] + TD2M_OFF <= out[:, :, 1] + T2M_OFF + 1e-4).all())
        self.assertTrue((out[:, :, 8] + TD850_OFF <= out[:, :, 7] + T850_OFF + 1e-4).all())
        self.assertTrue((out[:, :, 13] + TD700_OFF <= out[:, :, 12] + T700_OFF + 1e-4).all())

        # Gradient flow smoke check
        core.train()
        out_g, aux_g = core(s0, ctx, ih, (3, 6), return_aux=True)
        loss = out_g.mean() + aux_g["wet_logit"].mean() + aux_g["sat700_logit"].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(core.head.weight.grad).all())
        print(f"\nNeuralAtmosCore 60h (20-step) 1-thread CPU rollout: {dt:.3f}s")
        self.assertLess(dt, 4.0)


if __name__ == "__main__":
    unittest.main()
