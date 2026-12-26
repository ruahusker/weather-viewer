"""Unit tests for the 100% obs-only semi-Lagrangian NeuralQGCore."""

from __future__ import annotations

import os
import time
import unittest

import numpy as np
import torch

os.environ.setdefault("WX_PLAINS_DOMAIN", "conus")
os.environ.setdefault("WX_PLAINS_EXTENDED", "1")

from pipeline.plains.neural_qg import (  # noqa: E402
    CTX_CHANNELS,
    STATE_CHANNELS,
    NeuralQGAnalyzer,
    NeuralQGCore,
    NeuralQGGrid,
    sample_sites,
)


class TestNeuralQGCore(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.grid = NeuralQGGrid()
        self.core = NeuralQGCore(grid=self.grid, hidden=64).eval()

    def test_rollout_f84_speed_and_stability(self) -> None:
        state0 = torch.zeros((1, STATE_CHANNELS, self.grid.ny, self.grid.nx))
        state0[:, 0] = -8.0  # -8 hPa surface low
        state0[:, 1] = -90.0 # -90 m 500 hPa trough
        state0[:, 5] = 16.0  # westerly jet
        ctx = torch.zeros((1, CTX_CHANNELS, self.grid.ny, self.grid.nx))
        leads = list(range(0, 85, 3))
        with torch.inference_mode():
            t0 = time.monotonic()
            out = self.core(state0, ctx, torch.tensor([500000]), leads)
            dt_s = time.monotonic() - t0
        self.assertEqual(tuple(out.shape), (1, len(leads), STATE_CHANNELS, self.grid.ny, self.grid.nx))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(dt_s, 2.5, f"NeuralQGCore F00-F84 too slow: {dt_s:.3f}s")
        print(f"\nNeuralQGCore F00-F84 (1 CPU thread, 96x60, 28 steps): {dt_s:.3f}s")

    def test_analyzer_and_gradients_flow_through_grid_sample(self) -> None:
        rng = np.random.default_rng(123)
        surf_ll = np.column_stack((rng.uniform(-124, -70, 60), rng.uniform(26, 49, 60)))
        raob_ll = np.column_stack((rng.uniform(-124, -70, 18), rng.uniform(26, 49, 18)))
        buoy_ll = np.column_stack((rng.uniform(-138, -122, 6), rng.uniform(35, 50, 6)))
        an = NeuralQGAnalyzer(surf_ll, raob_ll, buoy_lonlat=buoy_ll, grid=self.grid)
        p = np.full((2, 60), 1013.25, dtype=np.float32) + rng.normal(0, 4, (2, 60)).astype(np.float32)
        t = np.full((2, 60), 55.0, dtype=np.float32)
        td = np.full((2, 60), 42.0, dtype=np.float32)
        z5 = np.full((2, 18), 5580.0, dtype=np.float32)
        z8 = np.full((2, 18), 1460.0, dtype=np.float32)
        uv = np.full((2, 18), 15.0, dtype=np.float32)
        bp = np.full((2, 6), 1005.0, dtype=np.float32)
        s0, ctx = an.build_inputs(
            p, p - 1.0, p - 2.0, t, t - 2.0, td,
            z5, z5 - 15.0, z8, z8 - 10.0, uv, uv * 0.2,
            buoy_mslp=bp, buoy_mslp_m3=bp - 1.0, buoy_mslp_m6=bp - 2.0,
        )
        self.assertEqual(s0.shape, (2, STATE_CHANNELS, self.grid.ny, self.grid.nx))
        self.assertEqual(ctx.shape, (2, CTX_CHANNELS, self.grid.ny, self.grid.nx))
        self.assertTrue(np.isfinite(s0).all() and np.isfinite(ctx).all())

        self.core.train()
        out = self.core(torch.from_numpy(s0), torch.from_numpy(ctx), torch.tensor([500000, 500012]), [3, 6, 12])
        s_cfg = {k: torch.from_numpy(v) for k, v in an.surf_sample.items()}
        ps = sample_sites(out[:, :, 0], s_cfg)
        loss = (ps - 0.5).abs().mean()
        loss.backward()
        self.assertIsNotNone(self.core.head.weight.grad)
        self.assertTrue(torch.isfinite(self.core.head.weight.grad).all())
        self.assertIsNotNone(self.core._adv_u_raw.grad)
        self.assertTrue(torch.isfinite(self.core._adv_u_raw.grad).all())


if __name__ == "__main__":
    unittest.main()
