"""Unit tests for Wave 3 Track 3A (10.5 km nested CONUS core) & Track 3B (F120 42 km rollout)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.neural_atmos_nest import (
    NEST_PHYS_CH,
    NEST_SENSOR_CH,
    NEST_STATE_CH,
    NEST_STATIC_CH,
    NeuralAtmosNestCore,
    NeuralAtmosNestGrid,
    SPONGE_CELLS,
    load_nest_topography,
    make_sponge_mask,
)
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.neural_atmos_v3 import NeuralAtmosV3Core


class TestWave3Cores(unittest.TestCase):
    def test_nest_grid_projection_roundtrip(self) -> None:
        g = NeuralAtmosNestGrid()
        lat, lon = g.latlon()
        self.assertEqual(lat.shape, (256, 448))
        self.assertEqual(lon.shape, (256, 448))
        self.assertLess(float(lat.min()), 27.0)
        self.assertGreater(float(lat.max()), 50.0)
        self.assertLess(float(lon.min()), -124.0)
        self.assertGreater(float(lon.max()), -68.0)

        pts_lon = np.array([-120.0, -96.0, -75.0], dtype=np.float32)
        pts_lat = np.array([38.5, 41.2, 34.0], dtype=np.float32)
        col, row = g.project(pts_lon, pts_lat)
        ci = np.rint(col).astype(np.int64)
        ri = np.rint(row).astype(np.int64)
        self.assertTrue(np.allclose(lat[ri, ci], pts_lat, atol=0.15))
        self.assertTrue(np.allclose(lon[ri, ci], pts_lon, atol=0.20))

        og = g.outer_sample_grid(NeuralAtmosV2Grid())
        self.assertEqual(og.shape, (256, 448, 2))
        self.assertGreaterEqual(float(og.min()), -1.0)
        self.assertLessEqual(float(og.max()), 1.0)

        # Background heights must match NeuralAtmosV2Grid identically (zero anomaly offset)
        bg_nest = g.background_heights(pts_lat)
        bg_outer = NeuralAtmosV2Grid().background_heights(pts_lat)[:3]
        for a, b in zip(bg_nest, bg_outer):
            self.assertTrue(np.allclose(a, b, atol=0.0))

    def test_load_nest_topography(self) -> None:
        g = NeuralAtmosNestGrid()
        topo = Path("data/plains/conus/topography.tif")
        elev, gx, gy, rough, land = load_nest_topography(g, topo if topo.is_file() else None)
        for arr in (elev, gx, gy, rough, land):
            self.assertEqual(arr.shape, (256, 448))
            self.assertEqual(arr.dtype, np.float32)
            self.assertTrue(np.isfinite(arr).all())
        if topo.is_file():
            self.assertGreater(float(elev.max()), 1.0)  # Rockies > 2000m
            self.assertGreater(float(rough.max()), 0.1)
            self.assertGreater(float(land.mean()), 0.4)
            self.assertLess(float(land.mean()), 0.95)

    def test_sponge_mask_edges_and_center(self) -> None:
        m = make_sponge_mask(256, 448, SPONGE_CELLS)
        self.assertEqual(m.shape, (256, 448))
        self.assertAlmostEqual(float(m[0, 100]), 1.0, places=5)
        self.assertAlmostEqual(float(m[-1, 100]), 1.0, places=5)
        self.assertAlmostEqual(float(m[100, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(m[100, -1]), 1.0, places=5)
        self.assertAlmostEqual(float(m[128, 224]), 0.0, places=6)
        self.assertGreater(float(m[6, 224]), 0.4)
        self.assertLess(float(m[6, 224]), 0.6)

    def test_nest_zero_init_parity_and_dual_rate_grads(self) -> None:
        torch.manual_seed(0)
        og = NeuralAtmosV2Grid(nx=48, ny=32, dx_m=42000.0, dy_m=42000.0)
        ng = NeuralAtmosNestGrid(nx=64, ny=48, dx_m=10500.0, dy_m=10500.0)
        net = NeuralAtmosNestCore(grid=ng, outer_grid=og, widths=(16, 24, 32, 48))

        outer_leads = (0, 1, 2, 3, 6)
        outer_traj = torch.zeros((1, len(outer_leads), 27, og.ny, og.nx), dtype=torch.float32)
        outer_traj[:, :, 0] = 2.5  # mslp_a
        outer_traj[:, :, 1] = 1.0  # t2_a
        outer_traj[:, :, 2] = -2.0  # td2_a <= t2
        outer_traj[:, :, 5] = 0.2
        delta0 = torch.zeros((1, NEST_STATE_CH, ng.ny, ng.nx), dtype=torch.float32)
        nest_ctx = torch.randn((1, NEST_STATIC_CH + NEST_SENSOR_CH, ng.ny, ng.nx), dtype=torch.float32) * 0.1
        ih = torch.tensor([12], dtype=torch.long)

        net.eval()
        with torch.no_grad():
            out = net(delta0, outer_traj, outer_leads, nest_ctx, ih, (1, 2, 3, 6), short_1h_until=3)
            ref = net._project_outer(outer_traj[:, 4, :NEST_STATE_CH])
        self.assertEqual(out.shape, (1, 4, NEST_STATE_CH, ng.ny, ng.nx))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float((out[:, 3] - ref).abs().max().item()), 1e-5)

        net.train()
        delta0_nz = torch.randn_like(delta0) * 0.2
        out_t, aux = net(delta0_nz, outer_traj, outer_leads, nest_ctx, ih, (1, 3, 6), short_1h_until=3, return_aux=True)
        loss = out_t.abs().mean() + aux["wet_logit"].abs().mean() + aux["sat850_logit"].abs().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(net.head.weight.grad)
        self.assertGreater(float(net.head.weight.grad.abs().sum().item()), 0.0)

        # Boundary sponge enforces zero delta on outer border
        self.assertAlmostEqual(float(aux["delta"][:, -1, :, 0, 10].abs().max().item()), 0.0, places=6)

        # Mesoscale physics extractor (requires full 27-ch projected outer state)
        ref27 = net._project_outer(outer_traj[:, 4])
        phys = net.extract_nest_physics(out_t[:, -1].detach(), ref27, nest_ctx[:, :NEST_STATIC_CH])
        self.assertEqual(phys.shape, (1, NEST_PHYS_CH, ng.ny, ng.nx))
        self.assertTrue(torch.isfinite(phys).all())

    def test_long120_half_res_rollout_and_grads(self) -> None:
        torch.manual_seed(1)
        g = NeuralAtmosV2Grid(nx=32, ny=24, dx_m=42000.0, dy_m=42000.0)
        net = NeuralAtmosV3Core(grid=g, widths=(16, 24, 32, 48, 64), use_checkpoint=True)
        s0 = torch.zeros((1, 27, g.ny, g.nx), dtype=torch.float32)
        ctx = torch.zeros((1, 30, g.ny, g.nx), dtype=torch.float32)
        ih = torch.tensor([0], dtype=torch.long)
        leads = (12, 36, 60, 84, 120)
        out, aux = net(s0, ctx, ih, leads, short_1h_until=0, return_aux=True)
        self.assertEqual(out.shape, (1, 5, 27, g.ny, g.nx))
        self.assertTrue(torch.isfinite(out).all())
        loss = out.mean() + aux["wet_logit"].mean()
        loss.backward()
        self.assertIsNotNone(net.head.weight.grad)
        self.assertTrue(torch.isfinite(net.head.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
