"""Unit tests for StormUNet-v1 tiled live inference helpers."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.storm_unet import (
    ENV_CHANNELS,
    SPATIAL_CHANNELS,
    TILE,
    TIME_CHANNELS,
    StormUNet,
    advect_tile,
    assemble_tile,
)
from pipeline.plains.storm_unet_live import (
    _scoped_torch_threads,
    assemble_tile_from_adv,
    blend_window,
    predict_tiled,
    tile_origins,
)


class TestStormUNetLive(unittest.TestCase):
    def test_tile_origins_cover_grid(self) -> None:
        ys, xs = tile_origins(971, 1541, TILE, 104)
        self.assertEqual(ys[0], 0)
        self.assertEqual(ys[-1] + TILE, 971)
        self.assertEqual(xs[0], 0)
        self.assertEqual(xs[-1] + TILE, 1541)
        for a, b in zip(ys, ys[1:]):
            self.assertLess(b - a, TILE)
        for a, b in zip(xs, xs[1:]):
            self.assertLess(b - a, TILE)

    def test_blend_window_positive(self) -> None:
        w = blend_window(TILE)
        self.assertEqual(w.shape, (TILE, TILE))
        self.assertGreater(float(w.min()), 0.0)
        self.assertAlmostEqual(float(w[TILE // 2, TILE // 2]), 1.0, places=3)

    def test_assemble_matches_training_module(self) -> None:
        rng = np.random.default_rng(7)
        bp = rng.uniform(0, 40, (TILE, TILE)).astype(np.float32)
        bc = rng.uniform(0, 40, (TILE, TILE)).astype(np.float32)
        ic = rng.uniform(0, 45, (TILE, TILE)).astype(np.float32)
        ik = rng.uniform(0, 40, (TILE, TILE)).astype(np.float32)
        km = rng.uniform(10, 150, (TILE, TILE)).astype(np.float32)
        tv = np.ones((TILE, TILE), bool)
        env = rng.normal(size=40).astype(np.float32)
        x_ref, adv = assemble_tile(bp, bc, ic, ik, km, tv, env, lead=3, abi_tile=None)
        _, _, flow = advect_tile(bp, bc, np.stack((ic, ik, bc)), lead=3)
        x_live = assemble_tile_from_adv(bp, bc, ic, ik, adv, flow, km, tv, abi_tile=None)
        self.assertEqual(x_live.shape, (SPATIAL_CHANNELS, TILE, TILE))
        np.testing.assert_allclose(x_live, x_ref, atol=1.0e-5)

    def test_predict_tiled_skips_empty_and_restores_threads(self) -> None:
        m = StormUNet(base_width=16).eval().requires_grad_(False)
        h, w = 180, 220
        bp = np.zeros((h, w), np.float32)
        bc = np.zeros((h, w), np.float32)
        ic = np.zeros((h, w), np.float32)
        ik = np.zeros((h, w), np.float32)
        adv = np.zeros((3, h, w), np.float32)
        flow = np.zeros((h, w, 2), np.float32)
        km = np.full((h, w), 60.0, np.float32)
        valid = np.zeros((h, w), bool)
        valid[10:60, 10:60] = True
        tfeat = np.zeros(TIME_CHANNELS, np.float32)

        prev_thr = torch.get_num_threads()
        probs, wsum, n_tiles = predict_tiled(
            [m], bp, bc, ic, ik, adv, flow, km, valid,
            lambda y0, x0: np.zeros(ENV_CHANNELS, np.float32),
            tfeat, stride=104, batch_size=2, threads=2,
        )
        self.assertEqual(torch.get_num_threads(), prev_thr)
        self.assertGreater(n_tiles, 0)
        self.assertLess(n_tiles, 4)
        self.assertEqual(probs.shape, (3, 11, h, w))
        self.assertTrue(np.isfinite(probs[:, :, valid]).all())
        self.assertGreater(float(wsum[valid].min()), 0.0)

    def test_unet_evolution_uses_real_radar_history(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from pipeline.plains.storm_features import RadarHistory
        from pipeline.plains.storm_track import Tracked
        from pipeline.plains.storm_unet import save_checkpoint
        from pipeline.plains.storm_unet_live import UNetEvolution

        h, w = 64, 64
        old = np.full((h, w), 10.0, np.float32)
        base = np.full((h, w), 15.0, np.float32)
        comp = np.full((h, w), 25.0, np.float32)
        one_km = np.full((h, w), 20.0, np.float32)
        flow = np.zeros((h, w, 2), np.float32)
        scene = RadarHistory(old, base, flow, comp, one_km)
        mean = tuple(0.8 - 0.05 * i for i in range(12))
        fine = tuple(0.95 - 0.04 * i for i in range(12))
        detail = Tracked(mean, fine, 0.8).record()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            m = StormUNet(base_width=8).eval()
            save_checkpoint(m, d / "network-1.pt", {"member": 1})
            save_checkpoint(m, d / "network-2.pt", {"member": 2})
            np.save(d / "cutoffs.npy", np.full((12, 3, 11), 0.35, np.float32))
            (d / "verification.json").write_text(json.dumps({"detail": detail}))
            sx, sy = np.meshgrid(np.linspace(-97.2, -96.3, 4), np.linspace(37.8, 38.7, 3))
            pts = np.zeros((12, 3), np.float32)
            pts[:, 0] = sx.ravel()
            pts[:, 1] = sy.ravel()
            lon_g, lat_g = np.meshgrid(np.linspace(-97.2, -96.3, w), np.linspace(37.8, 38.7, h))
            with patch("pipeline.plains.storm_unet_live.grid", return_value=(lon_g, lat_g)):
                evo = UNetEvolution(
                    d, scene, base_prev=old, now=491000, points=pts,
                    local=np.arange(12), initial=np.zeros((12, 18), np.float32),
                    use=np.arange(4), y=np.array([10, 10, 20, 20]), x=np.array([10, 20, 10, 20]),
                    valid_mask=np.ones((h, w), bool),
                )
            np.testing.assert_allclose(evo.base_prev, old)
            np.testing.assert_allclose(evo.base_curr, base)
            np.testing.assert_allclose(evo.init_comp, comp)
            np.testing.assert_allclose(evo.init_1km, one_km)
            np.testing.assert_allclose(evo.flow, flow)


if __name__ == "__main__":
    unittest.main()
