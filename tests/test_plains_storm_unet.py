"""Unit tests for StormUNet 2D spatiotemporal reflectivity network."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.storm_features import WEATHER_CHANNELS
from pipeline.plains.storm_model import BINS, HEADS
from pipeline.plains.storm_unet import (
    ENV_CHANNELS,
    SPATIAL_CHANNELS,
    TILE,
    TIME_CHANNELS,
    StormUNet,
    assemble_tile,
    center_tile_coords,
    decode_tile,
    load_checkpoint,
    probs_from_logits,
    save_checkpoint,
    tile_exceedance_loss,
    time_features,
)


class StormUNetTests(unittest.TestCase):
    def test_forward_shapes_and_monotonic_exceedance(self) -> None:
        model = StormUNet(base_width=16, dropout=0.0).eval()
        x = torch.randn(2, SPATIAL_CHANNELS, TILE, TILE)
        env = torch.randn(2, ENV_CHANNELS)
        tf = torch.from_numpy(np.stack([time_features(12, 1), time_features(18, 6)]))
        with torch.inference_mode():
            logits = model(x, env, tf)
            self.assertEqual(logits.shape, (2, HEADS, BINS, TILE, TILE))
            self.assertTrue(torch.isfinite(logits).all())
            probs = probs_from_logits(logits)
            self.assertEqual(probs.shape, (2, HEADS, BINS - 1, TILE, TILE))
            # Monotonic non-increasing across reflectivity thresholds (5..55 dBZ).
            self.assertTrue((probs[:, :, :-1] >= probs[:, :, 1:] - 1e-6).all())
            self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all())

    def test_loss_ignores_invalid_pixels_and_backprops(self) -> None:
        model = StormUNet(base_width=16, dropout=0.0)
        x = torch.randn(2, SPATIAL_CHANNELS, TILE, TILE)
        env = torch.randn(2, ENV_CHANNELS)
        tf = torch.zeros(2, TIME_CHANNELS)
        target = torch.full((2, HEADS, TILE, TILE), float("nan"))
        valid = torch.zeros(2, HEADS, TILE, TILE, dtype=torch.bool)
        target[:, :, 20:50, 20:50] = 25.0
        target[:, :, 50:70, 50:70] = -32.0
        valid[:, :, 20:70, 20:70] = True
        loss = tile_exceedance_loss(model(x, env, tf), target, valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))

    def test_assemble_tile_handles_missing_abi_and_preserves_masks(self) -> None:
        base_prev = np.full((TILE, TILE), 10.0, dtype=np.float32)
        base_curr = np.full((TILE, TILE), 15.0, dtype=np.float32)
        init_comp = np.full((TILE, TILE), 20.0, dtype=np.float32)
        init_1km = np.full((TILE, TILE), 18.0, dtype=np.float32)
        yy, xx = np.indices((TILE, TILE))
        km = np.hypot(yy - TILE / 2, xx - TILE / 2) * 3.0
        valid = np.ones((TILE, TILE), dtype=bool)
        env = np.zeros(WEATHER_CHANNELS, dtype=np.float32)
        x_no_abi, adv = assemble_tile(base_prev, base_curr, init_comp, init_1km, km, valid, env, 3, abi_tile=None)
        self.assertEqual(x_no_abi.shape, (SPATIAL_CHANNELS, TILE, TILE))
        self.assertEqual(adv.shape, (3, TILE, TILE))
        self.assertTrue(np.isfinite(x_no_abi).all())
        # ABI valid mask (channel 29) must be identically zero when ABI is absent.
        self.assertEqual(float(x_no_abi[29].max()), 0.0)

        abi = np.full((4, TILE, TILE), -30.0, dtype=np.float32)
        abi[0, 10:40, 10:40] = np.nan
        x_abi, _ = assemble_tile(base_prev, base_curr, init_comp, init_1km, km, valid, env, 3, abi_tile=abi)
        self.assertTrue(np.isfinite(x_abi).all())
        self.assertEqual(float(x_abi[29, 20, 20]), 0.0)
        self.assertEqual(float(x_abi[29, 80, 80]), 1.0)

    def test_decode_tile_preserves_missing_and_1km_le_comp(self) -> None:
        probs = np.full((HEADS, BINS - 1, TILE, TILE), 0.1, dtype=np.float32)
        probs[0, :6, 10:20, 10:20] = 0.9  # strong comp
        probs[1, :8, 10:20, 10:20] = 0.95  # deliberately higher 1km before cap
        cutoffs = np.full((HEADS, BINS - 1), 0.4, dtype=np.float32)
        init_ok = np.ones((HEADS, TILE, TILE), dtype=bool)
        init_ok[:, :5, :] = False
        dbz = decode_tile(probs, cutoffs, init_ok)
        self.assertTrue(np.isnan(dbz[:, :5, :]).all())
        self.assertTrue(np.all(dbz[1, 10:20, 10:20] <= dbz[0, 10:20, 10:20]))

    def test_checkpoint_roundtrip_and_centering(self) -> None:
        r = np.arange(500, 600)
        c = np.arange(800, 900)
        y, x, r0, c0 = center_tile_coords(r, c)
        self.assertTrue(y.min() >= 0 and y.max() < TILE)
        self.assertTrue(x.min() >= 0 and x.max() < TILE)
        self.assertEqual(int(r[0] - r0), int(y[0]))

        model = StormUNet(base_width=16, dropout=0.0).eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unet.pt"
            save_checkpoint(model, p, {"best_step": 100})
            loaded, meta = load_checkpoint(p, "cpu")
            self.assertEqual(meta["best_step"], 100)
            inp = torch.randn(1, SPATIAL_CHANNELS, TILE, TILE)
            e = torch.randn(1, ENV_CHANNELS)
            t = torch.zeros(1, TIME_CHANNELS)
            with torch.inference_mode():
                torch.testing.assert_close(model(inp, e, t), loaded(inp, e, t))


if __name__ == "__main__":
    unittest.main()
