"""Unit tests for SynopticPlainsNet (buoy causality, 6h Evolution, spatial dropout)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains.coverage import HORIZON
from pipeline.plains.records import LAGS, UPPER_LAGS, UPPER_STEPS, Window
from pipeline.plains.synoptic_net import (
    EVO_KNOTS,
    EVO_STEP,
    SynopticPlainsNet,
    extract_buoy_windows,
    load_checkpoint,
    make_synoptic_batch,
    save_checkpoint,
)


class SynopticNetTests(unittest.TestCase):
    def _dummy_geom(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(7)
        coords = np.column_stack(
            (rng.uniform(-122, -70, 24), rng.uniform(26, 48, 24), rng.uniform(0, 1500, 24))
        ).astype(np.float32)
        radios = coords[:4].copy()
        normals = np.zeros((24, 2, 19), dtype=np.float32)
        normals[:, 0, 0] = 55.0
        normals[:, 1, 0] = 40.0
        return coords, radios, normals

    def _dummy_window(self, n_s: int, n_a: int, b: int = 2) -> Window:
        return Window(
            hours=np.array([480000 + i * 6 for i in range(b)], dtype=np.int64),
            surface=np.zeros((b, len(LAGS), n_s, 16), dtype=np.float32),
            upper=np.zeros((b, len(UPPER_LAGS), n_a, 8, 5), dtype=np.float32),
        )

    def test_extract_buoy_windows_is_strictly_causal(self) -> None:
        first = 1000
        obs = np.zeros((100, buoys.SITES, buoys.CHANNELS), dtype=np.float32)
        issue = np.array([1050], dtype=np.int64)
        # Mutate issue hour and all future hours: output must not change!
        a = extract_buoy_windows(obs, first, issue)
        obs[issue[0] - first :, :, :] = 999.0
        b = extract_buoy_windows(obs, first, issue)
        np.testing.assert_array_equal(a, b)
        # Mutating t-1 (latest eligible) must change lag 0 only.
        obs[issue[0] - first - 1, 0, 0] = 30.0
        c = extract_buoy_windows(obs, first, issue)
        self.assertAlmostEqual(float(c[0, 0, 0, 0]), 10.0, places=5)
        self.assertEqual(float(c[0, 1, 0, 0]), 0.0)

    def test_6h_evolution_and_missing_buoy_safety(self) -> None:
        self.assertEqual(EVO_STEP, 6)
        self.assertEqual(EVO_KNOTS, HORIZON // EVO_STEP + 1)
        coords, radios, normals = self._dummy_geom()
        net = SynopticPlainsNet(coords, radios, normals, depth=2, hub_dim=64, dropout=0.0, spatial_drop=0.15).eval()
        win = self._dummy_window(len(coords), len(radios), b=2)
        leads = np.array([1, 6, 12, 24, 48, 60], dtype=np.int64)
        q = np.arange(len(coords), dtype=np.int64)

        b_nan = np.full((2, len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)
        b_ok = np.zeros_like(b_nan)
        b_ok[:, 0, :5, 0] = 1005.0

        with torch.inference_mode():
            f0, a0 = net(make_synoptic_batch(win, b_nan, leads), torch.from_numpy(q))
            f1, a1 = net(make_synoptic_batch(win, b_ok, leads), torch.from_numpy(q))
        self.assertEqual(f0.shape, (2, 6, 24, 18))
        self.assertEqual(a0.shape, (2, len(UPPER_STEPS), 4, 8, 5))
        self.assertTrue(torch.isfinite(f0).all() and torch.isfinite(a0).all())
        self.assertTrue(torch.isfinite(f1).all() and torch.isfinite(a1).all())

    def test_spatial_dropout_training_and_checkpoint_roundtrip(self) -> None:
        coords, radios, normals = self._dummy_geom()
        net = SynopticPlainsNet(coords, radios, normals, depth=2, hub_dim=64, dropout=0.0, spatial_drop=0.25)
        win = self._dummy_window(len(coords), len(radios), b=2)
        leads = np.array([1, 12, 24], dtype=np.int64)
        q = np.arange(10, dtype=np.int64)
        b_ok = np.zeros((2, len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), dtype=np.float32)
        bat = make_synoptic_batch(win, b_ok, leads)

        net.train()
        f, a = net(bat, torch.from_numpy(q))
        loss = f.mean() + a.mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

        net.eval()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "syn.pt"
            save_checkpoint(net, p, {"best_step": 42})
            loaded, meta = load_checkpoint(p, coords, radios, "cpu")
            self.assertEqual(meta["best_step"], 42)
            with torch.inference_mode():
                torch.testing.assert_close(net(bat, torch.from_numpy(q))[0], loaded(bat, torch.from_numpy(q))[0])


if __name__ == "__main__":
    unittest.main()
