"""Synthetic swaths for source timing, terrain, position and masking checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_moisture.microwave_fit import Fit
from scripts.fart_moisture.microwave_pairs import Sample, column
from scripts.fart_moisture.microwave_swaths import N, Pass, backtrace, flow, sample
from scripts.fart_moisture.microwave_weather import issue_times


class MicrowavePairs(unittest.TestCase):
    def test_fixed_issue_clock(self) -> None:
        for year, count in ((2023, 32), (2024, 48), (2025, 48), (2026, 48)):
            stamps = issue_times(year)
            self.assertEqual(len(np.unique(stamps)), count)
            self.assertTrue(np.all((stamps + 2) % 12 == 0))

    def test_motion_goes_back_upstream_and_separates_passes(self) -> None:
        pos = np.array([[-97.0, 40.0], [-107.0, 44.0]])
        wind = np.array([[25.0, 0.0], [0.0, 18.0]])
        out = backtrace(pos, wind, 2.0)
        self.assertLess(out[0, 0], pos[0, 0])
        self.assertLess(out[1, 1], pos[1, 1])
        p = np.tile(
            [0.0, 2.0, 11.0, 40.0, -97.0, 35.0, 241.0, 240.0, 239.0, 238.0, 237.0],
            (12, 1),
        )
        p[:, 4] += np.tile(np.linspace(-0.1, 0.1, 6), 2)
        p[6:, 6:] += 20.0
        passes = Pass.split(1, p, np.repeat([2.0, 0.5], 6))
        self.assertEqual(len(passes), 2)
        features = sample(passes, pos)
        np.testing.assert_allclose(features[0, :4], [1.0, 0.5, 1.0, 35.0])
        self.assertAlmostEqual(features[0, 6], 261.0)
        np.testing.assert_array_equal(features[1], 0.0)
        self.assertFalse(sample(passes, pos, wind, 6).any())

    def test_buried_winds_and_moisture_cannot_affect_trajectory(self) -> None:
        p = np.zeros((1, 5, 5))
        p[0, :, 4] = [700, 1350, 3000, 5500, 7400]
        p[0, :, 2] = [10, 30, 15, 15, 20]
        terrain = np.array([1600.0])
        a = flow(p, terrain)
        x = column(p, terrain)
        p[0, :2, :4] = [100.0, 90.0, -100.0, 200.0]
        np.testing.assert_allclose(a, [[15.0, 0.0]])
        np.testing.assert_allclose(flow(p, terrain), a)
        np.testing.assert_array_equal(column(p, terrain), x)

    def test_equal_width_control_and_exact_missing_data_fallback(self) -> None:
        rng = np.random.default_rng(522)
        n = (16, 64)
        sensor = rng.normal(size=(*n, N)).astype("f")
        sensor[..., 0] = 1.0
        sensor[:, 0] = 0.0
        target = rng.random(n) < 0.2
        data = Sample(
            np.arange(n[0]),
            target.astype("f"),
            np.full(n, 0.2),
            rng.normal(size=(*n, 3)),
            sensor,
            sensor,
        )
        x, ok = data.design("combined", False)
        sensor[..., 6:] += 3.0
        a, other = data.design("combined", False)
        np.testing.assert_array_equal(x, a)
        np.testing.assert_array_equal(ok, other)
        self.assertEqual(data.design("combined", True)[0].shape, x.shape)
        model = Fit.train(data, "pop6", "combined", True, 0.04)
        pred, covered = model.predict(data)
        np.testing.assert_array_equal(pred[~covered], data.reference[~covered])
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "test.npz"
            digest = model.save(dest)
            loaded = Fit.load(dest, digest)
            np.testing.assert_array_equal(loaded.predict(data)[0], pred)
            with self.assertRaises(ValueError):
                Fit.load(dest, "wrong")


class OrbitInputs(unittest.TestCase):
    def test_below_terrain_winds_excluded(self) -> None:
        from scripts.fart_moisture.orbit_swaths import winds

        a = np.zeros((5, 8, 5), "f")
        a[:, :, 4] = [600, 1500, 3100, 5500, 7200, 9000, 11000, 12000]
        a[:, :, 2:4] = [21.0, 13.0]
        z = np.array([3500, 1500, 1000, 0, -1])
        control = winds(a, z)
        a[:, :, :4][a[:, :, 4] <= z[:, None]] = [42, 10, -200, -150]
        np.testing.assert_array_equal(winds(a, z), control)
        np.testing.assert_allclose(winds(a, z)[1, :, 0], 21.0)

    def test_empty_passes_do_not_become_observations(self) -> None:
        from scripts.fart_moisture.orbit_swaths import measure

        x = measure([], np.zeros((4, 3)), np.zeros((3, 4, 8, 5)), np.array([2, 14, 26]))
        self.assertEqual(x.shape, (3, 4, 4, N))
        np.testing.assert_array_equal(x, 0.0)
        with self.assertRaises(ValueError):
            measure([], np.zeros((4, 3)), np.zeros((3, 4, 8, 5)), np.array([1, 13, 25]))
