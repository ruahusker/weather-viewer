"""Preserve the validating 500 hPa forecast, the terrain mask and missing data."""

from __future__ import annotations

import unittest
from datetime import timedelta

import numpy as np

from scripts.fart_moisture import humidity_curve as curve
from scripts.fart_moisture import humidity_pilot as pilot


class Humidity(unittest.TestCase):
    def test_every_utc_issue_and_validating_hour(self) -> None:
        for h in range(24):
            lead = curve.timing(h)
            self.assertEqual((lead + h) % 12, 0)
            self.assertTrue(2 <= lead <= 13)
            weights = curve.scale(lead)
            self.assertTrue(np.all(np.diff(weights[: lead + 1]) >= 0.0))
            self.assertTrue(np.all(np.diff(weights[lead:]) <= 0.0))
            self.assertEqual(weights[lead], 1.0)
            self.assertEqual(weights[0], 0.0)
            self.assertEqual(weights[-1], 0.0)
            self.assertLessEqual(np.max(abs(np.diff(weights))), 0.5)
            trial = np.random.default_rng(918).uniform(-5, 5, (16, 88, 2)).astype("f")
            out = curve.adjust(trial, lead)
            np.testing.assert_array_equal(out[lead - 1], trial[lead - 1])
            trial[lead - 1] = 0.0
            self.assertFalse(curve.adjust(trial, lead).any())

    def test_limit_and_missing(self) -> None:
        upper = np.zeros((18, 4, 8, 5), "f")
        upper[..., 0] = -25.0
        upper[..., 1] = -27.0
        upper[..., 4] = 5000.0
        g = np.zeros((18, 4, 6), "f")
        g[..., 0] = 900.0
        g[:, 1, 0] = 500.0
        g[:, 2, 5] = 5000.0
        upper[:, 3, :, 1] = -19.0
        w = np.zeros((4, 26), "f")
        w[:, 13] = 1.0
        delta = np.zeros((16, 88, 2), "f")
        delta[:, 0, 0] = -5.0
        delta[:, 0, 1] = 5.0
        _, dew, ok = pilot.change(g, upper, w, delta)
        self.assertTrue(ok[:, 0].all())
        self.assertFalse(ok[:, 1:].any())
        self.assertTrue(np.all(dew[1:-1, 0, 1] == -32.0))
        self.assertTrue(np.all(dew[1:-1, 0, 2] == -25.0))
        self.assertTrue(np.all(dew[:, 1:, 0] == dew[:, 1:, 2]))
        self.assertTrue(np.all(dew[[0, 17], 0, :] == -27.0))
        w[:, 0] = 88.0
        with self.assertRaises(ValueError):
            pilot.change(g, upper, w, delta)

    def test_pilot_readiness(self) -> None:
        final = pilot.CUTOFF
        before = final - timedelta(seconds=1)
        self.assertEqual(pilot.verify_clock("2026122708", before), 4)
        for stamp, at in [
            ("2026122708", final),
            ("2026122711", before),
            ("2026122709", final - timedelta(hours=3)),
        ]:
            with self.assertRaises(ValueError):
                pilot.verify_clock(stamp, at)
