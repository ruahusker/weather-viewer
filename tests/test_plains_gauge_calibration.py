"""Safety and statistical tests for optional 24-hour rain calibration."""

from __future__ import annotations

import unittest
from copy import deepcopy
from importlib.util import find_spec

import numpy as np


@unittest.skipUnless(find_spec("torch"), "Use the FART forecast environment")
class RainChecks(unittest.TestCase):
    def setUp(self) -> None:
        from pipeline.plains import train_gauge_calibration as gauges

        self.module = gauges

    def test_development_holds_out_complete_dates_with_buffer(self) -> None:
        ticks = np.repeat(np.arange(0, 365 * 24, 3), 4)
        assigned = np.zeros(len(ticks), int)
        for fit, test in self.module.development_folds(ticks):
            assigned[test] += 1
            a, b = ticks[test].min(), ticks[test].max()
            self.assertTrue(np.all((ticks[fit] < a - 71) | (ticks[fit] > b + 71)))
            self.assertFalse(set(ticks[fit] // 24) & set(ticks[test] // 24))
        np.testing.assert_array_equal(assigned, 1)
        with self.assertRaises(ValueError):
            self.module.development_folds(ticks[:128])

    def test_install_preserves_frozen_snow_and_ordered_probabilities(self) -> None:
        import torch

        from pipeline.plains.daily import Daily, Distribution

        net = Distribution(5, 7).eval()
        base = Daily(net, {})
        x = np.random.default_rng(17).normal(size=(110, 5)).astype(np.float32)
        original = base.predict(x)
        matrix = self.module.weights(base)
        matrix[-1, -1] += 1.75
        trial = self.module.install(base, matrix)
        out = trial.predict(x)
        np.testing.assert_array_equal(base.predict(x), original)
        np.testing.assert_array_equal(out[:, :3], original[:, :3])
        self.assertTrue(np.all(out[:, 3] >= out[:, 4]))
        self.assertTrue(np.all(out[:, 4] > original[:, 4]))
        with torch.no_grad():
            features = net.layers[:-1](torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(
            out[:, 3:], self.module.probabilities(features, matrix), atol=1e-6
        )
        matrix[0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.module.install(base, matrix)

    def test_independent_gate_needs_both_thresholds_and_stable_leads(self) -> None:
        times = np.repeat(np.arange(50) * 7 * 24, 80)
        leads = np.tile([24, 36, 48, 60], 1000)
        rain = np.tile([0.12, 0.50, 1.00, 2.00, 0.1], 800)
        correct = rain[:, None] >= self.module.THRESHOLDS
        before, after = (np.where(correct, 1 - e, e) for e in (0.2, 0.1))
        scores = self.module.compare(before, after, rain, times, leads)
        self.assertTrue(self.module.passes(scores, independent=True))
        self.assertEqual(scores["1.0"]["events"], 1600)
        self.assertAlmostEqual(scores["0.5"]["relative_gain"], 0.75)
        uncertain = deepcopy(scores)
        uncertain["1.0"]["interval"][0] = -0.001
        self.assertFalse(self.module.passes(uncertain, independent=True))
        worse = deepcopy(scores)
        worse["0.5"]["by_lead"]["60"] = -0.006
        self.assertFalse(self.module.passes(worse, independent=True))
        self.assertFalse(self.module.passes(worse, independent=False))
