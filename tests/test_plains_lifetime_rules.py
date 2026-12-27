"""Safeguards for the private echo growth and erosion decisions."""

import unittest
from dataclasses import replace

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import evidence, lifecycle, render


class Evidence(unittest.TestCase):
    def test_signal_within_each_area_bin(self) -> None:
        # A calibrated 20-point swing within each group, with the groups
        # themselves at different risk. Fractional counts are intentional.
        area = np.array([0.08, 0.08, 0.26, 0.26] * 2)
        p = np.array([0.20, 0.40, 0.55, 0.75] * 2)
        week = np.repeat([0, 1], 4)
        y = np.stack([0.25 * p, np.full_like(p, 0.25)], axis=1)
        counts = evidence.components(area, week, y, p, 2)
        r = evidence.discrimination(counts, np.array([[2, 0], [1, 1], [0, 2]]))
        self.assertAlmostEqual(r["slope"], 1)
        self.assertAlmostEqual(r["spread"], 0.1)
        self.assertAlmostEqual(r["trials"], 2)
        self.assertAlmostEqual(r["centered_mse_gain"], 0.01)
        reverse = evidence.components(area, week, y, 1 - p, 2)
        v = evidence.discrimination(reverse, np.array([[2, 0], [0, 2]]))
        self.assertAlmostEqual(v["slope"], -1)
        with self.assertRaises(ValueError):
            evidence.components(area, week, y, p * 2, 2)


class EchoRules(unittest.TestCase):
    def setUp(self) -> None:
        self.empty = np.zeros((64, 64), "f")
        self.support = np.ones_like(self.empty, bool)
        self.support[0, :] = False
        self.raw = self.empty + CLEAR_DBZ
        self.raw[20:44, 20:44] = 22
        self.raw[29:35, 29:35] = 39
        frame = render.Frame(
            self.raw,
            self.support,
            np.maximum(self.raw, 0),
            self.empty + 0.6,
            self.empty + 0.29,
            self.empty + 0.2,
            self.empty + 0.16,
            self.empty,
            self.empty,
            self.empty,
        )
        self.state = lifecycle.State(frame, self.empty, self.empty)

    def test_limits_and_independent_decisions(self) -> None:
        q = lifecycle.options()
        for method in q.values():
            for h in (13, 14, 15):
                np.testing.assert_array_equal(method.apply(self.state, h), self.raw)
        wet = q["select"].apply(replace(self.state, duration=self.empty + 1), 48)
        dry = q["select"].apply(replace(self.state, duration=self.empty - 1), 48)
        self.assertGreater(np.count_nonzero(wet >= 20), np.count_nonzero(dry >= 20))
        same = q["limit"].apply(self.state, 48)
        np.testing.assert_array_equal(
            same,
            q["limit"].apply(
                replace(self.state, initiation=self.empty + 1, duration=self.empty - 1),
                48,
            ),
        )
        growth = q["activate"].apply(replace(self.state, initiation=self.empty + 1), 48)
        loss = q["activate"].apply(replace(self.state, initiation=self.empty - 1), 48)
        self.assertGreater(np.sum(growth[self.raw < 5]), np.sum(loss[self.raw < 5]))
        for actual in (wet, dry, growth, loss):
            render.check(self.raw, actual, self.support)
            self.assertTrue((actual[0] == CLEAR_DBZ).all())
            self.assertTrue((actual[29:35, 29:35] == 39).all())

    def test_coverage_control_and_boundaries(self) -> None:
        rules = lifecycle.options()
        np.testing.assert_array_equal(
            rules["area"].apply(self.state, 60),
            render.options()["area"].apply(self.state.frame, 60),
        )
        with self.assertRaises(ValueError):
            replace(rules["area"], base=render.options()["timed"])
        with self.assertRaises(ValueError):
            replace(rules["area"], competition=-0.1)
        p = np.zeros((64, 64, 8), "f")
        p[..., 1] = 0.2
        low = lifecycle.growth(p, p[..., 1], self.state.frame.height)
        p[..., 2:4] = 1
        high = lifecycle.growth(p, p[..., 1], self.state.frame.height)
        self.assertTrue((high > low).all())
        np.testing.assert_array_equal(
            lifecycle.survival(p),
            lifecycle.survival(p * 0.0 + np.eye(8, dtype="f")[1] * 0.2),
        )
        p[..., 7] = 1
        self.assertTrue((lifecycle.survival(p) > 0).all())
        with self.assertRaises(ValueError):
            lifecycle.growth(p[..., 1:], p[..., 1], self.empty)


if __name__ == "__main__":
    unittest.main()
