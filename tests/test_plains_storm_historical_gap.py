"""Dependence, matching and missingness in prior-hour break checks."""

import unittest

import numpy as np

from scripts.fart_unified import historical_gap as gap


class MatchedBreaks(unittest.TestCase):
    def test_weight_and_direction(self) -> None:
        ids = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3])
        category = np.array([0, 0, 1, 0, 1, 0, 2, 1, 1])
        wet = np.array([1, 0, 1, 0, 0, 1, 0, 1, 1], bool)
        out = gap.compare(ids, category, wet)
        np.testing.assert_allclose(out[0], [2 / 3 + 1 / 2, 2 / 3, 1 / 3, 3, 2])
        np.testing.assert_allclose(out[1], [0.5, 0, 0.5, 1, 1])

    def test_valid_first_hit_spatial_pairing_and_missing_middle(self) -> None:
        prev = np.zeros((2, 128, 128), "u1")
        now = np.zeros((128, 128), "u1")
        y = np.zeros((3, 128, 128), "u1")
        prev[0, 0, :] = 80
        prev[1, 0, [0, 32, 33, 34, 35, 36, 37]] = np.array([0, 20, 80, 79, 0, 0, 80])
        prev[0, 0, 36] = 100
        now[0, 37] = 80
        y[2, 0, [0, 32, 33, 34, 35, 36, 37]] = np.array([1, 2, 2, 1, 0, 1, 2])
        y[0, 0, [0, 32, 37]] = 2
        n, w = gap.scene(prev, now, y)
        np.testing.assert_array_equal(
            n, [[[2, 0], [2, 1], [1, 1]], [[1, 0], [1, 1], [0, 0]]]
        )
        self.assertAlmostEqual(w[0, 0, 0, 0], 2 / 3)
        self.assertAlmostEqual(w[0, 0, 1, 0], 1 / 2)
        self.assertAlmostEqual(w[1, 0, 0, 0], 1 / 2)
        self.assertAlmostEqual(w[1, 2, 0, 2], 0)
        self.assertEqual(w[:, 1].sum(), 0)
        y[1] = 2
        a, b = gap.scene(prev, now, y)
        np.testing.assert_array_equal(a, n)
        np.testing.assert_array_equal(b, w)
        prev[:, 0, 0] = 255
        now[0, 0] = 255
        with self.assertRaises(ValueError):
            gap.scene(prev, now, y)

    def test_weekly_exclusion_and_empty_overlap(self) -> None:
        t = np.array([5, 6, 177])
        group, draw = gap.surface_scores.records(t, draws=100)
        d = np.array([[1, 1, 0, 2, 2], [1, 0, 0, 2, 2], [1, 0, 1, 2, 2]], "d")
        result = gap.describe(d, group, draw, t)
        self.assertEqual(result["weeks"], 2)
        self.assertAlmostEqual(result["largest_weight"], 2 / 3)
        self.assertEqual(result["without_week"], [-0.5, 1])
        self.assertEqual(result["direction"], [1, 1])
        self.assertEqual(result["change"], 0)
        missing = gap.describe(d * 0, group, draw, t)
        self.assertIsNone(missing["change"])
        self.assertEqual(missing["weeks"], 0)
