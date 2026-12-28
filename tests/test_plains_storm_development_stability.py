"""Independent recovery of spatial counts and case-deletion checks."""

import unittest

import numpy as np

from scripts.fart_unified import development_stability as s


class Stability(unittest.TestCase):
    def setUp(self) -> None:
        self.n = np.zeros((6, 2, 4, len(s.metrics.TOTALS)), float)
        self.n[:, :, :, :8] = [2000, 50, 70, 25, 17.0, 150.0, 60.0, 130.0]
        self.n[:, 1, 1, :8] = [2000, 50, 80, 28, 19.0, 150.0, 77.0, 130.0]
        self.n[-1, 1, 1, 3] = 40
        self.p = np.tile([20.0, 6.0, 7.0, 10.0, 11.0, 70.0, 70.0], (6, 1))

    def test_pooled_rates_and_single_case_effect(self) -> None:
        summary = s.ranges(self.n, self.p, np.arange(6))
        self.assertEqual(summary["groups"], 6)
        far = summary["result"]["far"]
        self.assertAlmostEqual(far["difference"], 1 - 30 / 80 - (1 - 25 / 70))
        self.assertEqual(far["beyond_margin"], 1)
        self.assertEqual(far["most_adverse_removal"], "5")
        self.assertAlmostEqual(summary["result"]["equal_area20"]["difference"], 1 / 70)
        self.assertAlmostEqual(
            summary["result"]["false_per_1000"]["difference"], 5000 / 1950
        )
        self.assertEqual(summary["result"]["false_per_1000"]["beyond_margin"], 1)

    def test_blocks_and_unknown_groups(self) -> None:
        x = np.arange(7)
        labels = np.array(["z", "z", "z", "a", "a", "b", "b"])
        np.testing.assert_array_equal(s.blocks(x, labels), [21, 14, 10, 18])
        with self.assertRaises(ValueError):
            s.blocks(x, labels[:2])
        with self.assertRaises(ValueError):
            s.totals(self.n, self.p[1:])
        with self.assertRaises(ValueError):
            s.ranges(self.n, self.p, np.zeros(len(self.n)))
        self.n[1, 0, 1, 1] = 77
        with self.assertRaises(ValueError):
            s.totals(self.n, self.p)
