"""Hold an observation week together across different issues and stations."""

import unittest

import numpy as np

from scripts.fart_moisture import innovation_report as summary


class Weather(unittest.TestCase):
    def test_forecasts_grouped_by_measurement_week(self) -> None:
        valid = summary.timestamp(2025) + np.array([15, 15, 108, 172])
        w = np.array([1.0, 1.0, 1.0, 10.0])
        row, n = summary.weekly(valid, w.reshape(-1, 1), draws=400)
        self.assertEqual(n, 2)
        self.assertEqual(row[0, 0], 13)
        self.assertEqual(set(row[1:, 0]), {6, 13, 20})
        with self.assertRaises(ValueError):
            summary.weekly(valid, w[:2])

    def test_pooled_ratios_require_matching_totals(self) -> None:
        valid = summary.timestamp(2025) + np.array([10, 184])
        a = np.array([[[3, 5, 9, 39], [3, 2, 6, 18]], [[2, -2, 4, 10], [2, -1, 3, 5]]])
        data = summary.report(a, valid, ["baseline", "test"])
        self.assertEqual(data["n"], 5)
        self.assertEqual(data["weeks"], 2)
        self.assertEqual(data["methods"]["test"]["errors"][1], 1.8)
        self.assertEqual(data["methods"]["test"]["difference"][:2], [-0.4, -0.8])
        a[0, 1, 0] += 1
        with self.assertRaises(ValueError):
            summary.report(a, valid, ["a", "b"])
