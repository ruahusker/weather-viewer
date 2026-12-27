"""Geographic, observed coverage and probability score checks."""

import unittest

import numpy as np

from scripts.fart_moisture.metrics import reliability
from scripts.fart_moisture.review import breakdown, validation


class ReviewTests(unittest.TestCase):
    def test_unambiguous_partition(self) -> None:
        t = np.arange(5) * 24
        late = np.array([13, 35, 36, 48, 60])
        lon = np.array([-95, -104, -121, -105, -90])
        size = np.array([100, 10, 0, 111, 112])
        m = breakdown(t, late, lon, size)
        for labels in [
            ("winter",),
            ("organized", "small", "clear"),
            ("west", "central", "east"),
        ]:
            np.testing.assert_array_equal(sum(m[k] for k in labels), m["late"])
        self.assertTrue(m["central"][3])
        self.assertTrue(m["organized"][4])

    def test_paired_probability_error_uses_cells_as_denominator(self) -> None:
        truth = [
            np.full((n, 4), i % 2, dtype=bool) for i, n in enumerate([10, 50, 20, 40])
        ]
        bins = np.array(
            [
                [
                    reliability(y.astype(float), y),
                    reliability(np.zeros_like(y, dtype="f"), y),
                ]
                for y in truth
            ]
        )
        mse = np.array([[np.zeros(4), y.sum(0)] for y in truth])
        obs = bins[:, 0].sum(2)[..., [0, 2]]
        d = np.arange(4) * 168
        report = validation(["perfect", "dry"], bins, mse, obs, d, 100)
        self.assertEqual(report["perfect"]["20"]["brier"], 0.0)
        self.assertEqual(report["dry"]["20"]["brier"], 0.75)
        self.assertEqual(report["dry"]["20"]["observed"], 0.75)
        self.assertEqual(report["dry"]["35"]["calibration_error"], 0.75)
        self.assertEqual(report["perfect"]["20"]["paired"]["dry"][0], -0.75)
        with self.assertRaises(ValueError):
            validation(["perfect", "dry"], bins, mse, obs + 1, d, 100)
