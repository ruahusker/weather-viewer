"""Conditional map compromises preserve reference intensities, times and support."""

import unittest

import numpy as np

from scripts.fart_unified import choices
from scripts.fart_unified import continuation_maps as maps


class ContinuationMaps(unittest.TestCase):
    def setUp(self) -> None:
        self.h = np.array([15, 16, 42])
        b = np.full((3, 128, 128), 14, "f")
        b[:, 2, 2] = 38
        b[:, 0, 0] = 0
        b[:, 3, 4] = 20
        c = b.copy()
        c[1:, 4:9, 1:12] = 21
        c[1:, 0, 0] = 8
        c[1:, 3, 4] = 0
        self.x = choices.Pair(
            10,
            np.array(["a", "b", "c"]),
            self.h,
            b,
            c,
            np.ones_like(b, bool),
            np.empty((3, 0)),
        )
        self.prior = np.full((3, 2, 128, 128), 80, np.uint8)
        self.fit = {"issues": [12]}
        for lag, n in [(1, 10), (2, 11)]:
            record = {
                "rate": 0.5,
                "mean": [0] * n,
                "scale": [1] * n,
                "beta": [0] * (n + 1),
            }
            self.fit[str(lag)] = {"area": record}

    def predict(self) -> dict:
        return maps.forecasts(self.x, self.prior, self.fit, maps.ECHO)

    def test_half_blend_and_protection(self) -> None:
        self.x.m[0] = self.x.b[0]
        r = self.predict()
        for z in r.values():
            self.assertTrue(np.array_equal(z >= 5, self.x.m >= 5))
            self.assertTrue(np.array_equal(z[0], self.x.b[0]))
            self.assertTrue(np.array_equal(z[:, 2, 2], self.x.b[:, 2, 2]))
        self.assertAlmostEqual(
            10 ** (float(r["half"][2, 4, 1]) / 10), 0.5 * (10**1.4 + 10**2.1), places=4
        )
        np.testing.assert_array_equal(r["half"], r["area"])
        self.assertGreater(r["half"][2, 4, 1], r["tenth"][2, 4, 1])

    def test_unavailable_and_clear_history(self) -> None:
        self.prior[1, 0] = 255
        self.prior[2] = 0
        for z in self.predict().values():
            np.testing.assert_array_equal(z, self.x.m)

    def test_ordered_lag_weights_and_direction(self) -> None:
        self.x.b[2, 4, 2] = 28
        self.fit["1"]["area"]["beta"][0] = 1
        self.fit["2"]["area"]["beta"][0] = -1
        r = self.predict()
        self.assertGreater(r["area"][2, 4, 1], r["half"][2, 4, 1])
        self.assertGreater(r["area"][2, 4, 2], r["half"][2, 4, 2])
        self.prior[2, 1] = 0
        r = self.predict()
        self.assertLess(r["area"][2, 4, 1], r["half"][2, 4, 1])
        self.assertLess(r["area"][2, 4, 2], r["half"][2, 4, 2])

    def test_missing_physics_is_neutral(self) -> None:
        weather = (
            np.ones((3, 32, 32, len(maps.net.FIELDS)), "f"),
            np.zeros((3, 32, 32), bool),
        )
        for key in ("1", "2"):
            record = self.fit[key]["area"]
            self.fit[key]["humidity"] = {
                "rate": 0.5,
                "mean": record["mean"] + [0],
                "scale": record["scale"] + [1],
                "beta": [1] + [0] * len(record["beta"]),
            }
        r = maps.forecasts(self.x, self.prior, self.fit, ("humidity", "half"), weather)
        np.testing.assert_array_equal(r["humidity"], r["half"])

    def test_reject_self_prediction_and_missing_lead(self) -> None:
        self.fit["issues"].append(10)
        with self.assertRaises(ValueError):
            self.predict()
        self.fit["issues"].pop()
        self.x.h[0] = 12
        with self.assertRaises(ValueError):
            self.predict()
