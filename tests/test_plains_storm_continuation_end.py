"""Check final-hour timing diagnostics without ever substituting missing hours."""

import unittest

import numpy as np

from scripts.fart_unified import continuation_end as ce


class Endpoints(unittest.TestCase):
    def setUp(self) -> None:
        b = np.full((6, 128, 128), 21, "f")
        c = b.copy()
        c[2, 3, 4] = 18
        c[5, 1, 1] = 19
        x = ce.choices.Pair(
            11,
            np.repeat(["A", "B"], 3),
            np.array([33, 34, 35, 35, 36, 37]),
            b,
            c,
            np.ones_like(b, bool),
            np.empty((6, 0)),
        )
        self.x = x
        self.model = {"issues": []}
        for lag, d in ((1, 10), (2, 11)):
            self.model[str(lag)] = {
                "area": {
                    "rate": 0.5,
                    "beta": [0.1] * (d + 1),
                    "mean": [0] * d,
                    "scale": [1] * d,
                }
            }

    def test_other_windows_never_supply_earlier_values(self) -> None:
        a = ce.last(self.x, self.model)
        self.x.b[:3] = 12
        b = ce.last(self.x, self.model)
        np.testing.assert_array_equal(a[1], b[1])
        self.assertFalse(np.array_equal(a[0], b[0]))
        self.x.h[2] = 36
        with self.assertRaises(ValueError):
            ce.last(self.x, self.model)

    def test_correct_initial_forecasts_are_disjoint(self) -> None:
        b = self.x.b[:3]
        c = self.x.m[:3]
        y = np.full_like(b, np.nan)
        y[:, 3, :3] = 22
        y[-1, 3, 0] = 8
        b[0, 3, 0] = 5
        c[0, 3, 1] = 5
        a = ce.coverage(y, b, c, c[-1])
        np.testing.assert_array_equal(a[1, :, :, 0], [[0, 1], [0, 2], [1, 0]])
        out = ce.coverage(y, b, c, b[-1])
        np.testing.assert_array_equal(a[..., :2], out[..., :2])
        y[0, 3, 0] = np.nan
        self.assertFalse(ce.coverage(y, b, c, b[-1])[1, 2].any())

    def test_no_missing_site_or_time_substitution(self) -> None:
        self.x.s[1] = "B"
        with self.assertRaises(ValueError):
            ce.last(self.x, self.model)
        with self.assertRaises(ValueError):
            ce.coverage(self.x.b[:2], self.x.b[:3], self.x.m[:3], self.x.b[2])
