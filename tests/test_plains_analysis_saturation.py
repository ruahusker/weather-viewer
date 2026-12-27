"""Propagation of moisture uncertainty and the developer-only radar pairing."""

import unittest

import numpy as np

from scripts.fart_analysis import influence
from scripts.fart_analysis import saturation as s


class Humidity(unittest.TestCase):
    def test_conditional_wet_tail(self) -> None:
        # All forecasts look the same. A quarter of profiles are near-saturated.
        x = np.full(4000, 80.0)
        y = np.tile(np.array([75.0, 75.0, 89.9, 100.0]), 1000)
        m = s.Moisture(np.stack([s.learn(x, y)] * 4))
        a, w = m.lookup(np.full((2, 4), 0.80), np.array([[0.95] * 4, [1.0] * 4]))
        np.testing.assert_allclose(w, 0.25)
        np.testing.assert_allclose(a[0], 0.0125)
        np.testing.assert_array_equal(a[1], 0)
        with self.assertRaises(ValueError):
            s.learn(x + 30, y)

    def test_no_lift_or_below_terrain(self) -> None:
        table = np.zeros((4, 101, 101))
        table[..., -1] = 1.0
        m = s.Moisture(table)
        a = np.zeros((2, 2, 20), "f")
        b = np.zeros((2, 2, 16), "f")
        a[1, :, 5:9] = np.log1p(4)
        a[1, :, 15:19] = np.log1p(1.5)
        b[:, 1, 3] = b[:, 1, 14] = 20
        u = m.diagnose(a, b)
        self.assertTrue(np.all(u[0] == 0))
        self.assertEqual(u[1, 0, 0], 0)
        self.assertGreater(u[1, 1, 1], 0)
        self.assertLess(u[1, 1, 1], u[1, 1, 0])
        self.assertEqual(u[1, 1, 2], 0)
        b[1, 0, 14] = np.nan
        with self.assertRaises(ValueError):
            m.diagnose(a, b)

    def test_centered_boxes(self) -> None:
        x = np.full((1, 128, 128), np.nan)
        x[0, 2:7, 2:7] = 21
        x[0, 7, 7] = 18
        x[0, 127, 127] = 26
        count, frac = influence.fields(x)
        self.assertEqual(count[0, 0, 0], 25)
        self.assertEqual(count[0, 1, 1], 1)
        self.assertEqual(count.sum(), 26)
        self.assertEqual(frac.sum(), 1)
        self.assertEqual(frac[0, 0, 0], 1)
