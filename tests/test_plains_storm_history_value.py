"""Test fixed forecast-history controls separately from measured transitions."""

import unittest

import numpy as np

from scripts.fart_unified import history_value as h


class HistoryTests(unittest.TestCase):
    def test_order_unknown_and_diagnostics(self) -> None:
        y = np.array([[[20, 0, 20]], [[0, 0, np.nan]], [[20, 0, 20]]], "f")
        b = np.array([[[0, 0, 0]], [[20, 0, 20]], [[20, 20, 0]]], "f")
        q = h.histogram(y, b)
        self.assertEqual(q.sum(), 2)
        self.assertEqual(q[5, 3], 1)
        self.assertEqual(q[0, 1], 1)
        p = np.broadcast_to(np.arange(8)[None, :] / 10, (4, 8))
        r = h.evaluate(np.array([1200]), q[None], p)
        self.assertEqual(r["by_prediction"][1][2], 1)
        self.assertEqual(r["predicted_wet"], [1, 1, 0, 0])
        self.assertEqual(r["correct_wet"], [0, 1, 0, 0])
        self.assertAlmostEqual(r["brier"]["combined"], 0.25)
        self.assertTrue(np.allclose(r["combined_minus_current"], 0))
        b[0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            h.histogram(y, b)

    def test_fit_never_uses_measured_history_as_feature(self) -> None:
        y = np.arange(1, 65).reshape(8, 8)
        r = h.forecast(y)
        self.assertTrue(
            np.array_equal(r, h.forecast(y.reshape(4, 2, 8)[::-1].reshape(8, 8)))
        )
        self.assertTrue(np.all(r[1, ::2] == r[1, 0]))
        self.assertTrue(np.all(r[1, 1::2] == r[1, 1]))
        self.assertTrue(np.array_equal(r[2, ::2], r[2, 1::2]))

    def test_rare_history_shrinks_towards_current(self) -> None:
        y = np.ones((8, 8), int)
        y[7, 7] += 10
        r = h.forecast(y)
        self.assertTrue(r[1, 7] < r[3, 7] < 14 / 18)
        y[:, 6:] = 0
        with self.assertRaises(ValueError):
            h.forecast(y)
