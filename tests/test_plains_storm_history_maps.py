"""Causal use of the two previous FART fields with a frozen area control."""

import unittest
from datetime import UTC, datetime

import numpy as np

from scripts.fart_unified import history_maps as hm


class Controls(unittest.TestCase):
    def setUp(self) -> None:
        self.rate = np.tile(
            np.array([[0.2, 0.4] * 4, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]], "f")[
                None
            ],
            (2, 1, 1),
        )
        self.old = np.zeros((2, 2, 128, 128), "u1")
        self.old[:, 0] = 80
        self.h = np.array([15, 55])
        b = np.full((2, 128, 128), 19, dtype="f")
        b[:, 1, 2] = 35
        b[:, 2, 2] = 4
        self.x = hm.choices.Pair(
            0,
            np.array(["AAA", "BBB"]),
            self.h,
            b,
            b.copy(),
            np.ones_like(b, bool),
            np.empty(0),
        )

    def test_time_order_and_reversal(self) -> None:
        a, p, v = hm.probabilities(self.x, self.old, self.rate)
        self.assertTrue(v.all())
        self.assertAlmostEqual(a[0, 0, 0], 0.2)
        self.assertAlmostEqual(p[0, 0, 0], 0.25 * 0.2 + 0.75 * 0.5, places=6)
        self.assertAlmostEqual(p[0, 1, 2], 0.25 * 0.4 + 0.75 * 0.6, places=6)
        _, q, _ = hm.probabilities(self.x, self.old, self.rate, True)
        self.assertAlmostEqual(q[0, 0, 0], 0.25 * 0.2 + 0.75 * 0.3, places=6)

    def test_unknowns_remain_unchanged(self) -> None:
        self.old[:, 1] = hm.lagged.UNKNOWN
        a, p, v = hm.probabilities(self.x, self.old, self.rate)
        self.assertFalse(v.any())
        self.assertTrue(np.array_equal(a, p))
        for key in hm.NAMES:
            z = hm.predict(self.x, self.old, self.rate, key)
            self.assertTrue(np.array_equal(z, self.x.m))

    def test_protection_and_clocks(self) -> None:
        self.old[1, 1, 5, 5] = hm.lagged.UNKNOWN
        self.x.mask[:, 0, 0] = False
        z = hm.predict(self.x, self.old, self.rate, "history-joint")
        self.assertTrue(np.array_equal(z[0], self.x.m[0]))
        self.assertTrue(np.array_equal(z[:, [1, 2], 2], self.x.m[:, [1, 2], 2]))
        self.assertEqual(z[1, 5, 5], 19)
        self.assertEqual(z[1, 0, 0], 19)
        self.assertGreater(z[1, 48, 48], 19)
        self.rate[0, 0, 4] = 0.8
        with self.assertRaises(ValueError):
            hm.probabilities(self.x, self.old, self.rate)

    def test_monthly_folds_exclude_own_reports(self) -> None:
        clock = np.array(
            [
                (int(datetime(2024, m, 1, tzinfo=UTC).timestamp() // 3600), h, 0)
                for m in range(1, 13)
                for h in (16, 42)
            ]
        )
        y = np.ones((len(clock), 8, 8), int)
        a = hm.rates(clock, y)
        y[0, 7, 7] += 30
        b = hm.rates(clock, y)
        self.assertEqual(a["0"], b["0"])
        self.assertNotEqual(a["-1"], b["-1"])
        self.assertNotIn(clock[0, 0], a["0"]["issues"])
        self.assertEqual(len(a["0"]["issues"]), 9)
        clock[0, 0] += 8784
        with self.assertRaises(ValueError):
            hm.rates(clock, y)
