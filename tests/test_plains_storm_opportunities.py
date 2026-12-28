"""Future weather and missing observations must not select the history groups."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import opportunities as op


class ForecastWindows(unittest.TestCase):
    def setUp(self) -> None:
        self.h = np.arange(36, 42)
        self.site = np.repeat(["AAA", "BBB"], 3)
        self.y = np.full((6, 128, 128), np.nan, "f")
        self.b = np.zeros_like(self.y)
        self.mask = np.ones_like(self.b, dtype=bool)
        self.dry = np.zeros_like(self.mask)

    def cells(self) -> dict:
        x = op.bins(self.y, self.b, self.dry, self.mask, self.site, self.h)
        self.assertTrue((x[..., ::2] >= x[..., 1::2]).all())
        a = x.sum((0, 1, 2))
        return {
            k: tuple(a[2 * i : 2 * i + 2].tolist()) for i, k in enumerate(op.GROUPS)
        }

    def test_gap_uses_forecast_and_not_middle_radar(self) -> None:
        self.b[0, 0, :2] = 20
        self.b[1, 0, 1] = 22
        self.y[0, 0, :2] = 22
        self.y[2, 0, :2] = [20, 10]
        scores = self.cells()
        self.assertEqual((2, 1), scores["hit_two"])
        self.assertEqual((1, 1), scores["gap"])
        self.assertEqual((1, 0), scores["unbroken"])
        self.assertEqual((0, 0), scores["hit_one"])

    def test_no_leak_between_triples(self) -> None:
        self.b[2, 0, 0] = self.y[2, 0, 0] = 30
        self.y[2, 0, 1] = 0
        self.y[3, 0, :2] = 25
        self.dry[3, 0, :2] = True
        a = self.cells()
        self.assertEqual((2, 2), a["dry"])
        self.assertEqual((0, 0), a["new_dry"])
        self.assertEqual((0, 0), a["hit_one"])

    def test_only_measured_clear_then_suppressed(self) -> None:
        self.mask[:, 0, 3] = False
        self.y[0, 0, :4] = [0, np.nan, 20, 0]
        self.y[1, 0, :4] = 24
        self.dry[1, 0, :4] = True
        a = self.cells()
        self.assertEqual((3, 3), a["dry"])
        self.assertEqual((1, 1), a["new_dry"])
        self.assertEqual((5, 4), a["below"])

    def test_check_control_and_clock(self) -> None:
        self.b[0, 0, 0] = 7
        self.dry[0, 0, 0] = True
        with self.assertRaises(ValueError):
            self.cells()
        self.b[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.cells()
        self.b[0, 0, 0] = 0
        self.h[1] += 1
        with self.assertRaises(ValueError):
            self.cells()

    def test_physical_channel_order_and_past_only(self) -> None:
        x = np.zeros((1, 5, 3, 32, 32, 21), "f2")
        x[..., -1] = 1
        x[0, 2, 0, :, :, 3] = 0.25
        x[0, 2, 1, :, :, 3] = 0.375
        x[0, 0, 1, :, :, 3] = 0.125
        x[0, 2, 2, :, :, [8, 13, 18]] = 0.5
        x[0, 0, 2, :, :, 6] = 0.75
        vals, ok = op.signals(x)
        self.assertTrue(ok.all())
        self.assertTrue(np.array_equal(vals[0, 0, 0, :5], [0.25, 0.5, 0.5, 0.5, 0.25]))
        self.assertEqual(vals[0, 0, 0, op.SIGNALS.index("lift_change")], -0.75)
        x[0, 3:, ..., :15] = 4
        x[0, 1, 0, :, :, -1] = 0
        after, ok = op.signals(x)
        self.assertTrue(np.array_equal(vals[0], after[0]))
        self.assertFalse(ok[1].any())
        self.assertTrue(ok[[0, 2]].all())

    @patch.object(op, "DRAWS", 100)
    def test_common_comparator_and_no_pairs(self) -> None:
        x = np.zeros((2, 2, 2, len(op.GROUPS), len(op.SIGNALS), 2))
        x[:, 0, 1, 0, :, 1] = 10
        x[:, 0, 1, 0, 0, 0] = 5
        x[:, 0, 1, 0, 1, 0] = 10
        out = op.report(x, np.array([440548, 441140]))
        a = out["same_site"]["late"]
        self.assertAlmostEqual(0.5, a["all"]["rh_peak"]["delta"])
        self.assertEqual([0.5, 0.5], a["all"]["rh_peak"]["delta_ci"])
        self.assertIsNone(a["gap"])
        x[0, 0, 1, 0, 0, 1] = 8
        with self.assertRaises(ValueError):
            op.report(x, np.array([440548, 441140]))
