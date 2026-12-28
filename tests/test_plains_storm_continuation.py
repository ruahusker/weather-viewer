"""Self-contained checks of the conditional timing calibration and ranks."""

import unittest
from datetime import UTC, datetime

import numpy as np

from scripts.fart_unified import continuation as net
from scripts.fart_unified import continuation_fit as fit
from scripts.fart_unified import continuation_score as score


class Continuation(unittest.TestCase):
    def setUp(self) -> None:
        self.valid = np.ones((128, 128), bool)
        self.last = np.full((128, 128), 18, "f")
        self.last[1, 1] = 23
        self.m = self.last.copy()
        self.old = np.zeros((2, 128, 128), np.uint8)
        self.old[:, 1, 1:3] = 80
        self.old[-1, 2, 1] = 83
        self.dates = [
            int(datetime(2024, m, 1, tzinfo=UTC).timestamp() // 3600)
            for m in range(1, 13)
        ]

    def row(self, lag: int = 2, weather: tuple | None = None) -> net.Points:
        return net.features(
            36, lag, self.old[-lag:], self.last, self.m, self.valid, weather
        )

    def test_age_order_and_unknown(self) -> None:
        self.assertEqual(len(self.row().cells), 2)
        self.assertEqual(len(self.row(1).cells), 3)
        self.old[-1, 1, 1] = 255
        self.assertEqual(self.row().cells.tolist(), [130])
        self.old[-1, 1, 2] = 20
        self.assertEqual(self.row().point[0, 2:].tolist(), [1, 0.25, 0])
        self.assertEqual(self.row(1).cells.tolist(), [257])
        self.valid[8, 2] = False
        with self.assertRaises(ValueError):
            self.row()

    def test_missing_geography_has_no_effect(self) -> None:
        self.old[:, 2:] = 255
        self.valid[2:] = False
        z = self.row()
        self.last[2:] = 60
        self.m[2:] = 60
        np.testing.assert_array_equal(z.x("area"), self.row().x("area"))
        np.testing.assert_array_equal(z.x("area"), z.x("area-rotated"))
        self.old[:] = 0
        self.valid[:] = True
        self.assertEqual(self.row().x("area").shape, (0, 11))

    def test_orientation_ablation_keeps_current_values(self) -> None:
        ok = np.ones((32, 32), bool)
        z = np.zeros((32, 32, len(net.FIELDS)), "f")
        z[0, 0, net.opportunities.SIGNALS.index("rh_change")] = 1.25
        a = self.row(2, (z, ok))
        self.assertEqual(a.x("humidity")[0, -1], 1.25)
        self.assertEqual(a.x("physics-rotated")[0, -len(net.FIELDS)], 0)
        np.testing.assert_array_equal(a.x("physics-rotated")[:, :11], a.x("area"))
        self.assertNotEqual(a.x("area")[0, -1], a.x("area-rotated")[0, -1])
        ok[-1, -1] = False
        b = self.row(2, (z, ok))
        np.testing.assert_array_equal(b.x("physics"), b.x("physics-rotated"))
        with self.assertRaises(ValueError):
            self.row().x("physics")

    def make(self, t: int, lag: int) -> fit.Example:
        hit = np.full((128, 128), 20, "f")
        return fit.example(
            t,
            t + 37,
            self.row(lag),
            hit,
            self.last,
            self.last,
            self.m,
            hit,
            self.m if lag == 2 else None,
        )

    def test_outcomes_only_change_labels(self) -> None:
        sample = self.make(self.dates[0], 2)
        copy = self.last.copy()
        copy[1, 2] = np.nan
        a = fit.example(
            4, 8, self.row(), copy, copy, self.last, self.m, self.last, self.m
        )
        np.testing.assert_array_equal(a.point.x("area"), sample.point.x("area"))
        self.assertEqual(sample.prior_hit.sum(), 2)
        self.assertEqual(a.common.sum(), 1)
        self.assertEqual(a.prior_hit.sum(), 1)

    def test_folding_scoring_and_ineligible_cases(self) -> None:
        rows = [self.make(t, lag) for t in self.dates for lag in (1, 2)]
        p = fit.train(rows, False)
        rows[0].target[:] = True
        q = fit.train(rows, False)
        self.assertEqual(p["0"], q["0"])
        self.assertNotEqual(p["-1"], q["-1"])
        self.assertNotIn(self.dates[0], p["0"]["issues"])
        self.assertEqual(p["-1"]["2"]["area"]["n"], 24)
        with self.assertRaises(ValueError):
            score.measure(rows[0], p["-1"], net.LEVELS)
        a = score.measure(self.make(self.dates[0], 2), p["0"], net.LEVELS)
        np.testing.assert_array_equal(a[0, :, 2], np.ones(6))
        np.testing.assert_array_equal(a[0, :, :4], a[1, :, :4] + a[2, :, :4])
        rows[0].issue += 8784
        with self.assertRaises(ValueError):
            fit.train(rows, False)

    def test_no_fit_from_all_clear_targets(self) -> None:
        with self.assertRaises(ValueError):
            fit.solve(np.ones((8, 3)), np.zeros(8, bool), np.ones(8))
