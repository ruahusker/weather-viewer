"""Forecast window and station reliability invariants."""

import unittest

import numpy as np

from scripts.fart_windows import check_instruments, fit, gauges, recount, verify


class GaugeTests(unittest.TestCase):
    def test_trace_missing_threshold(self) -> None:
        amount = np.array([[0.0, 0.01, 0.1, np.nan]], "f2")
        np.testing.assert_array_equal(gauges.wet(amount), [[0, 1, 1, np.nan]])
        for val in (-0.01, 8.1, np.inf):
            with self.assertRaises(ValueError):
                gauges.wet(np.array([val]))

    def test_complete_window_crosses_midnight(self) -> None:
        t = int(np.datetime64("2018-01-31T22", "h").astype("int64"))
        x = np.array([[1, 1], [0, np.nan], [0, 0], [0, 0], [0, 1]], "f")
        known, wet = gauges.count_windows(x, t, 3)
        np.testing.assert_array_equal(known[1, :3], [[1, 0], [1, 0], [1, 1]])
        np.testing.assert_array_equal(wet[1, :3], [[1, 0], [0, 0], [0, 1]])
        self.assertEqual(known[0].sum(), 0)
        v, k = recount.rolling(x == 1, np.isfinite(x))
        np.testing.assert_array_equal(k[2:], known[1, :3])
        np.testing.assert_array_equal(v[2:], wet[1, :3])

    def test_no_station_reports_uses_month(self) -> None:
        x = np.zeros((2, 12, 24, 2), int)
        x[0, :, :, 1] = 10
        x[1, :, :, 1] = 1
        np.testing.assert_allclose(gauges.frequency(x), 0.1)
        x[1, 8, 6, 1] = 11
        with self.assertRaises(ValueError):
            gauges.frequency(x)


class WindowTests(unittest.TestCase):
    def test_fixed_calendar_clocks(self) -> None:
        t = np.array([300, 600])
        np.testing.assert_array_equal(fit.closes(t, 3)[:, 0], t + 3)
        np.testing.assert_array_equal(fit.closes(t, 3)[:, -1], t + 60)
        a = np.zeros((2, 60, 2))
        a[0, 2, 0] = 1
        a[0, 3, 1] = 1
        a[0, 4, 1] = np.nan
        launch = np.zeros((2, 2))
        launch[1, 0] = np.nan
        q = fit.evaluate_target(a, launch, 3)
        np.testing.assert_array_equal(q[0, :2], [[1, 0], [0, np.nan]])
        self.assertTrue(np.isnan(q[1, :, 0]).all())

    def test_probability_bounds(self) -> None:
        p = np.full((2, 60, 2), 0.2)
        lo, hi = fit.endpoints(p, 3)
        np.testing.assert_allclose(lo, 0.2)
        np.testing.assert_allclose(hi, 1 - 0.8**3)
        self.assertAlmostEqual(
            fit.fit_weight(lo + 0.325 * (hi - lo), lo, hi)["weight"], 0.325
        )
        for desired in [0, 1]:
            y = np.full_like(p, desired)[:, :20]
            self.assertEqual(fit.fit_weight(y, lo, hi)["weight"], desired)
        with self.assertRaises(ValueError):
            fit.endpoints(p + 1, 3)
        with self.assertRaises(ValueError):
            fit.fit_weight(hi, np.ones_like(lo), hi)

    def test_no_leak_between_forecast_arms(self) -> None:
        fc = {
            "prob": np.full((1, 60, 3), 0.2),
            "launch": np.array([[0, 0.01, np.nan]]),
            "issues": np.array([400]),
            "six": np.full((1, 55, 3), 0.6),
        }
        rates = np.full((4, 12, 24, 3), 0.1)
        a = fit.make(fc, 6, {}, rates)
        self.assertEqual(a["forecast"].shape, (1, 10, 3))
        np.testing.assert_allclose(a["forecast"], 0.6)
        np.testing.assert_allclose(a["climate"], 0.1)
        np.testing.assert_array_equal(a["hold"][0, 0], [0, 1, np.nan])
        fc["six"][:, 6] = 0
        with self.assertRaises(ValueError):
            fit.make(fc, 6, {}, rates)


class OrderingTests(unittest.TestCase):
    def test_ties_get_fractional_credit(self) -> None:
        y = np.eye(4)
        p = np.array([[1, 1, 1, 1], [0, 1, 1, 0], [0, 0, 1, 0], [0, 1, 0, 0]])
        np.testing.assert_array_equal(verify.top_credit(y, p), [0.25, 0.5, 1, 0])
        with self.assertRaises(ValueError):
            verify.top_credit(y * 0, p)

    def test_exact_groups_and_conditioning(self) -> None:
        z = np.zeros((2, 4, 3))
        z[:, 0, 1:] = 1
        z[1, 2, 1] = np.nan
        pred = np.nan_to_num(z) * 0.8
        start = np.zeros((2, 1, 3))
        start[:, :, 2] = 1
        models = {"forecast": pred, "max": pred, "climate": np.full_like(z, 0.05)}
        a = verify.timing(z, models, start, verify.draws(2))
        self.assertEqual(a["complete"], 5)
        self.assertEqual(a["top_slot"]["any"]["single_wet"], 3)
        self.assertEqual(a["top_slot"]["dry_at_start"]["single_wet"], 1)
        self.assertEqual(a["top_slot"]["any"]["top"]["climate"]["value"], 0.25)
        self.assertEqual(a["top_slot"]["any"]["top"]["forecast"]["value"], 1)
        self.assertGreater(a["timing"]["flat"]["skill"]["value"], 0)
        self.assertGreater(a["timing"]["reversed"]["skill"]["value"], 0)

    def test_reliability_includes_one(self) -> None:
        rows = verify.reliability(np.array([0.0, 1.0, 1.0]), np.array([0.0, 0.05, 1.0]))
        self.assertEqual(sum(v["n"] for v in rows), 3)
        self.assertEqual(rows[1]["n"], 1)
        self.assertEqual(rows[-1]["n"], 1)


class IndependentGaugeTests(unittest.TestCase):
    def test_instrument_threshold_in_original_resolution(self) -> None:
        x = np.array([0.0, 0.1, 0.2, 0.3, 0.5, np.nan]) / 25.4
        np.testing.assert_array_equal(check_instruments.wet(x), [0, 0, 0, 1, 1, np.nan])

    def test_nearest_qualifying_gauge(self) -> None:
        book = [{"lon": 2, "lat": 0}, {"lon": 0, "lat": 0}, {"lon": 3, "lat": 0}]
        loc, km = check_instruments.nearest(
            [{"lon": 0.1, "lat": 0}],
            np.array([1, 2, 0]),
            np.array([False, True, True]),
            book,
        )
        self.assertEqual(loc[0], 2)
        self.assertAlmostEqual(km[0], 211.27, places=1)
