"""Forecast window and station reliability invariants."""

import unittest

import numpy as np

from scripts.fart_windows import (
    check_instruments,
    coherence,
    consistency_check,
    fit,
    forward,
    gauges,
    preview,
    recount,
    verify,
)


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


class ConsistencyTests(unittest.TestCase):
    @staticmethod
    def periods(values: list[float]) -> np.ndarray:
        return np.array(values, dtype="d")[None, :, None]

    def test_overlapping_events_do_not_require_a_fixed_sum(self) -> None:
        h = self.periods([0.7, 0.3, 0.4, 0.6, 0.05, 0.0])
        x = self.periods([0.9, 0.64])
        p, total, info = coherence.project(h, x, self.periods([0.75]))
        np.testing.assert_allclose(p.ravel(), [0.75, 0.64])
        np.testing.assert_allclose(
            coherence.joint(p, total).ravel(), [0.25, 0.11, 0, 0.64]
        )
        self.assertEqual(info["original_short_above_six"], 1)

    def test_projection_on_line_and_endpoint(self) -> None:
        x = self.periods([0.3, 0.2, 0.2, 0.2])
        h = self.periods([0.2] * 6 + [0, 0, 0.2, 0.3, 0.3, 0.3])
        s = self.periods([0.7, 0.8])
        p, total, info = coherence.project(h, x, s)
        np.testing.assert_allclose(p.ravel(), [0.4, 0.3, 0.2, 0.6])
        self.assertEqual(info["original_sum_below_six"], 2)
        np.testing.assert_allclose(total, s)
        again, _, _ = coherence.project(h, p, s)
        np.testing.assert_allclose(again, p)
        np.testing.assert_array_equal(x.ravel(), [0.3, 0.2, 0.2, 0.2])

    def test_bounds_and_proximity_vs_feasible_points(self) -> None:
        rng = np.random.default_rng(105)
        h = rng.integers(0, 6, size=(12, 6, 2)) / 10
        s = np.minimum(1, h.sum(1, keepdims=True))
        s = np.maximum(
            h.max(1, keepdims=True),
            np.minimum(s, rng.integers(0, 11, size=s.shape) / 10),
        )
        x = rng.uniform(0, 1, (12, 2, 2))
        p, _, _ = coherence.project(h, x, s)
        opts = np.mgrid[0:101, 0:101].reshape(2, -1) / 100
        for t in range(len(h)):
            for i in range(h.shape[2]):
                hourly = h[t, :, i].reshape(2, 3)
                union = s[t, 0, i]
                valid = (
                    (opts >= hourly.max(1, keepdims=True) - 1e-10)
                    & (opts <= hourly.sum(1, keepdims=True) + 1e-10)
                    & (opts <= union + 1e-10)
                ).all(0) & (opts.sum(0) >= union - 1e-10)
                self.assertTrue(valid.any())
                closest = np.square(opts[:, valid] - x[t, :, i, None]).sum(0).min()
                self.assertLessEqual(
                    np.square(p[t, :, i] - x[t, :, i]).sum(), closest + 1e-10
                )

    def test_precision_and_malformed_grids(self) -> None:
        h = self.periods([0.1] * 6)
        x = self.periods([0.3, 0.3])
        s = self.periods([0.6002])
        with self.assertRaises(ValueError):
            coherence.project(h, x, s)
        p, total, _ = coherence.project(h, x, s, published=True)
        np.testing.assert_allclose(total, 0.6)
        np.testing.assert_allclose(p, x)
        for bad in [
            self.periods([0.601]),
            self.periods([0.09]),
            self.periods([np.nan]),
            s[0],
            self.periods([0.4, 0.4]),
        ]:
            with self.assertRaises(ValueError):
                coherence.project(h, x, bad, published=True)
        with self.assertRaises(ValueError):
            coherence.joint(x, s)
        with self.assertRaises(ValueError):
            coherence.matrix(s)

    def test_count_joint_outcomes_skipping_incomplete_pairs(self) -> None:
        y = self.periods([0, 0, 1, 0, 0, 1, 1, 1, np.nan, 1])
        report = consistency_check.check_groups(
            y, self.periods([0.4, 0.6] * 5), self.periods([1] * 5)
        )
        self.assertEqual([r["observed"] for r in report.values()], [1, 1, 1, 1])
        self.assertEqual(
            [r["issued_zero_but_observed"] for r in report.values()], [1, 0, 0, 1]
        )


class PreviewTests(unittest.TestCase):
    def test_quantized_odds_remain_coherent(self) -> None:
        three = np.array([0.202, 0.303, 0.61, 0.65]).reshape(1, 4, 1)
        six = np.array([0.505, 0.7]).reshape(1, 2, 1)
        raw = three.copy()
        p, s = preview.percent(three, six)
        self.assertTrue((p[:, ::2] + p[:, 1::2] >= s).all())
        self.assertTrue((np.maximum(p[:, ::2], p[:, 1::2]) <= s).all())
        np.testing.assert_array_equal(raw, three)
        v, t = preview.percent(three + 0.001, six + 0.001)
        self.assertEqual(v[0, 0, 0] + v[0, 1, 0], t[0, 0, 0])
        self.assertEqual(t[0, 0, 0], 51)

    def test_gauge_windows_skip_missing(self) -> None:
        x = np.zeros((1, 60, 1), "f2")
        x[0, 1] = np.nan
        x[0, 4:6] = [0.04]
        self.assertEqual(preview.amount(x, 3, gauge=True)[0, 0, 0], preview.MISSING)
        self.assertEqual(preview.amount(x, 3, gauge=True)[0, 1, 0], 8)
        self.assertEqual(preview.amount(x, 6, gauge=True)[0, 0, 0], preview.MISSING)
        with self.assertRaises(ValueError):
            preview.amount(x, 6, gauge=False)
        self.assertEqual(preview.amount(np.nan_to_num(x), 6, gauge=False)[0, 0, 0], 80)


class ProspectiveWindowTests(unittest.TestCase):
    def test_retrospective_hours_are_excluded(self) -> None:
        np.testing.assert_array_equal(forward.slots(6, 6), [])
        np.testing.assert_array_equal(forward.slots(6, 3), [1])
        np.testing.assert_array_equal(forward.slots(22, 3), [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(forward.slots(22, 6), [1, 2])
        for args in ((6, 2), (25, 6), (0, 3)):
            with self.assertRaises(ValueError):
                forward.slots(*args)

    def test_no_accumulation_as_event_and_no_incomplete_period(self) -> None:
        x = np.array([[[0.254, 0.2, 0.4], [0.1, 0.2, np.nan], [0, 0.15, 0]]], dtype="f")
        np.testing.assert_array_equal(forward.event(x), [[1, 0, np.nan]])
        with self.assertRaises(ValueError):
            forward.event(-x)

    def test_start_and_observed_completeness(self) -> None:
        hold = np.zeros((8, 4))
        hold[:, 2] = np.nan
        obs = np.zeros_like(hold)
        obs[0] = 1
        obs[3, 0] = 0.254
        obs[4, 3] = np.nan
        obs[-1] = 1
        forecast = np.zeros_like(hold)
        forecast[5, 1] = 0.3
        values = {
            k: {"rain": a}
            for k, a in (
                ("r29a", forecast),
                ("astra", np.zeros_like(hold)),
                ("observed", obs),
                ("hold", hold),
            )
        }
        odds = np.full((4, 4), 0.3)
        z = forward.compute(3, np.array([1]), values, odds, odds, np.full((12, 4), 0.1))
        self.assertEqual((z["n"], z["events"]), (2, 1))
        self.assertEqual(z["amount_calls"]["r29a"]["false"], 1)
        self.assertEqual(z["amount_calls"]["r29a"]["misses"], 1)
        self.assertEqual(z["amount_calls"]["astra"]["hits"], 0)
        self.assertAlmostEqual(z["probability"]["forecast"]["brier"], 0.29)
        with self.assertRaises(ValueError):
            forward.compute(3, np.array([0]), values, odds, odds, hold)
