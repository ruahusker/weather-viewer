"""Checks for held-aside date groups, forecast-only estimates and matched reports."""

import unittest

import numpy as np

from scripts.fart_windows import (
    cooling,
    low_metrics,
    minimum,
    new_dates,
    replay_metrics,
)


class ExtraDatesTests(unittest.TestCase):
    def test_sample_whole_dates(self) -> None:
        b = replay_metrics.blocks(np.array([48, 55, 72, 84, 96]))
        np.testing.assert_array_equal(b[:, 0], b[:, 1])
        np.testing.assert_array_equal(b[:, 2], b[:, 3])
        np.testing.assert_array_equal(b[:, [0, 2, 4]].sum(1), np.full(len(b), 3))
        with self.assertRaises(ValueError):
            replay_metrics.blocks(np.array([48, 55, 55]))

    def test_six_chance_is_for_trailing_hours(self) -> None:
        x = np.zeros((1, 7, 60, 1))
        x[:, 5, 5] = 0.6
        x[:, 6, 5:] = 0.2
        p = new_dates.six(x)
        self.assertEqual(p.shape, (1, 55, 1))
        np.testing.assert_array_equal(p[0, :6, 0], np.full(6, 0.6))
        self.assertEqual(p[0, 6:, 0].sum(), 0)
        x[:, 6, 5] = 0.9
        self.assertEqual(new_dates.six(x)[0, 0, 0], 0.6)

    def test_unequal_cases_and_missing_observations(self) -> None:
        ok = np.array([[True, True], [True, False]])
        x = np.array([[1, 2], [3, np.nan]])
        y = np.array([[0, 0], [3, 5]])
        b = replay_metrics.blocks(np.array([24, 48]))
        errors = low_metrics.paired({"a": x, "b": y}, ok, b)
        self.assertEqual(errors["n"], 3)
        self.assertEqual(errors["results"]["a"]["mean"]["value"], 2)
        self.assertEqual(errors["results"]["b"]["minus"]["a"]["value"], -1)
        with self.assertRaises(ValueError):
            low_metrics.paired({"a": x}, ~ok, b)


class EstimateTests(unittest.TestCase):
    def test_daylight_and_dewpoint_cap(self) -> None:
        t = np.array([24.0, 50, 65, 35, 25])
        d = t - np.array([1, 5, 4, 7, 10])
        k = cooling.gate(t, np.array([-0.5, -0.5, -0.5, 0.9, -0.5]))
        x = cooling.apply(t, d, np.array([-5, 7, -6, -5, -9]), k)
        np.testing.assert_allclose(x, [23, 52.5, 65, 35, 22.5])
        with self.assertRaises(ValueError):
            cooling.apply(t, t + 1, 0, k)

    def test_solar_time_depends_on_longitude(self) -> None:
        sun, _ = cooling.geometry(
            np.array([[12, 24]]), np.array([0.0, -180]), np.zeros(2)
        )
        self.assertGreater(sun[0, 0, 0], 0.9)
        self.assertLess(sun[0, 0, 1], -0.9)
        np.testing.assert_allclose(sun[0, 0], -sun[0, 1], atol=0.001)

    def test_no_join_to_next_period_or_issue(self) -> None:
        rng = np.random.default_rng(8)
        x = rng.uniform(size=(2, 7, 60, 1))
        coords = np.array([-90]), np.array([32])
        when = np.array([100, 245])
        low, design = minimum.design(x, when, 0, *coords)
        first, _ = cooling.predictors(x[:1], when[:1], *coords)
        x[1] = 0
        together, _ = cooling.predictors(x, when, *coords)
        np.testing.assert_array_equal(first[0], together[0])
        x[0, :, 24:] = 0
        new, check = minimum.design(x, when, 0, *coords)
        np.testing.assert_array_equal(new[0], low[0])
        np.testing.assert_array_equal(design[0], check[0])

    def test_quantile_gradient(self) -> None:
        rng = np.random.default_rng(19)
        beta = rng.normal(size=5)
        x = rng.normal(size=(300, 5))
        y = rng.normal(size=300)
        q = 0.1
        _, g = minimum.objective(beta, x, y, q)

        def value(b: np.ndarray) -> float:
            return minimum.objective(b, x, y, q)[0]

        diff = np.array(
            [
                (value(beta + r) - value(beta - r)) / 2.0e-6
                for r in 1.0e-6 * np.eye(len(beta))
            ]
        )
        np.testing.assert_allclose(g, diff, atol=1.0e-7)

    def test_frozen_quantile_cdf_and_range(self) -> None:
        q = np.array(
            [
                minimum.PROB * 20 + 22,
                np.full_like(minimum.PROB, 32),
                np.full_like(minimum.PROB, 50),
            ]
        )
        np.testing.assert_allclose(low_metrics.probability(q), [0.50, 0.99, 0.01])
        q[0, 2] = 88
        with self.assertRaises(ValueError):
            low_metrics.probability(q)
        y = np.array([1, 2, 4, 5])
        np.testing.assert_array_equal(
            low_metrics.interval_loss(y, np.full(4, 2), np.full(4, 4)), [12, 2, 2, 12]
        )
        with self.assertRaises(ValueError):
            low_metrics.interval_loss(y, y + 1, y)

    def test_location_eligibility_independent_of_forecast(self) -> None:
        y = np.full((1, 84, 4), 34.0)
        y[0, 25:27, 0] = 31
        y[0, 23, 1] = 32
        y[0, 19, 2] = np.nan
        x = np.full((1, 60, 4), 35.0)
        alt = x.copy()
        alt[:, :2] = 31.5
        b = replay_metrics.blocks(np.array([48]))
        result = low_metrics.freeze_h(y, {"fart": x, "estimate": alt}, b)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["events"], 1)
        self.assertEqual(result["models"]["estimate"]["within_three"], 1)
        self.assertEqual(result["extra_false_per_1000"]["estimate"]["value"], 1000)
