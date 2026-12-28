"""Duration classification, time integrity, and single-day comparisons."""

import unittest

import numpy as np

from scripts.fart_windows import (
    coherence,
    duration,
    duration_check,
    duration_rank,
    verify,
)


class DurationTests(unittest.TestCase):
    def test_membership_and_missing_period(self) -> None:
        y = np.array([0, 0, 1, 0, 0, 1, 1, 1, np.nan, 1]).reshape(1, 10, 1)
        np.testing.assert_array_equal(duration.state(y).ravel(), [0, 1, 2, 3, np.nan])
        with self.assertRaises(ValueError):
            duration.state(y + 2.0)

    def test_only_wet_pairs_in_training(self) -> None:
        state = np.tile(np.array([0.0, 1, 2, 3, np.nan]), 25)
        x = np.stack([np.ones_like(state), np.nan_to_num(state)], axis=-1)
        beta, count = duration.learn(x, state)
        self.assertEqual(count, {"first": 25, "last": 25, "both": 25})
        x[~(state > 0)] = 9.0
        second, _ = duration.learn(x, state)
        np.testing.assert_allclose(second, beta)
        with self.assertRaises(ValueError):
            duration.learn(x, np.nan_to_num(state) * 0)

    def test_loss_gradient(self) -> None:
        rng = np.random.default_rng(131)
        x = rng.normal(size=(25, 4))
        y = rng.integers(3, size=len(x))
        b = rng.normal(size=12)
        _, g = duration.objective(b, x, y)

        def loss(v: np.ndarray) -> float:
            return duration.objective(v, x, y)[0]

        finite = np.array(
            [(loss(b + a) - loss(b - a)) / 2e-6 for a in np.eye(12) * 1.0e-6]
        )
        np.testing.assert_allclose(g, finite, atol=1.0e-8)

    def test_forecast_cannot_cross_boundaries(self) -> None:
        fields = np.full((3, 7, 60, 2), 0.2, "f")
        fields[:, 6] = 0.65
        fields[0, 5, :, 1] = 0
        weights = np.random.default_rng(167).normal(size=(len(duration.FEATURES), 3))
        base = {
            "1-12": {"weight": 0.3},
            "13-36": {"weight": 0.5},
            "37-60": {"weight": 0.7},
        }
        _, s = duration.classic(fields, base)
        issued, _ = duration.generate(fields, s, weights)
        joint = coherence.joint(issued, s)
        np.testing.assert_allclose(joint.sum(2), 1, atol=1.0e-9)
        np.testing.assert_allclose(joint[:, :, 0], 1 - s)
        self.assertTrue((issued[0, :, 1] == 0).all())
        self.assertTrue((issued[1:, :, 0] >= 0.2 - 1.0e-7).all())
        self.assertTrue((issued[1:, :, 0] <= 0.6 + 1.0e-7).all())

    def test_earlier_only_maps_to_first_half(self) -> None:
        x = np.full((1, 7, 60, 1), 0.2)
        b = np.zeros((len(duration.FEATURES), 3))
        b[0, 0] = 6.0
        p, _ = duration.generate(x, np.full((1, 10, 1), 0.6), b)
        self.assertTrue((p[:, 0::2] > p[:, 1::2]).all())

    def test_brier_recount_and_complete_cases(self) -> None:
        raw = np.array([0, 1, 1, 0, 0, 0, 1, 0], float).reshape(1, 8, 1)
        y = raw.copy()
        y[0, 5, 0] = np.nan
        ok = np.where(np.isfinite(y), y, 0)
        pred = np.maximum(ok[:, ::2], ok[:, 1::2])
        r = duration_check.check(
            y, np.repeat(pred, 2, axis=1), ok, pred, verify.draws(1)
        )
        self.assertEqual((r["complete"], r["wet"], r["one"]), (3, 3, 3))
        self.assertEqual(r["scores"]["halves"]["new"], 0.0)
        self.assertEqual(r["scores"]["joint"]["old"], 2.0)
        self.assertEqual(r["fields"]["old"]["wins_on_single"]["value"], 0.5)
        self.assertEqual(r["fields"]["new"]["wins_on_single"]["value"], 1.0)

    def test_equal_calls_and_boundary_ties(self) -> None:
        p = np.array([0.1, 0.8, 0.8, 0.7])
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(duration_rank.best(p, y, 1), 0.5)
        self.assertEqual(duration_rank.best(p, y, 4), 2)
        self.assertEqual(duration_rank.best(p, y, 0), 0)
        with self.assertRaises(ValueError):
            duration_rank.best(p, y, 5)
        shape = (1, 2, 4)
        old = np.broadcast_to(p, shape)
        new = np.broadcast_to(y, shape)
        tab = duration_rank.matched(old, new, new, 0.75, verify.draws(1))
        self.assertEqual(tab["calls"], 4)
        self.assertEqual(tab["previous_hits"], 2)
        self.assertEqual(tab["equal_calls_hits"], 4)
