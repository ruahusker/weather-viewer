"""Regression checks on heading scores and lead-dependent baselines."""

import unittest

import numpy as np
import torch

from scripts.fart_moisture import wind_network as model


class DirectionNetworkTest(unittest.TestCase):
    def test_reliability_inclusive_and_missing(self) -> None:
        p = np.array([[0.0, 0.5, 1.0, 0.75], [0.1, 0.2, 0.3, 0.4]])
        radians = np.deg2rad([[90.0, 45.0, -45.0, np.nan], [45.1, 0.0, 1.0, 90.0]])
        bins = model.reliability(radians, p)
        np.testing.assert_allclose(bins.sum(1), [[3, 1.5, 2], [4, 1.0, 2]])
        self.assertEqual(bins[0, -1, 2], 1)
        with self.assertRaises(ValueError):
            model.reliability(radians, p + 0.1)

    def test_lead_control_ignores_speed(self) -> None:
        names = [
            "lead",
            "speed",
            "direction_east",
            "previous_along",
            "near_balanced_along",
            "weak_previous_left",
        ]
        q = model.width(names, "lead")
        state = (model.Network(q, 0), np.zeros(q, "f"), np.ones(q, "f"))
        x = np.arange(30, dtype="f").reshape(5, 6)
        a, p = model.predict(state, x)
        x[:, 1:] = -999
        b, r = model.predict(state, x)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(p, r)
        self.assertTrue(np.all(abs(a) <= model.ref.LIMIT))

    def test_tiny_fit_has_bounded_turn(self) -> None:
        x = np.array([0, 1, 2, 3] * 8, dtype="f").reshape(-1, 1)
        y = model.ref.target(x.ravel() * 0.3)
        a = model.train(x, y, 6, "cpu", 2)
        turn, p = model.predict(a, x)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
        self.assertTrue(np.isfinite(turn).all())
        self.assertFalse(any(v.is_cuda for v in a[0].parameters()))
        with torch.no_grad():
            a[0].body[-1].bias[0] = float("nan")
        with self.assertRaises(ValueError):
            model.predict(a, x)
