"""Test the relationship between wet-hour tails, depth, median and calibration."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import rain_amount as amount
from scripts.fart_moisture import rain_distribution as dist
from scripts.fart_moisture import rain_lock, rain_samples, rain_score
from scripts.fart_moisture.forecasts import sha


class Liquid(unittest.TestCase):
    def test_order_after_round_trip(self) -> None:
        rng = np.random.default_rng(766)
        p = rng.uniform(0, 1, 10000).astype("f")
        a, b, c, d, e, u, f = rng.uniform(0, 1, (7, len(p))).astype("f")
        h = rng.integers(1, 61, len(p))
        s = rain_score.Scores(2025, amount.ALTERNATIVES)
        for name in rain_lock.TRIALS[1:]:
            candidate = amount.ALTERNATIVES[name]
            q, tenth, half = candidate.predict(h, p, a * p, a * b * p, c, d, e, u, f)
            s.check(name, p, tenth, half, q)
            self.assertFalse(s.quality[name][1:].any())
            lo, hi = amount.bounds(p, tenth, half)
            self.assertTrue((q >= lo - 1e-6).all() and (q <= hi + 1e-6).all())
        self.assertEqual(
            sha(rain_lock.DECISION),
            "c36cfa81de8be5d246327dce299dbb94e29ff752a850d0aeed500021b49ac336",
        )

    def test_zero_median_and_monotonicity(self) -> None:
        x = np.zeros((3, len(dist.LEVELS)), "f")
        x[0, :2] = [0.45, 0.23]
        x[1, :2] = [0.75, 0.25]
        x[2, :2] = [0.75, 0.50]
        np.testing.assert_allclose(
            dist.median(x), [0.0, np.sqrt(0.01 * 0.02), 0.02], atol=1.0e-6
        )
        x[0, 1] = 1.0
        with self.assertRaises(ValueError):
            dist.median(x)

    def test_hourly_union_and_training_boundary(self) -> None:
        model = dist.Calibration(
            "simple", np.zeros(4, "f"), np.ones(4, "f"), np.zeros((5, 13), "f"), 0.002
        )
        q = np.zeros((3, 24), "f")
        q[1, 0] = 0.025
        q[2, 5] = 0.9
        s = dist.gather(q, 0.03 * q, 60)
        p, med = model.predict(s)
        np.testing.assert_allclose(p[:, 0], [0.0, 0.025, 0.9])
        self.assertEqual(med[0], 0.0)
        self.assertTrue((np.diff(p, axis=-1) <= 0.0).all())
        with self.assertRaises(ValueError):
            dist.Calibration.fit(
                s.repeat(500, axis=0),
                np.zeros(1500),
                np.full(1500, rain_samples.timestamp(2026)),
            )
        with self.assertRaises(ValueError):
            dist.gather(q, 0.03 * q, 61)
        with self.assertRaises(ValueError):
            dist.gather(q[:, :23], 0.03 * q[:, :23], 24)
