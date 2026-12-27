"""Check the 2025 ranking diagnostic and its 3 km synthesis candidates."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import storm_density as density
from scripts.fart_moisture import storm_rank as rank
from scripts.fart_moisture import storm_synthesis as prior


class Skill(unittest.TestCase):
    def test_proportional_credit_for_ties(self) -> None:
        scores = np.array([0.0, 0.3, 0.3])
        truth = np.array([0, 10, 0])
        valid = np.array([25, 20, 20])
        area = np.array([0.5, 1.0, 1.5])
        x = rank.ranked(scores, truth, valid, area)
        np.testing.assert_array_equal(
            x, rank.ranked(scores[::-1], truth[::-1], valid[::-1], area)
        )
        np.testing.assert_allclose(x[:, 0], 0.25)
        np.testing.assert_allclose(x[:, 2], 0.3)
        expected = area * 0.25 / (1 + area - area * 0.25)
        np.testing.assert_allclose(x[:, 1], expected)

    def test_fixed_threshold_covers_all_ties(self) -> None:
        p = np.array([0.04, 0.10, 0.10, 0.21])
        y = np.array([0, 1, 1, 2])
        n = np.array([3, 3, 3, 3])
        c = rank.thresholds(p, y, n)
        for threshold, row in zip(rank.THRESHOLDS, c):
            np.testing.assert_array_equal(
                row, [y[p >= threshold].sum(), n[p >= threshold].sum(), 4, 12]
            )
        with self.assertRaises(ValueError):
            rank.ranked(p, y, n * 0, np.array([1.0]))

    def test_shared_strong_echo_and_no_manufactured_cores(self) -> None:
        rng = np.random.default_rng(912)
        shape = (80, 80)
        mask = np.ones(shape, bool)
        mask[-4:] = False
        x = rng.normal(size=shape).astype("f")
        weather = np.zeros((*shape, 5), "f")
        weather[..., 0] = 0.2
        air = np.zeros((*shape, 4), "f")
        wind = np.zeros((*shape, 2), "f")
        high = np.full(shape, 19.7, "f")
        high[~mask] = 0
        high[13:23, 17:24] = 35.3
        low = np.clip(high - 2, 0, 60)
        low[18:37, 40:55] = 47.0
        for rate in (0.05, 0.3):
            cover = np.full((*shape, 8), rate, "f")
            cover[..., 4:] = rate * 1.7
            state = prior.State.compute(mask, weather, x, low, cover, air, wind)
            for d in density.designs().values():
                before = high if d.anchored else low
                z = d.predict(state, 48, high, low)
                self.assertTrue(np.all(z[~mask] < 5))
                self.assertTrue(np.isfinite(z).all())
                np.testing.assert_array_equal(z >= 35, before >= 35)
                np.testing.assert_array_equal(z[z >= 35], before[before >= 35])
            with self.assertRaises(ValueError):
                density.Density().predict(state, 61, high, low)


if __name__ == "__main__":
    unittest.main()
