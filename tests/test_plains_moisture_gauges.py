"""Keep later rain amount verification blind to totals and avoiding repeat sites."""

import unittest

import numpy as np

from scripts.fart_moisture import rain_calendar as r


class GaugeSelection(unittest.TestCase):
    def test_valid_time_and_duplicate_controls(self) -> None:
        obs = np.zeros(40, r.FIELDS)
        obs["id"] = np.arange(len(obs)).astype(str)
        obs["id"][17] = obs["id"][8]
        obs["valid"] = 467899
        obs["valid"][:5] -= 1
        obs["valid"][-3:] += 1
        indices = r.choose(obs, 467899)
        np.testing.assert_array_equal(
            indices, [x for x in range(5, 37) if x not in (8, 17)]
        )
        subset = r.choose(obs, 467899, 12)
        self.assertEqual(len(subset), 12)
        self.assertTrue(np.isin(subset, indices).all())
        for key in ("water", "snow"):
            obs[key] = np.linspace(0, 6, len(obs))
        np.testing.assert_array_equal(r.choose(obs, 467899, 12), subset)

    def test_separate_launches_and_bounds(self) -> None:
        self.assertEqual(r.timestamp(2026) - r.timestamp(2025), 365 * 24)
        self.assertEqual({r.hour_of_day(d) for d in range(400)}, set(range(11, 17)))
        self.assertEqual(r.LEADS, (24, 42, 60))
        obs = np.zeros(1, r.FIELDS)
        obs["x"] = r.national_grid.WIDTH
        with self.assertRaises(ValueError):
            r.adjusted(obs)
