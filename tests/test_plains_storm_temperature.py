"""Paired ASOS timing and temperature pilot invariants."""

import unittest

import numpy as np

from scripts.fart_windows import temp_change as tc
from scripts.fart_windows import thermometers as th
from scripts.fart_windows import verify


class TemperatureTimingTests(unittest.TestCase):
    def test_freeze_at_start_and_end_hour(self) -> None:
        a = np.ones((1, 60, 4))
        a[0, :2, 0] = 0
        a[0, -2:, 1] = -1
        a[0, -1, 2] = 0
        a[0, 2::3, 3] = -0.1
        start = np.ones((1, 4))
        np.testing.assert_array_equal(tc.first(a, start, "freeze2"), [[1, 59, 0, 0]])
        np.testing.assert_array_equal(tc.first(a, start, "freeze1"), [[1, 59, 60, 3]])
        a[0, -1, 0] = np.nan
        with self.assertRaises(ValueError):
            tc.first(a, start, "freeze2")

    def test_three_hour_drop_touches_threshold(self) -> None:
        start = np.full((1, 4), 10 / 1.8)
        a = np.broadcast_to(start[:, None], (1, 60, 4)).copy()
        a[0, 2, 0] = 0
        a[0, 3, 1] = 0
        a[0, -1, 2] = 0
        a[0, 4, 3] = 0.001
        np.testing.assert_array_equal(tc.first(a, start, "drop"), [[3, 4, 60, 0]])

    def test_previous_day_only(self) -> None:
        a = np.arange(24).reshape(1, 24, 1)
        np.testing.assert_array_equal(tc.period(a).ravel(), np.arange(60) % 24)
        with self.assertRaises(ValueError):
            tc.period(a[:, :21])

    def test_timed_rate_includes_misses(self) -> None:
        t = np.array([[0, 4, 15, 37, 0, 30]])
        u = np.array([[1, 7, 11, 0, 0, 30]])
        x = tc.timed(t, u, np.array([[1, 1, 1, 1, 1, 0]], bool), verify.draws(1))
        self.assertEqual((x["false"], x["misses"], x["correct_none"]), (1, 1, 1))
        self.assertAlmostEqual(x["detection"]["value"], 2 / 3)
        self.assertAlmostEqual(x["timing"]["3"]["value"], 1 / 3)
        self.assertEqual(x["within_three"], 1)
        self.assertEqual(x["matched_signed_h"]["value"], -0.5)
        self.assertEqual(x["observed_first"]["37-60"]["events"], 1)
        self.assertEqual(x["per_thousand_clear"]["value"], 500)

    def test_all_models_use_same_obs_and_reject_ice_at_launch(self) -> None:
        a = np.full((1, 84, 5), 5.0)
        a[:, 23, 1] = 0
        a[:, 24:, 0:3] = 0
        a[:, 55, 2] = np.nan
        a[:, 0, 3] = np.nan
        out = tc.score(a, {"fart": np.zeros_like(a[:, 24:])})
        self.assertEqual((out["complete"], out["warm_start"]), (3, 2))
        self.assertEqual(out["freeze2"]["events"], 1)
        self.assertEqual(out["freeze2"]["models"]["fart"]["false"], 1)
        self.assertIsNone(out["drop"]["models"]["fart"]["matched_mae_h"]["value"])

    def test_matched_temperature_recount(self) -> None:
        obs = np.ones((60, 3))
        obs[0, 0] = np.nan
        x = np.full((3, 60, 3), 4)
        p = th.recount(obs, x)
        np.testing.assert_array_equal(p[0, 1], [2, 6, 6, 18, 2, 8])
        np.testing.assert_array_equal(p[1, 1], [3, 9, 9, 27, 3, 12])
