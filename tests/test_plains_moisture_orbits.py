"""Numerical, independence and terrain contracts for the hourly ATMS replay."""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.plains.products import rh
from scripts.fart_moisture.handover import change, summary
from scripts.fart_moisture.orbit_fit import Spec, aggregate, candidate
from scripts.fart_moisture.orbit_pairs import limited_dewpoint, measured
from scripts.fart_moisture.orbit_projection import above
from scripts.fart_moisture.orbit_weather import RecordPressure, schedule


class ForecastOrbits(unittest.TestCase):
    def test_leads_and_available_flights(self) -> None:
        for y in range(2023, 2027):
            t, h, j = schedule(y)
            self.assertEqual(len(t), 384 if y == 2023 else 576)
            self.assertEqual(len(set(t % 24)), 24)
            self.assertEqual(set(h[:, 0]), set(range(2, 14)))
            np.testing.assert_array_equal(np.diff(h, axis=1), 12)
            np.testing.assert_array_equal((t[:, None] + h) % 12, 0)
            np.testing.assert_array_equal(np.diff(j, axis=1), 1)
            self.assertTrue((j >= 0).all())

    def test_preserves_prior_near_terrain(self) -> None:
        class Shift:
            def reconcile(self, ground: np.ndarray, *args: object) -> None:
                ground[:, 0] = 925

        model = RecordPressure(Shift())
        ground = np.array([[928, 2, -4, 10, -2, 739]], "f")
        model.reconcile(ground, np.zeros((1, 8, 5)), np.zeros(1), np.ones(1))
        self.assertEqual(ground[0, 0], 925)
        np.testing.assert_array_equal(model.pressure, [928])
        air = np.zeros((2, 8, 5), "f")
        air[:, :, 4] = [744, 1330, 3010, 5700, 7490, 9100, 10000, 11800]
        height = np.array([739.0, 820.0])
        self.assertTrue(above(air, height)[0, 0])
        self.assertFalse(above(air, height, np.array([925, 919]))[:, 0].any())
        air[:, :, 2:4] = np.nan
        self.assertTrue(measured(air, height, 3).all())
        air[0, 3, 1] = np.nan
        self.assertFalse(measured(air, height, 3)[0])

    def test_inversion_support_and_change_cap(self) -> None:
        temp = np.array([-20.0, -12.0, -7.0, 1.0, 17.0])
        dew = temp - 6.0
        ok = np.array([True, True, False, True, True])
        support = np.array([True, True, True, False, True])
        desired = rh(temp, dew + 3) / 100.0
        desired[-1] = 0.0
        out = limited_dewpoint(temp, dew, desired, ok & support)
        np.testing.assert_allclose(out, dew + [3.0, 3.0, 0.0, 0.0, -6.0])
        air = np.zeros((5, 8, 5))
        air[:, 3, 0], air[:, 3, 1] = temp, dew
        candidate_air = candidate(air, ok, 3, desired, support, 6.0)
        np.testing.assert_array_equal(candidate_air[:, 3, 1], out)
        candidate_air[:, 3, 1] = dew
        np.testing.assert_array_equal(candidate_air, air)
        with self.assertRaises(ValueError):
            limited_dewpoint(temp, dew, desired + 4, ok)
        with self.assertRaises(ValueError):
            Spec(500, 0, "local", "p500", 0.04)

    def test_intervals_preserve_date_clusters_and_missing(self) -> None:
        delta = np.ones((48, 10, 3)) * [3.0, 2.75, 2.0]
        delta[12, 4:] = np.nan
        ok = np.isfinite(delta[..., 0])
        stat = aggregate(delta, ok, np.arange(48) // 24, True)
        self.assertEqual(stat["n"], 474)
        self.assertEqual(stat["days"], 2)
        np.testing.assert_allclose(stat["interval95"], [[1.0, 1.0], [0.75, 0.75]])
        self.assertEqual(stat["better_days"], [2, 2])


class Handover(unittest.TestCase):
    def test_crossing_count_does_not_mistake_growth_for_skill(self) -> None:
        before = np.zeros((85, 85), "f")
        before[32:44, 32:44] = 22
        after = before.copy()
        after[32:44, 44:56] = 22
        x = change(before, after)
        self.assertEqual((x["born"], x["gone"], x["retained"]), (144, 0, 144))
        score = summary([{"lead": 13, "method": "candidate", "change": x}])[
            "F13-candidate"
        ]
        self.assertEqual(score["growth"], 2.0)
        self.assertEqual(score["overlap"], 0.5)
        self.assertEqual(score["verified"], 0)
        same = change(before, before)
        self.assertEqual(same["cross33"], same["scale33"])
        before[0] = np.nan
        with self.assertRaises(ValueError):
            change(before, after)


class RecentScores(unittest.TestCase):
    def test_time_gate_and_missing_observations(self) -> None:
        from scripts.fart_moisture.feedback_audit import assess, exposure

        now = 500000
        history = exposure(np.arange(now - 75, now), now)
        self.assertTrue(all(not r["enough_time"] for r in history))
        self.assertTrue(
            all(r["enough_time"] for r in exposure(np.arange(now - 250, now), now))
        )
        x = np.array([0.0, 1.0, np.nan, 0.0])
        forecast = np.array([0.1, 0.9, 0.5, 0.2])
        result = assess(x, forecast, forecast, None, True)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["events"], 1)
        self.assertAlmostEqual(result["score"], 0.02)
        self.assertEqual(result["pairs_changed_by_rolling"], 0)
        z = assess(x, forecast, forecast, np.array([np.nan, 1.0, 1.0, 0.1]))
        self.assertEqual(z["core_pairs"], 2)
        self.assertAlmostEqual(z["issued_matched"], 0.15)
