"""Test forecast horizons, cloud motion accounting and blind national samples."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime

import numpy as np

from scripts.fart_moisture import episode_weather as ep
from scripts.fart_moisture import tracked_actual as actual
from scripts.fart_moisture import tracked_issue as trial
from scripts.fart_moisture import tracked_verify as evidence


class Episodes(unittest.TestCase):
    def test_reserved_times(self) -> None:
        for h in (7, 11, 19):
            self.assertEqual(
                trial.issue(f"20261227{h:02d}"), datetime(2026, 12, 27, h, tzinfo=UTC)
            )
        for key in ("2026122706", "2026122720", "202612277", "2026122800"):
            with self.assertRaises(ValueError):
                trial.issue(key)
        found = trial.lock.check(evidence.DECISION, evidence.PIN)
        self.assertEqual(1979, sum(v["count"] for v in found.values()))
        with self.assertRaises(ValueError):
            trial.lock.check(evidence.DECISION, "0" * 64)

    def test_pressure_times_share_one_issue(self) -> None:
        for h in (15, 24, 36, 48, 60):
            times = np.r_[0, np.arange(h - 11, h + 1)]
            self.assertEqual(ep.check_times(times, h, 3), [-3, -2, -1])
            for i in ep.check_times(times, h, 2):
                np.testing.assert_array_equal(
                    times[ep.OFFSETS + i], times[i] + ep.OFFSETS
                )
            with self.assertRaises(ValueError):
                ep.check_times(times + 1, h, 3)
            with self.assertRaises(ValueError):
                ep.check_times(times, h, 4)
        with self.assertRaises(ValueError):
            ep.check_times(np.r_[0, 2:14], 13, 2)

    def test_km_is_always_limited_by_composite(self) -> None:
        x = np.array([5, 19, 42, 37, -32, 28, 29], "f")
        y = np.array([5, 12, 33, -32, 17, 3, 37], "f")
        np.testing.assert_array_equal(trial.cap(x, y), [5, 12, 33, -32, -32, -32, 29])
        with self.assertRaises(ValueError):
            trial.cap(x, y[:3])
        self.assertNotEqual(trial.fingerprint(x), trial.fingerprint(y))

    def test_same_hits_for_changes(self) -> None:
        y0 = np.array([[28, 26, 0, 0, 25, 26, 26, np.nan]], "f")
        y1 = np.array([[21, 0, 26, 0, 0, np.nan, 24, 22]], "f")
        before = np.stack((y0, y0))
        before[1, 0, 4] = before[1, 0, 6] = 0
        after = np.array(
            [[[0, 23, 0, 22, 23, 0, 24, 0]], [[24, 0, 26, 0, 0, 0, 0, 0]]], "f"
        )
        zone = np.ones_like(y0, dtype=bool)
        evidence = actual.movement(y0, y1, before, after, [zone, ~zone])
        self.assertEqual(evidence.shape, (3, 2, len(actual.STEPS)))
        self.assertEqual(int(evidence[:, 1].sum()), 0)
        self.assertEqual(int(evidence[2, 0, actual.STEPS.index("dry")]), 6)
        self.assertEqual(int(evidence[2, 0].sum()), 6)
        np.testing.assert_array_equal(
            evidence[1, 0, :12], [1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0]
        )
        with self.assertRaises(ValueError):
            actual.movement(y0, y1, before, after[:1], [zone])
        after[1, 0, 3] = np.nan
        with self.assertRaises(ValueError):
            actual.movement(y0, y1, before, after, [zone])

    def test_case_member_guard(self) -> None:
        times = np.r_[0, 49:61]
        self.assertEqual(ep.check_times(times, 60, 3), [-3, -2, -1])
        times[5] = times[6]
        with self.assertRaises(ValueError):
            ep.check_times(times, 60, 2)
