"""Clock and sample guards for dry-window decisions."""

import unittest
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from scripts.fart_windows import daytime as d


class DaytimeTests(unittest.TestCase):
    def test_crn_uses_local_standard_time(self) -> None:
        tz = d.clock_from_header("94077 20260101 0100 20251231 1800 2.6")
        self.assertEqual(tz.utcoffset(None), timedelta(hours=-7))
        with self.assertRaises(ValueError):
            d.clock_from_header("94077 20260101 0100 20260101 1800 2.6")

    def test_three_hour_options_and_dst(self) -> None:
        # Saturday 7 AM CST. Sunday after the clock change is one hour later.
        stamp = int(datetime(2026, 3, 7, 13, tzinfo=UTC).timestamp() / 3600)
        groups = d.days(stamp, ZoneInfo("America/Chicago"))
        self.assertEqual(groups, [[0, 1, 2, 3], [8, 9, 10], [16, 17, 18]])

    def test_exclude_entire_incomplete_day(self) -> None:
        y = np.zeros((1, 20, 2))
        y[0, 1, 0] = 1
        y[0, 1, 1] = np.nan
        y[0, 0, 1] = 1
        y[0, 2, :] = np.nan
        p = np.zeros_like(y)
        p[0, 0] = 0.2
        p[0, 1] = 0.1
        # Padding points to slot 2. It has missing data and the smallest probability.
        timetable = (
            np.array([0, 0]),
            np.array([0, 1]),
            np.array([2, 2]),
            np.array([[0, 1, 2, 2], [0, 1, 2, 2]]),
        )
        r = d.compare(y, {"display": p}, timetable, np.ones((4, 1)))
        self.assertEqual(r["possible"], 2)
        self.assertEqual(r["excluded"], 1)
        a = r["groups"]["all"]
        self.assertEqual(a["n"], 1)
        self.assertEqual(a["mean"]["display"]["value"], 1)
        self.assertEqual(a["mean"]["random"]["value"], 0.5)
        self.assertEqual(a["avoided"]["earliest"]["value"], -1)
        self.assertEqual(r["groups"]["spread20"]["n"], 0)

    def test_tied_starts(self) -> None:
        active = np.array([[True, True, True, False]])
        y = np.array([[1, 1, 0, 0]])
        p = np.array([[0.3, 0.1, 0.1, 0.0]])
        r = d.risks(y, {"display": p}, active)
        self.assertEqual(r["display"].item(), 0.5)
        self.assertEqual(r["first_tie"].item(), 1)
        self.assertTrue(r["spread20"].item())
        self.assertTrue(r["tie"].item())
        with self.assertRaises(ValueError):
            d.risks(y, {"display": p}, ~active)
