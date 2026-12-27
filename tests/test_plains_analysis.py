"""Causality, availability and identity of the wind and moisture trial."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_analysis import calendar as cal
from scripts.fart_analysis import drivers, satellite, winds
from scripts.fart_moisture import humidity_dates, microwave, orbits

PLAN = Path(__file__).resolve().parents[1] / "docs/fart-analysis-inputs-20261227.json"


class Calendar(unittest.TestCase):
    def test_frozen(self) -> None:
        self.assertEqual(
            cal.digest(PLAN),
            "4336cd5bf8ec914774945c91cbeae69f0096c456448d7d86b1ab02dd1088da1a",
        )
        self.assertEqual(cal.record(), json.loads(PLAN.read_text()))
        self.assertEqual([len(cal.issues(q)) for q in cal.YEARS], [96, 144, 144, 288])
        self.assertEqual(sum(map(len, cal.record()["sites"].values())), 4480)
        for y in cal.YEARS:
            for day in cal.days(y):
                sites = [
                    s for h in cal.OFFSETS for s in cal.wind_sites(y)[cal.hour(day) + h]
                ]
                self.assertEqual(len(set(sites)), 40)
        prior = (
            set(orbits.days(2026))
            | set(humidity_dates.dates())
            | {t.replace(hour=0) for t in microwave.dates(2026)}
        )
        self.assertFalse(prior.intersection(cal.days(2026)))

    def test_valid_clock(self) -> None:
        for y in cal.YEARS:
            t = cal.issues(y)
            surface, air, previous = drivers.clocks(t)
            np.testing.assert_array_equal(previous, air + 2)
            np.testing.assert_array_equal(surface + 3, t)
            self.assertTrue((previous + 2 <= t).all())
            self.assertTrue((previous + 14 > t).all())
            q = cal.flights(t)
            self.assertTrue((q > 0).all() and (q[:, 1:] >= 13).all())
            self.assertEqual(set(np.unique(q)), set(range(2, 60, 4)))
            self.assertTrue(((q + t[:, None]) % 12 == 0).all())
        with self.assertRaises(ValueError):
            cal.flights(np.array([0]))


class Timing(unittest.TestCase):
    def test_radar_delivery(self) -> None:
        now = datetime(2026, 1, 1, 2, tzinfo=UTC)

        def row(mmss: str, received: str) -> str:
            return (
                f"<Contents><Key>2026/01/01/KOAX/KOAX20260101_01{mmss}_V06</Key>"
                f"<LastModified>2026-01-01T{received}Z</LastModified><Size>45678</Size></Contents>"
            )

        raw = (
            "<ListBucketResult>"
            + row("4900", "02:00:01")
            + row("4800", "01:57:00")
            + row("3800", "01:46:00")
            + row("5500", "01:59:00")
            + "</ListBucketResult>"
        ).encode()
        available = winds.options(raw, "KOAX", now)
        self.assertEqual(len(available), 1)
        self.assertTrue(available[0]["key"].endswith("014800_V06"))
        info = {
            **available[0],
            "site": "KOAX",
            "lat": 41.2,
            "lon": -96.3,
            "z": 351,
            "issue": now.isoformat(),
            "start": "2026-01-01T01:48:00+00:00",
            "end": "2026-01-01T01:54:00+00:00",
            "sha256": "0" * 64,
        }
        winds.check(info, "KOAX", now)
        for change in (
            {"end": "2026-01-01T01:59:05+00:00"},
            {"modified": "2026-01-01T02:00:01+00:00"},
            {"site": "KICT"},
        ):
            with self.assertRaises(ValueError):
                winds.check({**info, **change}, "KOAX", now)

    def test_no_late_microwave_footprints(self) -> None:
        day = cal.days(2026)[0]
        meta = {
            "satellite": "n21",
            "channels": [18, 19, 20, 21, 22],
            "start": (day - 8 * cal.H).isoformat(),
            "end": (day + 23 * cal.H).isoformat(),
            "files": [],
        }
        for i in [-7, 0, 1]:
            start = day + i * cal.H
            meta["files"].append(
                {
                    "begin": start.isoformat(),
                    "end": (start + cal.H / 100).isoformat(),
                    "received": (start + cal.H * 0.75).isoformat(),
                    "points": 1,
                }
            )
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / satellite.filename("n21", day)
            np.savez(
                file,
                points=np.array(
                    [[i, 0, 1, 42, -99, 30, *[254] * 5] for i in range(3)], "f"
                ),
                meta=json.dumps(meta),
            )
            file.with_suffix(".sha256").write_text(cal.digest(file))
            obs = satellite.read(file, "n21", day)
            values, age = obs.at(day + 2 * cal.H)
            np.testing.assert_array_equal(age, [2])
            np.testing.assert_array_equal(values[:, 0], [1])
            with self.assertRaises(ValueError):
                satellite.read(file, "n21", day, 1)
            file.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                satellite.read(file, "n21", day)
