"""A late polar satellite granule cannot enter an earlier forecast."""

from __future__ import annotations

import json
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.fart_moisture import humidity_live as live


class Delivery(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.at = datetime(2026, 12, 27, 7, tzinfo=UTC)

    def samples(
        self, t: datetime, appearance: list, cloud: bool = True, sat: str = "n20"
    ) -> Path:
        when = t.replace(minute=0, second=0, microsecond=0)
        records = []
        points = []
        for j, time in enumerate(appearance):
            start = t + timedelta(seconds=35 * j)
            records.append(
                {
                    "begin": start.isoformat(),
                    "end": (start + timedelta(seconds=30)).isoformat(),
                    "received": (start + timedelta(minutes=2)).isoformat(),
                    "local_receipt": time.isoformat(),
                    "points": 4,
                    "tag": j,
                }
            )
            for k in range(4):
                points.append(
                    [j, k, 1, 34 + 0.01 * k, -89, 31, 231, 237, 239, 245, 248]
                )
        meta = {
            "channels": list(range(18, 23)),
            "satellite": sat,
            "start": when.isoformat(),
            "end": (when + live.HOUR).isoformat(),
            "files": records,
        }
        if cloud:
            meta["updated"] = max(appearance).isoformat()
        path = self.root / live.feed.filename(sat, when)
        np.savez(path, meta=json.dumps(meta), points=np.asarray(points, "f"))
        return path

    def test_screen_individual_sdr_times(self) -> None:
        self.samples(
            self.at - live.HOUR,
            [self.at - timedelta(minutes=4), self.at, self.at + timedelta(minutes=1)],
        )
        self.samples(self.at - 9 * live.HOUR, [self.at - live.HOUR])
        self.samples(self.at - 4 * live.HOUR, [self.at - live.HOUR], False)
        self.samples(self.at, [self.at + live.HOUR])
        parts, receipt = live.available(self.root, self.at)
        self.assertEqual(len(parts), 1)
        self.assertEqual(len(parts[0].ages), 8)
        self.assertTrue(np.all(parts[0].ages > 0))
        self.assertTrue(np.all(parts[0].ages <= 1))
        self.assertEqual([g["tag"] for gs in receipt.values() for g in gs], [0, 1])

    def test_no_pass_and_clock(self) -> None:
        self.assertEqual(live.available(self.root, self.at), ([], {}))
        self.samples(self.at - live.HOUR, [self.at + timedelta(seconds=1)])
        self.assertEqual(live.available(self.root, self.at), ([], {}))
        for bad in (self.at.replace(tzinfo=None), self.at.replace(second=1)):
            with self.assertRaises(ValueError):
                live.available(self.root, bad)
        np.testing.assert_array_equal(live.TAPER[1:13], np.ones(12))
        self.assertTrue((live.TAPER > 0).all())

    def test_inconsistent_clocks(self) -> None:
        self.samples(self.at - live.HOUR, [self.at - 2 * live.HOUR])
        with self.assertRaises(ValueError):
            live.available(self.root, self.at)
