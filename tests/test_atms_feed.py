"""Offline contracts for an ATMS swath on the viewer and the research archive."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np

from pipeline import atms
from pipeline import atms_feed as feed
from scripts.fart_moisture.orbits import Daily, days

HOUR = timedelta(hours=1)
T = datetime(2026, 8, 3, 20, tzinfo=UTC)


def entry(second: float, i: int) -> dict:
    start = T + timedelta(seconds=second)
    return {
        "sdr": f"{i}.h5",
        "geo": f"g-{i}.h5",
        "sha256": [str(i), "geo"],
        "begin": start.isoformat(),
        "end": (start + timedelta(seconds=31.9)).isoformat(),
        "received": (start + timedelta(minutes=12)).isoformat(),
        "points": 1,
    }


def samples(n: int) -> np.ndarray:
    return np.array(
        [
            [i, 0, 1, 45.234, -136.751, 36.5, 280.12, 273.5, 252, 238.11, 225.9]
            for i in range(n)
        ],
        dtype="f",
    ).reshape(-1, 11)


class FeedTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.raw, self.web = [
            Path(tmp.name) / k for k in ("compact", "raw", "web")
        ]
        for folder in (self.root, self.raw, self.web):
            folder.mkdir()
        self.dest = self.root / feed.filename("n20", T)
        self.tmp = self.raw / self.dest.name
        self.first = entry(0.7, 0)
        self.second = entry(3599.8, 1)

    def stage(self, *rows: dict) -> None:
        meta = {
            "start": T.isoformat(),
            "end": (T + HOUR).isoformat(),
            "satellite": "n20",
            "files": rows,
            "channels": atms.BANDS,
        }
        np.savez(self.tmp, meta=json.dumps(meta), points=samples(len(rows)))

    def test_receipt_preserved_and_partial_update_ignored(self) -> None:
        self.stage(self.first)
        self.assertRaises(ValueError, feed.retain, self.tmp, self.dest, T, "a")
        self.assertTrue(feed.retain(self.tmp, self.dest, T + HOUR, "b"))
        self.stage(self.first, self.second)
        self.assertTrue(feed.retain(self.tmp, self.dest, T + 2 * HOUR, "c"))
        meta, _ = feed.restore(self.dest)
        self.assertEqual(
            [v["local_receipt"] for v in meta["files"]],
            [(T + i * HOUR).isoformat() for i in (1, 2)],
        )
        self.stage(self.second)
        with self.assertLogs(feed.LOG, level="WARNING"):
            self.assertFalse(feed.retain(self.tmp, self.dest, T + 3 * HOUR, "d"))
        self.stage({**self.first, "sha256": ["different", "geo"]}, self.second)
        with self.assertRaises(ValueError):
            feed.retain(self.tmp, self.dest, T + 3 * HOUR, "e")
        self.assertEqual(feed.restore(self.dest)[0], meta)

    def test_wire_schema_and_immutable_copies(self) -> None:
        self.stage(self.first, self.second)
        feed.retain(self.tmp, self.dest, T + 2 * HOUR, "f")
        index = feed.publish(self.root, self.web, T + 2 * HOUR)
        self.assertEqual(index["version"], 1)
        obs = index["observations"][0]
        self.assertEqual(obs["epoch"], int(T.timestamp()))
        dest = self.web / obs["file"]
        blob = dest.read_bytes()
        self.assertIn(hashlib.sha256(blob).hexdigest()[:16], dest.name)
        self.assertEqual(len(blob), 20 * obs["count"])
        v = np.frombuffer(blob, dtype="<u2").reshape(-1, 10)
        np.testing.assert_array_equal(v[:, 0].view("<i2"), [-13675, -13675])
        np.testing.assert_array_equal(
            v[0, 1:8], [4523, 3650, 28012, 27350, 25200, 23811, 22590]
        )
        np.testing.assert_array_equal(v[:, 8:], [[0, 33], [3599, 3632]])
        dest.write_bytes(bytes(len(blob)))
        feed.publish(self.root, self.web, T + 3 * HOUR)
        self.assertEqual(dest.read_bytes(), blob)
        self.assertEqual(
            feed.publish(self.root, self.web, T + 32 * HOUR)["observations"], []
        )
        self.assertFalse(
            json.loads((self.web / "passes.json").read_bytes())["observations"]
        )

    def test_no_spurious_future_coverage_or_bad_values(self) -> None:
        self.stage(self.first)
        feed.retain(self.tmp, self.dest, T + HOUR, "g")
        with self.assertLogs(feed.LOG, level="ERROR"):
            self.assertFalse(feed.publish(self.root, self.web, T)["observations"])
        meta, p = feed.restore(self.dest)
        for ix, val in ((4, 90), (5, 60), (7, 999)):
            q = p.copy()
            q[:, ix] = val
            with self.assertRaises(ValueError):
                feed.encode(meta, q)
        self.tmp.write_bytes(b"incomplete")
        with self.assertRaises(ValueError):
            feed.retain(self.tmp, self.dest, T + 2 * HOUR, "bad")
        self.assertEqual(feed.restore(self.dest)[0], meta)

    def test_freezes_immutable_s3_source_and_handles_hdf_user_block(self) -> None:
        src = atms.Source("n20", "ATMS-SDR/a.h5", 1, "a", T, T, T, T)
        with h5py.File(self.raw / "fixture.h5", "w", userblock_size=1024) as h:
            h["v"] = np.arange(4)
        blob = (self.raw / "fixture.h5").read_bytes()
        from dataclasses import replace

        src = replace(src, size=len(blob))
        bad = self.raw / "a.h5"
        bad.write_bytes(bytes(len(blob)))
        with patch.object(atms, "download", return_value=blob) as get:
            self.assertEqual(atms.fetch(self.raw, src).read_bytes(), blob)
            self.assertEqual(atms.fetch(self.raw, src).read_bytes(), blob)
            get.assert_called_once()
        bad.write_bytes(b"x")
        with patch.object(atms, "download", return_value=bytes(len(blob))):
            self.assertRaises(ValueError, atms.fetch, self.raw, src)
        self.assertFalse(bad.exists())

    def test_incremental_receipt_and_deleted_or_truncated_cache(self) -> None:
        srcs = [
            atms.Source("n20", k + "/abcdefsame.h5", 1, "a", T, T, T, T)
            for k in ("ATMS-SDR", "ATMS-SDR-GEO")
        ]
        with (
            patch.object(feed, "inventory", return_value=srcs),
            patch.object(
                atms, "observe", side_effect=lambda *a, **k: self.stage(self.first)
            ) as read,
        ):

            def update() -> int:
                return feed.refresh(self.root, self.raw, "n20", T, T + 2 * HOUR)

            self.assertEqual(update(), 1)
            self.assertEqual(update(), 0)
            self.dest.unlink()
            self.assertEqual(update(), 1)
            self.dest.write_bytes(b"truncated")
            with self.assertLogs(feed.LOG, level="WARNING"):
                self.assertEqual(update(), 1)
            self.assertEqual(read.call_count, 3)
            self.assertEqual(update(), 0)

    def test_retention_is_scoped_and_preserves_recent_open_tabs(self) -> None:
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        self.stage(self.first)
        feed.retain(self.tmp, self.dest, T + HOUR, "h")
        ancient = self.root / feed.filename("n20", now - 350 * HOUR)
        ancient.write_bytes(b"archive")
        old = self.web / "n20-2001010100-0123456789abcdef.bin"
        old.write_bytes(b"old")
        seen = self.raw / (self.dest.name + ".seen")
        seen.write_bytes(b"digest")
        unrelated = self.raw / "unrelated.bin"
        unrelated.touch()
        feed.prune(self.root, self.raw, self.web, now)
        self.assertFalse(ancient.exists())
        self.assertTrue(old.exists())
        for file in (seen, unrelated, old):
            os.utime(file, (now.timestamp() - 86400,) * 2)
        feed.prune(self.root, self.raw, self.web, now)
        self.assertFalse(old.exists())
        self.assertFalse(seen.exists())
        self.assertTrue(unrelated.exists())

    def test_day_lookup_requires_actual_public_availability(self) -> None:
        self.assertEqual(
            [len(days(i)) for i in (2023, 2024, 2025, 2026)], [16, 24, 24, 24]
        )
        day = T.replace(hour=0)
        q = Daily(
            day,
            samples(4),
            np.array([-8.0, -6.0, -4.0, -1.0]),
            np.array([-7.5, 0.0, 0.00001, 0.0]),
        )
        p, age = q.at(day)
        np.testing.assert_array_equal(age, [8, 6, 1])
        np.testing.assert_array_equal(p[:, 0], [0, 1, 3])
        np.testing.assert_array_equal(q.at(day + HOUR)[1], [7, 5, 2])
        with self.assertRaises(ValueError):
            q.at(day + 24 * HOUR)
