"""Regressions for scoring early forecast hours on rotating public issues."""

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from scripts.fart_moisture import restore_scans, short_archive, short_leads


class ShortForecast(unittest.TestCase):
    def test_early_loss_and_stale_use_only_matched_hits(self) -> None:
        clear = -32
        y0 = np.array([20, 25, 33, clear, clear, 25, 31, np.nan, 25.0])
        y1 = np.array([20, clear, 29, clear, 22, clear, 30.0, 25, np.nan])
        p0 = np.array([21, 31, 20, clear, clear, clear, np.nan, 29.0, 31.0])
        p1 = np.array([clear, 28, 22, clear, 28, 28.0, 30.0, 20.0, 21.0])
        zone = np.ones_like(y0, dtype=bool)
        a = short_leads.movement(
            y0, y1, p0, p1, [zone, zone & (np.arange(len(zone)) > 1)]
        )
        d = dict(zip(short_leads.EVENTS, a[0], strict=True))
        self.assertEqual(d["both"], 6)
        self.assertEqual(d["previous_hits_that_ended"], 1)
        self.assertEqual(d["stale"], 1)
        self.assertEqual(d["lost"], 1)
        self.assertEqual(d["previous_hits_that_remained"], 2)
        self.assertEqual(d["onset_hits"], 1)
        self.assertEqual(a[1, short_leads.EVENTS.index("stale")], 0)
        with self.assertRaises(ValueError):
            short_leads.movement(y0 * float("nan"), y1, p0, p1, [zone])

    def test_scores_match_to_origin_only_for_persistence(self) -> None:
        y = np.zeros((64, 60), "f")
        y[:10] = 25
        p = y.copy()
        prior = np.zeros_like(y)
        prior[:5] = np.nan
        actual, pair = short_leads.score(y, p, prior)
        self.assertEqual(actual[1, 3], 600)
        self.assertEqual(pair[0, 1, 3], 300)
        np.testing.assert_array_equal(pair[0, :, :2], pair[1, :, :2])
        self.assertEqual(pair[1, 1, 3], 0)

    def test_archive_clock_at_midnight_and_path(self) -> None:
        key = "2026/12/26/KLNX/KLNX20261226_235400_V06"
        t = datetime(2026, 12, 27, tzinfo=UTC)
        self.assertEqual(
            restore_scans.archive_start(key, "KLNX", t), t - timedelta(minutes=6)
        )
        for broken in [
            key + ".gz",
            key.replace("/26/", "/27/"),
            key.replace("2354", "2340"),
        ]:
            self.assertIsNone(restore_scans.archive_start(broken, "KLNX", t))

    def test_partial_issue_is_never_pinned(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            stamp = "2026122701"
            folder = base / "rendered" / "plains" / stamp
            folder.mkdir(parents=True)
            (folder / "run_meta.json").write_text(
                json.dumps({"run_id": stamp, "is_complete": False})
            )
            with self.assertRaises(ValueError):
                short_archive.retain(base / "trial", stamp, base)
            self.assertFalse(
                (base / "trial" / "short" / stamp / "receipt.json").exists()
            )


if __name__ == "__main__":
    unittest.main()
