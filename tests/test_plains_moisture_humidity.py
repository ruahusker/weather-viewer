"""Additional time gates for a deployable humidity trial."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import numpy as np

from scripts.fart_moisture import humidity_dates as study
from scripts.fart_moisture.microwave_weather import issue_times
from scripts.fart_moisture.orbit_weather import schedule


class Timelines(unittest.TestCase):
    def test_new_issues_and_balloon_measurements(self) -> None:
        t, h = study.times()
        self.assertEqual(len(t), 46 * 24)
        self.assertEqual(len(np.unique(t)), len(t))
        self.assertEqual(set(h.ravel()), set(range(2, 14)))
        valid = t + h.ravel()
        np.testing.assert_array_equal(valid % 12, 0)
        existing, offset, _ = schedule(2026)
        pilot = issue_times(2026)
        self.assertFalse(np.isin(t, existing).any())
        self.assertFalse(np.isin(t, pilot).any())
        self.assertFalse(np.isin(valid, existing[:, None] + offset).any())
        self.assertFalse(np.isin(valid, pilot + 2).any())

    def test_assumed_delivery_after_both_instrument_files(self) -> None:
        d = study.dates()[0]
        meta = {
            "start": (d - 8 * study.HOUR).isoformat(),
            "end": (d + 23 * study.HOUR).isoformat(),
            "channels": study.BANDS,
            "satellite": "n21",
            "files": [],
        }
        p = np.zeros((4, 11), "f")
        for i, (hours, delay) in enumerate(
            [(-7, -6.0), (-1, -0.5), (-0.75, -0.25), (0.1, 0.4)]
        ):
            t = d + hours * study.HOUR
            meta["files"].append(
                {
                    "begin": t.isoformat(),
                    "end": (t + timedelta(seconds=30)).isoformat(),
                    "received": (d + delay * study.HOUR).isoformat(),
                    "points": 1,
                }
            )
            p[i, 0] = i
        with tempfile.TemporaryDirectory() as tmp:
            path = study.archive(Path(tmp), "n21", d)
            np.savez(path, points=p, meta=json.dumps(meta))
            normal = study.read(path, "n21", d)
            eligible, age = normal.at(d)
            np.testing.assert_array_equal(eligible[:, 0], [0, 1])
            np.testing.assert_array_equal(age, [7, 1])
            long = study.read(path, "n21", d, 60)
            np.testing.assert_array_equal(long.at(d)[0][:, 0], [0])
            np.testing.assert_array_equal(
                long.at(d + 2 * study.HOUR)[0][:, 0], [1, 2, 3]
            )
            with self.assertRaises(ValueError):
                study.read(path, "n20", d)
            with self.assertRaises(ValueError):
                study.read(path, "n21", d, -1)
            meta["files"][2]["received"] = meta["files"][2]["begin"]
            np.savez(path, points=p, meta=json.dumps(meta))
            with self.assertRaises(ValueError):
                study.read(path, "n21", d)


if __name__ == "__main__":
    unittest.main()
