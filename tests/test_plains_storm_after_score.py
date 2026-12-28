"""Do not open the independent radar sensitivity before the official score."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import blind_quality as q


class AfterScoreTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.radar = np.zeros((128, 128), "f")
        self.radar[:15] = np.nan
        self.radar[64, 11:14] = 20
        self.radar[65, 11:14] = 37

    def test_fail_before_inventory(self) -> None:
        parent = q.blind_run.folder(self.root)
        parent.mkdir(parents=True)
        with patch.object(q.blind_score, "locked") as check:
            with self.assertRaises(FileNotFoundError):
                q.check(self.root, "c" * 64)
            pin = q.freeze(parent / "report.json", {"independent": True, "files": {}})
            with self.assertRaises(ValueError):
                q.check(self.root, pin)
            check.assert_not_called()

    def test_paired_gain_is_an_extra_independent_gate(self) -> None:
        checks = dict.fromkeys(q.INDEPENDENT_CHECKS, True)
        summary = {"checks": checks, "failed": [], "false_allowance_per_1000": 3}
        card = {"summary": summary}
        self.assertEqual(len(checks), 17)
        self.assertTrue(q.complete(card))
        del checks["paired_gain"]
        self.assertFalse(q.complete(card))
        checks["paired_gain"] = False
        self.assertFalse(q.complete(card))
        summary["failed"] = ["paired_gain"]
        self.assertTrue(q.complete(card))
        checks["unexpected"] = checks.pop("paired_gain")
        summary["failed"] = ["unexpected"]
        self.assertFalse(q.complete(card))

    def test_completed_failure_requires_exact_reproduction_before_reading(self) -> None:
        parent = q.blind_run.folder(self.root)
        work = parent / "verification"
        work.mkdir(parents=True)
        method = q.freeze(
            work / "method.json",
            {
                "reader": q.digest(Path(q.blind_score.__file__)),
                "forecast": "a",
                "fields": "b",
            },
        )
        checks = dict.fromkeys(q.INDEPENDENT_CHECKS, True)
        checks["primary"] = False
        report = {
            "summary": {
                "checks": checks,
                "failed": ["primary"],
                "false_allowance_per_1000": 3.0,
            }
        }
        pairs = {str(i): "test" for i in range(30)}
        pin = q.freeze(
            parent / "report.json",
            {
                "independent": True,
                "files": pairs,
                "signature": method,
                "main": report,
                "sensitivity": report,
            },
        )
        with (
            patch.object(
                q.blind_score, "locked", return_value=({}, {"files": pairs}, {})
            ),
            patch.object(q.blind_score, "outcome", return_value={}),
            patch.object(q.verification, "join", return_value={}),
            patch.object(q.blind_run, "selected", return_value=[]),
            patch.object(
                q.blind_score, "compare_all", return_value={"main": {"changed": True}}
            ) as repeat,
            self.assertRaisesRegex(ValueError, "not reproduced"),
        ):
            q.check(self.root, pin)
        repeat.assert_called_once()

    def test_different_day_or_station_cannot_change_source(self) -> None:
        with patch.object(q.winds, "SESSION") as mock:
            for key in (
                "2025/01/03/KAPX/KAPX20250103_080012_V06",
                "other",
                "2025/01/04/KDVN/KDVN20250104_050015_V06",
            ):
                with self.assertRaises(ValueError):
                    q.native("APX", 482240, key, "a" * 64, (0, 0), self.radar)
            mock.get.assert_not_called()

    def test_same_measured_coverage(self) -> None:
        kept = self.radar >= 35
        result = q.labels(self.radar, kept)
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(self.radar))
        np.testing.assert_array_equal(result >= 20, kept)
        for loc in ((1, 1), (50, 50)):
            altered = kept.copy()
            altered[loc] = True
            with self.assertRaises(ValueError):
                q.labels(self.radar, altered)

    def test_resume_with_same_scan_only(self) -> None:
        # A temporary synthetic observation, no data archive and no network.
        stamp = 498931
        folder = self.root / "synthetic"
        raw = q.storm_holdout.target(folder, "APX", stamp)
        raw.parent.mkdir(parents=True)
        metadata = {
            "valid": stamp,
            "site": "APX",
            "outcome": {"sha256": "a" * 64, "key": "synthetic"},
        }
        np.savez(raw, meta=json.dumps(metadata))
        result = self.radar >= 35
        inputs = folder, self.root, "m", "APX", stamp, (0, 0), self.radar
        with (
            patch.object(q, "native", return_value=result) as get,
            patch.object(q.shutil, "disk_usage") as usage,
        ):
            usage.return_value.free = 50 * 2**30
            key, pin, first = q.measure(inputs)
            self.assertEqual(q.measure(inputs)[:2], (key, pin))
            np.testing.assert_array_equal(first, result)
            metadata["outcome"]["sha256"] = "b" * 64
            np.savez(raw, meta=json.dumps(metadata))
            with self.assertRaises(ValueError):
                q.measure(inputs)
            get.assert_called_once()
