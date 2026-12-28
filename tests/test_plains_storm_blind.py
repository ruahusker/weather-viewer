"""Separation, integrity and development-only checks for the paired radar experiment."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import blind_inputs as inputs
from scripts.fart_unified import blind_run as issue
from scripts.fart_unified import blind_score as score


class BlindTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_exact_time_inventory(self) -> None:
        launches = {10: ["ABR", "DIX"]}
        scans = {"10": {"abi": "on", "radar": {"ABR": "a", "DIX": ""}}}
        coverage = {"plan": inputs.PLAN, "attempts": 2, "missing": [[10, "DIX"]]}
        inputs.validate(launches, scans, coverage)
        for other in (
            dict(coverage, missing=[]),
            dict(coverage, attempts=1),
            dict(coverage, plan="other"),
        ):
            with self.assertRaises(ValueError):
                inputs.validate(launches, scans, other)
        with self.assertRaises(ValueError):
            inputs.validate(launches, {"11": scans["10"]}, coverage)
        scans["10"]["abi"] = ""
        with self.assertRaises(ValueError):
            inputs.validate(launches, scans, coverage)
        scans["10"]["abi"] = "on"
        scans["10"]["radar"]["ABR"] = ""
        with self.assertRaises(ValueError):
            inputs.validate(launches, scans, coverage)

    def test_fixed_independent_calendar(self) -> None:
        sites = [f"{i:03d}" for i in range(16)]
        rows = [
            {"issue": 490000 + i * 173, "lead": 13 + j * 6, "sites": sites}
            for i in range(30)
            for j in range(7)
        ]
        data = {"group": "reserve", "cases": rows, "frames": 10080}
        self.assertEqual(len(inputs.schedule(data)), 30)
        for altered in (
            dict(data, group="fit"),
            dict(data, frames=10079),
            dict(data, cases=rows[1:]),
        ):
            with self.assertRaises(ValueError):
                inputs.schedule(altered)
        for r in rows[:7]:
            r["issue"] += 2
        with self.assertRaises(ValueError):
            inputs.schedule(data)

    def test_no_truth_with_uncommitted_issuance(self) -> None:
        marker = score.reserve(self.root) / "truth"
        with patch.object(score.radar, "gather", side_effect=AssertionError):
            with self.assertRaises(FileNotFoundError):
                score.gather(self.root, "x" * 64, 1)
            self.assertFalse(marker.exists())
        with (
            patch.object(score.radar, "labels", side_effect=AssertionError),
            self.assertRaises(FileNotFoundError),
        ):
            score.labels(self.root, "x" * 64)

    def test_no_issuance_or_relocking_after_open(self) -> None:
        for name in ("truth", "labels", "locked"):
            marker = score.reserve(self.root) / name
            marker.mkdir(exist_ok=True, parents=True)
            with self.assertRaises(ValueError):
                issue.register(self.root, "x" * 64)
            with self.assertRaises(ValueError):
                issue.issue(self.root, "x" * 64)
            with self.assertRaises(ValueError):
                score.precommit(self.root, "x", "x", "x")
            if name == "labels":
                with self.assertRaises(ValueError):
                    score.lock(self.root, "x", "x")
            marker.rmdir()

    def test_exclusive_stage(self) -> None:
        with (
            issue.exclusive(self.root),
            self.assertRaises(BlockingIOError),
            issue.exclusive(self.root),
        ):
            self.fail("Acquired another writer")
        with issue.exclusive(self.root):
            self.assertTrue(self.root.exists())

    def test_reject_wrong_guardrails(self) -> None:
        card = {
            "decision": "independent check only",
            "failed": [],
            "false_allowance_per_1000": 3,
            "checks": {str(i): True for i in range(16)},
        }
        issue.passed({"summary": card})
        for bad in (
            dict(card, decision="hold"),
            dict(card, false_allowance_per_1000=5),
            dict(card, failed=["stale"]),
            dict(card, checks={}),
            dict(card, checks={**card["checks"], "1": False}),
        ):
            with self.assertRaises(ValueError):
                issue.passed({"summary": bad})

    def test_partial_and_mixed_map_sets(self) -> None:
        info = {"cases": [{"issue": i} for i in range(30)]}
        with (
            patch.object(issue.pairs, "completed", return_value=""),
            self.assertRaisesRegex(ValueError, "Missing paired forecasts"),
        ):
            issue.require_all(self.root, info, "m")
        with patch.object(issue.pairs, "completed", return_value="p"):
            for i in range(30):
                (self.root / f"{i}.npz").touch()
            self.assertEqual(len(issue.require_all(self.root, info, "m")["files"]), 30)
            (self.root / "extra.npz").touch()
            with self.assertRaises(ValueError):
                issue.require_all(self.root, info, "m")

    def test_only_matching_raw_radar_inventory(self) -> None:
        d = score.reserve(self.root) / "truth"
        d.mkdir(parents=True)
        info = {"frames": 1}
        reader = score.radar.radar
        path = reader.target(d, "DIX", 101)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"volume")
        method = freeze(
            d / "plan.json",
            {
                "group": "reserve",
                "plan": inputs.PLAN,
                "fetch": digest(Path(reader.__file__)),
                "archive": digest(Path(reader.storm_archive.__file__)),
                "code": digest(Path(score.radar.__file__)),
                "frames": 1,
            },
        )
        rec = freeze(
            d / "receipt.json",
            {
                "plan": inputs.PLAN,
                "method": method,
                "count": 1,
                "files": {"DIX-101": digest(path)},
            },
        )
        with patch.object(score.radar, "locations", return_value={("DIX", 101): d}):
            self.assertEqual(score.verify_radar(self.root, info, rec), 1)
            path.write_bytes(b"other volume")
            with self.assertRaises(ValueError):
                score.verify_radar(self.root, info, rec)

    def test_one_label_per_site_and_hour(self) -> None:
        f = self.root / "12.npz"
        placeholder = np.full((1, 3, 128, 128), np.nan, "f")
        info = {
            "cases": [{"issue": 12, "lead": 36, "sites": ["DIX"]}],
            "centers": {"DIX": [1, 2]},
        }
        for value in ("DIX", "ABR"):
            np.savez(f, method="m", issue=12, site=[value], lead=[36], y=placeholder)
            meta = {"method": "m", "files": {"12": digest(f)}}
            if value == "DIX":
                y = score.observations(self.root, meta, info, 12)
                self.assertTrue(np.isnan(y).all())
                self.assertEqual(y.shape, (3, 128, 128))
                f.write_bytes(b"other")
            with self.assertRaises(ValueError):
                score.observations(self.root, meta, info, 12)

    def test_development_inputs_never_select_reserve(self) -> None:
        with self.assertRaises(ValueError):
            score.replay(self.root, "reserve", "p")
        with self.assertRaises(ValueError):
            issue.pairs.design("reserve")
        self.assertNotIn("reserve", inputs.satellite.PLANS)
