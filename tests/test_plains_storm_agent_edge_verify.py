"""Regression checks for supplementary radar-fill verification."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.fart_agent import edge_evaluate as ev
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f


class TestEdgeComparison(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((45, 40), "f")
        self.y[12:18, 10:23] = 35
        self.y[2, 2] = np.nan
        self.coverage = np.ones_like(self.y)
        self.coverage[:20] = 0.45
        x = np.nan_to_num(self.y, nan=25)
        z = np.nan_to_num(self.y, nan=0)
        x[25:29, 20] = 25
        z[12:14, 11] = 0
        z[25, 25] = 20
        z[1, 1] = 20
        self.pair = np.stack([x, z])
        self.scores = {
            str(d): [e.scores(e.cells(self.y, v, d)) for v in self.pair]
            for d in e.THRESHOLDS
        }

    def test_counts_keep_unmeasured_separate(self) -> None:
        row = ev.compare_hour(self.y, self.pair, self.coverage, self.scores, 4)["20"]
        self.assertEqual(
            row["changes"],
            {
                "false_added": 2,
                "false_removed": 4,
                "hits_added": 0,
                "hits_removed": 2,
                "unmeasured_changes": 1,
            },
        )
        self.assertEqual(
            row["low_support_changes"],
            {
                "false_added": 1,
                "false_removed": 0,
                "hits_added": 0,
                "hits_removed": 2,
                "unmeasured_changes": 1,
            },
        )
        self.assertEqual(row["high_support_changes"]["unmeasured_changes"], 0)
        self.assertEqual(
            row["equal_area"]["original"]["forecast"],
            row["equal_area"]["local"]["forecast"],
        )
        self.assertLess(row["increment"]["per1000"], 0)
        self.assertLess(row["increment"]["pod"], 0)

    def test_independent_recount(self) -> None:
        self.scores["20"][0]["hits"] += 1
        with self.assertRaisesRegex(ValueError, "independent"):
            ev.compare_hour(self.y, self.pair, self.coverage, self.scores, 4)

    def test_mismatched_support(self) -> None:
        before = dict.fromkeys(ev.INVARIANTS, self.coverage[None])
        after = before.copy()
        for key in e.RADAR:
            before[key] = self.pair[0:1]
            after[key] = self.pair[1:]
        row = ev.paired(before, after)["reflectivity"]["20"][0]
        self.assertEqual(row["added"], 2)
        self.assertEqual(row["removed"], 7)
        self.assertEqual(row["removed_weak"], 3)
        for key in ev.INVARIANTS:
            with self.assertRaisesRegex(ValueError, key):
                ev.paired(before, {**after, key: self.coverage[None] + 0.1})
        with self.assertRaises(ValueError):
            ev.compare_hour(self.y, self.pair, self.coverage * 2, self.scores, 2)

    def test_locked_time_enforced(self) -> None:
        with TemporaryDirectory() as folder:
            home = Path(folder)
            (home / "edge").mkdir()
            pin = f.record(
                home / "edge/sealed.json",
                {
                    "issued": "a",
                    "plan": "b",
                    "time": ev.n.END.isoformat(),
                    "original": ev.edge_issue.ORIGINAL,
                },
            )
            with (
                patch.object(
                    ev.edge_issue,
                    "verify",
                    return_value={"finish": ev.n.START.isoformat()},
                ),
                self.assertRaisesRegex(ValueError, "Unverified"),
            ):
                ev.locked(home, pin)
        with self.assertRaises(ValueError):
            ev.evaluate(Path("."), "", "", "", 2, True)
