"""Post-decision verification on synthetic data, with no external fetches."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_scorecard import blind_export, daily, daily_export, independent
from scripts.fart_scorecard import held_schedule as plan
from scripts.fart_unified import verification

T = 491382


def synthetic(t=T):
    site = "DMX"
    info = {
        "centers": {site: daily_export.center(site)},
        "cases": [{"lead": h, "sites": [site], "issue": t} for h in (16, 23, 36, 48)],
    }
    shape = (12, 128, 128)
    b = np.full(shape, -32, np.float32)
    b[:, 60:68, 60:68] = 37.0
    y = b.copy()
    y[:, :18] = np.nan
    y[:, 51:55, 55:60] = 25.0
    y[4] = np.nan
    y[2] = -32.0
    m = b.copy()
    m[:, 51:55, 55:60] = 25.0
    row = SimpleNamespace(
        t=t,
        b=b,
        m=m,
        s=np.full(12, site),
        h=np.array([h + j for h in (16, 23, 36, 48) for j in range(3)]),
    )
    scores = verification.assess(
        info, t, row.s, row.h, np.ones((4, 128, 128), bool), b, m, y, b < 5
    )
    retained = {(site, t, h) for h in (16, 23, 36)}
    return row, y, scores, retained


def padded(rows):
    return hashlib.sha256(
        json.dumps([r[:4] for r in sorted(rows)], separators=(",", ":")).encode("ascii")
    ).hexdigest()


class HeldScorecardTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        base = Path(d.name).resolve()
        self.out = base / "fart-scorecard-20261228" / "independent"
        self.src = base / "study" / "inputs"
        (self.out / "cases").mkdir(parents=True)

    def test_archive_requires_official_score_first(self):
        verdict = {
            "name": plan.NAME,
            "decision": "independent check",
            "locked": True,
            "reference": "r29a",
            "comparison_only": True,
        }
        with (
            mock.patch.object(
                blind_export.archive,
                "read",
                side_effect=[
                    verdict,
                    {"name": plan.NAME, "choice": plan.CHOICE},
                    {"independent": True, "files": {}},
                ],
            ),
            mock.patch.object(blind_export.blind_score, "observations") as observe,
            self.assertRaises(ValueError),
        ):
            blind_export.export(self.src, self.out, "a" * 64)
        observe.assert_not_called()
        self.assertFalse((self.out / "selection.json").exists())

    def test_matching_year_and_directory(self):
        daily.root(self.out, year=2026)
        daily.validate_clock(T, 48, f"{T}-48.npz", year=2026)
        for t, h in [(T, 49), (T + 1, 19), (482232, 20), (T, 12)]:
            with self.assertRaises(ValueError):
                daily.validate_clock(t, h, f"{t}-{h:02d}.npz", year=2026)
        with self.assertRaises(ValueError):
            daily.root(self.out)
        (self.out / "scores").symlink_to(self.out / "cases", target_is_directory=True)
        with self.assertRaises(ValueError):
            plan.check_path(self.out)

    def test_exclude_out_of_range_but_keep_quiet(self):
        x = synthetic()
        rows, hours = blind_export.launch(*x)
        self.assertEqual(len(rows), 10)
        self.assertEqual(set(hours), {16, 17, 18, 23, 25, 36, 37, 38, 48})
        self.assertEqual(len(hours[18]), 1)
        self.assertEqual(hours[18][0].counts[0, 1], 0)
        self.assertFalse(hours[48][0].separate)
        row, _, _, _ = x
        row.h[0] += 1
        with self.assertRaises(ValueError):
            blind_export.launch(*x)

    def test_counts_and_valid_hour(self):
        row, y, z, keep = synthetic()
        z["scores"][2, 1, 1, 2] += 1
        with self.assertRaises(ValueError):
            blind_export.launch(row, y, z, keep)
        z["scores"][2, 1, 1, 2] -= 1
        z["valid"][0] += 1
        with self.assertRaises(ValueError):
            blind_export.launch(row, y, z, keep)

    def test_roster_and_flags(self):
        rows, _ = blind_export.launch(*synthetic())
        with mock.patch.object(plan, "SCHEDULE", padded(rows)):
            measured, hours = plan.summarize(rows)
            self.assertEqual(measured, {"main": [3, 2, 4], "sensitivity": [3, 2, 3]})
            self.assertNotIn(f"{T}-24.npz", hours)
            for other in (
                rows[1:],
                rows + [rows[0]],
                rows[:-1] + [(*rows[-1][:3], True, True)],
            ):
                with self.assertRaises(ValueError):
                    plan.summarize(other)

    def test_compare_with_paired_launch_blocks_and_missing_radar(self):
        exposures = []
        files = {}
        proof = freeze(
            self.out / "selection.json",
            {
                "comparison_only": True,
                "recipe": plan.RECIPE,
                "choice": plan.CHOICE,
                "name": plan.NAME,
                "official": "f" * 64,
                "independent": True,
                "reference": "r29a",
                "failed": {"main": ["stale"], "sensitivity": []},
                "sources": {plan.__name__: digest(Path(plan.__file__))},
            },
        )
        for t in (T, T + 174):
            rows, hours = blind_export.launch(*synthetic(t))
            exposures.extend(rows)
            for h, frames in hours.items():
                key = f"{t}-{h:02d}.npz"
                files[key] = daily_export.put(
                    self.out / "cases" / key, daily_export.arrays(frames, proof)
                )
        field = np.full((daily.offline.NY, daily.offline.NX), -32, dtype="f")
        with (
            mock.patch.object(plan, "SCHEDULE", padded(exposures)),
            mock.patch.object(daily, "ProcessPoolExecutor", ThreadPoolExecutor),
            mock.patch.object(
                daily.offline, "download", return_value=(b"", {})
            ) as fetch,
            mock.patch.object(daily.offline, "decode", return_value=(field, "test")),
        ):
            measured, _ = plan.summarize(exposures)
            pin = freeze(
                self.out / "cases/receipt.json",
                {
                    "selection": proof,
                    "files": files,
                    "measured": measured,
                    "schedule": exposures,
                },
            )
            out = independent.main(self.out, pin, 1)
            card = daily.read(self.out / "summary.json", out)
            self.assertEqual(fetch.call_count, 18)
            self.assertEqual(
                card["measured"], {"main": [6, 4, 8], "sensitivity": [6, 4, 6]}
            )
            for group, n in (("main", 8), ("sensitivity", 6)):
                results = card["groups"][group]
                self.assertEqual(len(results), 3)
                band = results["HRRR minus survival-constant"]["F36-48"]
                self.assertEqual(band["launches"], 2)
                self.assertEqual(band["cases"], n)
                self.assertEqual(band["thresholds"]["20"]["counts"]["hit"], [84 * n, 0])
            (self.out / "cases" / next(iter(files))).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                independent.inputs(self.out, pin)
