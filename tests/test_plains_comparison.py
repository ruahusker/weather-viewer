"""Paired model generation comparisons on a locked verification sample."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains.compare_versions import (
    compare,
    save_losses,
    verified_change,
    weekly_intervals,
)


class VersionTests(unittest.TestCase):
    def test_weekly_intervals_keep_repeated_issues_together(self) -> None:
        times = np.arange(14) * 168
        gains = np.arange(14, dtype=float)[:, None]
        n = np.ones_like(gains)
        expected = weekly_intervals(times, gains, n)
        self.assertEqual(
            weekly_intervals(
                np.repeat(times, 2) + np.tile([0, 1], len(times)),
                np.repeat(gains, 2, axis=0),
                np.repeat(n, 2, axis=0),
            ),
            expected,
        )
        self.assertTrue(expected[0][0] < gains.mean() < expected[0][1])
        self.assertEqual(weekly_intervals(times[:11], gains[:11], n[:11]), {})
        self.assertEqual(weekly_intervals(times, gains, np.zeros_like(n)), {})
        with self.assertRaises(ValueError):
            weekly_intervals(times, gains[:-1], n)

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.ref = Path(folder.name) / "before.npz"
        self.alt = Path(folder.name) / "after.npz"
        self.run = {
            "times": np.arange(14) * 168,
            "leads": np.array([1, 60]),
            "ids": np.array([3, 19, 26]),
            "pred": np.zeros((14, 2, 3, 18), np.float32),
            "obs": np.zeros((14, 2, 3, 16), np.float32),
        }
        self.run["obs"][:, 1, 0, 0] = np.nan
        self.run["obs"][:, 0, :, 8] = 0.01
        self.run["pred"][..., 0] = -2
        save_losses(self.run, self.ref)

    def test_loss_weighting_and_intervals(self) -> None:
        self.run["pred"][:, 0, :, 0] = 1
        self.run["pred"][:, 1, :, 0] = 3
        self.run["pred"][..., 10] = 0.5
        save_losses(self.run, self.alt)
        report = compare(self.ref, self.alt)
        row = report["all"]["temperature_mae_f"]
        self.assertEqual(row["pairs"], 70)
        self.assertAlmostEqual(row["error_reduction"], 0.2)
        self.assertEqual(row["interval95"], [0.2, 0.2])
        self.assertEqual(report["leads"]["60"]["temperature_mae_f"]["interval95"], [-1, -1])
        self.assertEqual(report["leads"]["1"]["rain_brier"]["error_reduction"], 0.75)
        self.assertEqual(report["leads"]["60"]["rain_brier"]["error_reduction"], -0.25)

    def test_display_scores_require_matching_verification(self) -> None:
        self.run["source"] = '{"experiment":"tracked"}'
        save_losses(self.run, self.alt)
        scores = compare(self.ref, self.alt)
        result = {
            "starts": 14,
            "sites": 3,
            "first": "1970-01-01T00:00:00+00:00",
            "last": "1970-04-02T00:00:00+00:00",
            "source": {"experiment": "tracked"},
            "by_hour": {"1": {}, "60": {}},
        }
        self.assertIs(verified_change(result, scores), scores)
        for change in [
            {"source": {}},
            {"starts": 13},
            {"last": result["first"]},
            {"by_hour": {}},
        ]:
            with self.assertRaises(ValueError):
                verified_change({**result, **change}, scores)
        scores["leads"]["60"]["temperature_mae_f"]["error_reduction"] += 1
        with self.assertRaises(ValueError):
            verified_change(result, scores)

    def test_reference_stations_have_separate_thermometer_and_rain_pairs(self) -> None:
        case = {
            **self.run,
            "ids": ["alpha", "beta", "gamma"],
            "pred": self.run["pred"][..., [0, 9, 10, 11]],
            "obs": self.run["obs"][..., [0, 8]],
        }
        case["obs"][:, 0, 1, 1] = np.nan
        save_losses(case, self.ref, uscrn=True)
        case["pred"][..., 0] = 1.75
        case["pred"][..., 2] = 0.25
        save_losses(case, self.alt, uscrn=True)
        scores = compare(self.ref, self.alt)
        self.assertEqual(scores["all"]["temperature_mae_f"]["pairs"], 70)
        self.assertEqual(scores["all"]["temperature_mae_f"]["interval95"], [0.25, 0.25])
        self.assertEqual(scores["all"]["rain_brier"]["pairs"], 70)
        self.assertEqual(scores["leads"]["60"]["rain_brier"]["pairs"], 42)
        self.assertNotIn("pressure_mae_hpa", scores["all"])
        case["ids"].reverse()
        save_losses(case, self.alt, uscrn=True)
        with self.assertRaisesRegex(ValueError, "different ids"):
            compare(self.ref, self.alt)

    def test_reject_altered_reports_and_station_order(self) -> None:
        self.run["obs"][3, 1, 1, 0] += 1
        save_losses(self.run, self.alt)
        with self.assertRaisesRegex(ValueError, "reports"):
            compare(self.ref, self.alt)
        self.run["ids"] = self.run["ids"][::-1]
        save_losses(self.run, self.alt)
        with self.assertRaisesRegex(ValueError, "ids"):
            compare(self.ref, self.alt)

    def test_reject_missing_forecasts_at_verified_stations(self) -> None:
        self.run["pred"][0, 1, 1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Missing"):
            save_losses(self.run, self.alt)
