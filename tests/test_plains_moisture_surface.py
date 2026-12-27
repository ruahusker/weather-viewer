"""Case timing, direct sensor alignment, forecast windows and rainfall checks."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.fart_moisture import points
from scripts.fart_moisture.microwave import BANDS, dates, filename, load
from scripts.fart_moisture.surface_model import FIELDS, apply, vertical
from scripts.fart_moisture.surface_pairs import COLUMNS, observed, projected
from scripts.fart_moisture.surface_scores import records, single


class SurfaceTests(unittest.TestCase):
    def test_column_cannot_see_display_only_estimates(self) -> None:
        ground = np.array([[800.0, 12.0, 7.0, 2.0, 3.0, 1800.0]])
        upper = np.zeros((1, 5, 5))
        upper[0, :, 4] = [700.0, 1580.0, 3050.0, 5700.0, 7400.0]
        first = vertical(ground, upper)
        upper[0, :2, :4] = np.nan
        np.testing.assert_array_equal(vertical(ground, upper), first)
        upper[0, 2, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            vertical(ground, upper)

    def test_surface_corrections_are_bounded(self) -> None:
        p = np.zeros((4, len(COLUMNS)), "f")
        p[:, 7] = [0, 0.25, 0.75, 1.0]
        d = np.ones((4, len(FIELDS)), "f")
        d[:, 0] = -1.0
        d[:, 5] = -2.0
        q = apply(p, d, 0.5)
        self.assertTrue(np.all(q[:, 1] <= q[:, 0]))
        self.assertTrue(np.all(q[:, 4] <= q[:, 5]))
        self.assertTrue(np.all(q[:, 7] >= 0.0) and np.all(q[:, 7] <= 1.0))
        self.assertTrue(np.all(q[:, 12] >= 0.0))
        np.testing.assert_array_equal(apply(p, d, 0.0), p)
        with self.assertRaisesRegex(ValueError, "Correction"):
            apply(p, d * 50.0)

    def test_paired_gain_keeps_stations_and_leads_together(self) -> None:
        blocks = records(np.array([100, 100, 102, 268, 268]), draws=100)
        self.assertEqual(blocks[1].shape, (100, 2))
        target = np.array([[0.0, 1.0, np.nan]] * 5)
        x = {"base": np.full_like(target, 0.5), "better": target.copy()}
        a = single("pop", x, target, blocks, ["base"])
        self.assertEqual(a["n"], 10)
        gain = a["forecasts"]["better"]["gain"]["base"]
        np.testing.assert_allclose([gain[0], *gain[1]], 0.25)
        x["better"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Unmatched support"):
            single("pop", x, target, blocks, ["base"])

    def test_partial_rain_windows_are_not_assumed_clear(self) -> None:
        rows = np.zeros((12, 3, 16), "f")
        rows[-1, :, 8] = 0.01
        rows[0, 1, 8] = np.nan
        gauge = np.ones((12, 3), bool)
        gauge[-5, 2] = False
        y = observed(rows, gauge)
        np.testing.assert_array_equal(y[:, COLUMNS.index("pop")], 1)
        np.testing.assert_allclose(y[:, COLUMNS.index("qpf6")], [0.01, 0.01, np.nan])
        np.testing.assert_allclose(y[:, COLUMNS.index("qpf12")], [0.01, np.nan, np.nan])
        np.testing.assert_allclose(y[:, COLUMNS.index("pop6")], [1, 1, np.nan])
        rows[-1, :, 8] = np.nan
        rows[-1, :, 5] = np.nan
        y = observed(rows, gauge)
        self.assertTrue(np.isnan(y[:, [7, 8, 11, 12, 13, 14]]).all())

    def test_point_series_uses_public_probability_and_qpf_rules(self) -> None:
        f = np.zeros((2, 18), "f")
        series = np.zeros((12, 2, 3), "f")
        series[-6:, :, 0] = np.arange(1, 7)[:, None] * 0.01
        series[-6:, :, 1] = 0.12
        f[:, 10] = 0.12
        f[:, 17] = [0.01, 0.95]
        p = projected(f, series)
        np.testing.assert_allclose(p[:, 8], [0.12, 0.72], rtol=1.0e-6)
        np.testing.assert_allclose(p[:, 12:15], [[0.06, 0.21, 0.21]] * 2, rtol=1.0e-6)
        f[0, 10] = 0.5
        with self.assertRaisesRegex(ValueError, "ending hour"):
            projected(f, series)

    def test_reference_fields_use_utc_header_geolocation(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(points, "STATES", ("IA",)),
            patch.object(points, "pixel", return_value=(1, 2)),
        ):
            directory = Path(tmp)
            for i in range(82):
                (directory / f"CRNH0203-2026-IA_test_{i}.txt").write_text(
                    f"{50000 + i} 20260101 0100 20251231 1900 2.3 -92.71 42.16\n"
                )
            result = points.reference_positions(directory)
            self.assertEqual(len(result), 82)
            self.assertEqual((result[0]["lon"], result[0]["lat"]), (-92.71, 42.16))

    def test_late_microwave_records_are_unavailable(self) -> None:
        issue = datetime(2024, 5, 8, 10, tzinfo=UTC)
        self.assertIn(issue, dates(2024))
        self.assertEqual(len(set(dates(2024))), 48)
        files = []
        for lag in (0, 1):
            files.append(
                {
                    "begin": (issue - timedelta(hours=2)).isoformat(),
                    "end": (issue - timedelta(hours=1)).isoformat(),
                    "received": (issue + timedelta(seconds=lag)).isoformat(),
                    "points": 1,
                }
            )
        meta = {
            "satellite": "n20",
            "start": (issue - timedelta(hours=5)).isoformat(),
            "end": issue.isoformat(),
            "channels": BANDS,
            "files": files,
        }
        data = np.array(
            [[i, 1, 2, 43, -96, 50, 250, 250, 255, 240, 235] for i in range(2)], "f"
        )
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / filename("n20", issue)
            np.savez(f, points=data, meta=json.dumps(meta))
            selected, ages = load(f, "n20", issue)
            np.testing.assert_array_equal(selected, data[:1])
            np.testing.assert_array_equal(ages, [2])
            data[-1, 0] = 0
            np.savez(f, points=data, meta=json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "counts"):
                load(f, "n20", issue)
