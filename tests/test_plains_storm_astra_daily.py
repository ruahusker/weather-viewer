"""Exact intervals, duplicate reports, negative controls and daily measurement checks."""

from __future__ import annotations

import gzip
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from scripts.fart_astra import daily_check as check
from scripts.fart_astra import daily_extract as ex
from scripts.fart_astra import daily_plan as plan
from scripts.fart_astra import daily_raw as raw
from scripts.fart_astra import daily_score as score
from scripts.fart_astra import report


class TimeSelection(TestCase):
    def test_leads_24_through_60_with_omitted_snow_and_distinct_station_keys(
        self,
    ) -> None:
        rows = np.zeros(6, dtype=plan.FIELDS)
        rows["valid"] = [123, 124, 124, 143, 160, 161]
        rows["id"] = [b"abc", b"x", b"y", b"x", b"z", b"abc"]
        rows["snow"][2] = np.nan
        result = plan.select(rows, 100)
        np.testing.assert_array_equal(result["valid"], [124, 124, 143, 160])
        self.assertTrue(np.isnan(result[1]["snow"]))
        rows[2] = rows[1]
        with self.assertRaisesRegex(ValueError, "duplicated"):
            plan.select(rows, 100)

    def test_layout_must_exclude_observations(self) -> None:
        with TemporaryDirectory() as loc:
            path = Path(loc) / "where.npz"
            np.savez(path, lead=[24], pixel=[1], snow=[3])
            with self.assertRaisesRegex(ValueError, "Only time"):
                ex.positions(path, (2, 2))
            np.savez(path, lead=[23], pixel=[1])
            with self.assertRaisesRegex(ValueError, "Invalid"):
                ex.positions(path, (2, 2))
            np.savez(path, lead=[24], pixel=[4])
            with self.assertRaisesRegex(ValueError, "Invalid"):
                ex.positions(path, (2, 2))

    def test_sample_uses_cumulative_differences_at_same_pixel(self) -> None:
        sample = ex.Sample(np.array([24, 30, 60, 60]), np.array([0, 1, 2, 2]))
        for h in range(61):
            fields = {
                key: np.array([[h, h * h, 2 * h]], "d") * 25.4 * (i + 1)
                for i, key in enumerate(ex.FIELDS)
            }
            sample.accept(h, fields)
        np.testing.assert_allclose(
            sample.totals(), np.outer([24, 864, 48, 48], [1, 2, 3])
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            sample.accept(60, fields)

    def test_invalid_interval_never_treated_as_zero(self) -> None:
        s = ex.Sample(np.array([24]), np.array([0]))
        s.accept(0, {k: np.array([1]) for k in ex.FIELDS})
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            s.totals()
        s.accept(24, {k: np.array([0]) for k in ex.FIELDS})
        with self.assertRaisesRegex(ValueError, "Decreasing"):
            s.totals()

    def test_station_replay_requires_matching_amounts(self) -> None:
        a = np.full((60, 10), 5.0)
        self.assertEqual(check.water_check(a, a + 1e-7)["n"], 600)
        with self.assertRaisesRegex(ValueError, "changed"):
            check.water_check(a, a + 0.0005)
        with self.assertRaisesRegex(ValueError, "changed"):
            check.water_check(a, np.where(np.arange(60)[:, None] == 4, 6, a))


class OriginalReadings(TestCase):
    def test_raw_measurement_units_and_flags(self) -> None:
        self.assertEqual(raw.decode(b"254", b""), 100)
        self.assertEqual(raw.decode(b"25", b""), 10)
        self.assertEqual(raw.decode(b"25", b"T"), 0)
        with self.assertRaises(ValueError):
            raw.decode(b"-1", b"")

    def test_both_gauge_endpoints_required(self) -> None:
        first = b"US1NE000001202601010700"
        last = b"US1NE000001202601020700"
        need = {first: [False, False, None, None], last: [False, False, 100, 10]}
        with TemporaryDirectory() as folder:
            path = Path(folder) / "test.gz"
            with gzip.open(path, "wb") as out:
                out.write(b"US1NE000001,20260102,PRCP,254,,,N,0700\n")
                out.write(b"US1NE000001,20260102,SNOW,25,,,N,0700\n")
                out.write(b"US1NE000001,20260101,PRCP,254,,x,N,0700\n")
            with self.assertRaisesRegex(ValueError, "endpoint"):
                raw.confirm(path, {k: v.copy() for k, v in need.items()})
            with gzip.open(path, "ab") as out:
                out.write(b"US1NE000001,20260101,PRCP,254,,,N,0700\n")
            self.assertEqual(raw.confirm(path, need), (2, 1))


class DailyMetrics(TestCase):
    def test_missing_snow_is_excluded_and_zeroes_are_scored(self) -> None:
        y = np.array([0, np.nan, 0.1, 1.0, 0])
        x = np.array([[1, 10, 0.1, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0.1, 1.0, 0]])
        a = score.count(y, x, 0.1)
        m = score.metrics(a)
        np.testing.assert_array_equal(m["reports"], [4, 4, 4])
        np.testing.assert_allclose(m["mae"], [0.5, 0.275, 0])
        np.testing.assert_allclose(m["detection"], [0.5, 0, 1])
        np.testing.assert_allclose(m["csi"], [1 / 3, 0, 1])
        np.testing.assert_allclose(m["false_per_1000"], [500, 0, 0])
        self.assertTrue(np.isnan(m["far"][1]))
        stats = report.group(np.stack([a, a]), score.metrics)
        self.assertEqual(stats["launches"], 2)
        self.assertEqual(
            stats["contrasts"]["operator_vs_r29a"]["mae"]["interval"], [-0.5, -0.5]
        )

    def test_numerical_failure_cannot_change_paired_cases(self) -> None:
        with self.assertRaises(ValueError):
            score.count(np.array([0.1]), np.array([[np.nan]]), 0.1)
        empty = score.metrics(score.count(np.array([np.nan]), np.array([[0.0]]), 0.1))
        self.assertTrue(np.isnan(empty["mae"][0]))
