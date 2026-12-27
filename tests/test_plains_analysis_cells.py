"""Regression checks for retrospective storm placement and independent scoring."""

from __future__ import annotations

import ast
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains.observations import hour
from scripts.fart_analysis import (
    cell_history,
    cell_inputs,
    cell_net,
    cell_policy,
    outflow,
)
from scripts.fart_analysis import cell_metrics as cm
from scripts.fart_scorecard import cases, offline


class Cores(unittest.TestCase):
    def test_peak_separation_and_required_support(self) -> None:
        y = np.zeros((31, 31), "f")
        y[10:12, 10:12] = 35
        y[11, 12] = 42
        y[10:12, 19:21] = 37
        y[23, 23] = 55
        v = np.ones_like(y, bool)
        self.assertEqual(len(cm.peaks(y, v, 35)), 2)
        self.assertEqual(len(cm.peaks(y, v, 40)), 0)
        v[:, 17:] = False
        self.assertEqual(len(cm.peaks(y, v, 35)), 1)
        v[:, :11] = False
        self.assertEqual(len(cm.peaks(y, v, 35)), 0)

    def test_one_match_per_cell_and_cardinality(self) -> None:
        p = np.array([[0, 0], [0, 3]], "d")
        y = np.array([[0, 0], [0, -3]], "d")
        match = cm.match(p, y, 3)
        self.assertEqual(match[2], 2)
        self.assertEqual(match[3], 6)
        match = cm.match(p, y[:1], 3)
        self.assertEqual(match[2], 1)
        self.assertEqual(match[3], 0)
        self.assertEqual(match[4], 1.5)
        match = cm.match(p[:0], y, 24)
        self.assertEqual(match[2], 0)
        self.assertEqual(match[4], 24)

    def test_geometry(self) -> None:
        a = np.zeros((15, 15), "f")
        a[5:8, 5:8] = 36
        x = cm.evaluate(a, np.stack([a, np.zeros_like(a)]))
        self.assertEqual(x.shape, (2, 3, 3, 7))
        self.assertTrue(np.all(x[0, 1, :, 2] == 1))
        self.assertTrue(np.all(x[1, 1, :, 2] == 0))


class Weather(unittest.TestCase):
    def test_newtonian_response(self) -> None:
        f = np.zeros((45, 45, 18), "f")
        f[:, :, :14] = [24, 15, 18, 960, 1200, -10, 600, -4, 1.8, 0, 0, 0, 0, 0.45]
        f[:, :, 14:] = [1, 0, 0, -1]
        clear = np.full(f.shape[:2], -32, "f")
        dry = outflow.integrate(clear, f)
        self.assertEqual(float(dry.cooling.max()), 0.0)
        self.assertEqual(float(dry.ascent.max()), 0.0)
        rain = clear.copy()
        rain[15:30, 15:30] = 50
        cold = outflow.integrate(rain, f)
        self.assertGreater(float(cold.cooling.max()), 0.0)
        self.assertLessEqual(float(cold.cooling.max()), 6.0)
        self.assertLess(float(cold.east[22, 14]), 0.0)
        self.assertGreater(float(cold.east[22, 30]), 0.0)
        f[:, :, 2] = 24
        self.assertEqual(float(outflow.integrate(rain, f).cooling.max()), 0.0)

    def test_rectified_history(self) -> None:
        radar = np.zeros((3, 98), "f")
        sky = np.zeros((3, 74), "f")
        radar[:, 0] = 30
        sky[:, 43] = 2
        sky[:, 58] = 3
        z = cell_history.select(radar, sky)
        self.assertEqual(z.shape, (3, 27))
        np.testing.assert_array_equal(z[:, [0, 16, 21]], [[1, 2, 3]] * 3)
        with self.assertRaises(ValueError):
            cell_history.select(radar[:, :-1], sky)

    def test_supervision_and_support(self) -> None:
        grid = np.full((128, 128), np.nan, "f")
        grid[16:19, 16:19] = 35
        y = cell_net.outcome(grid)
        np.testing.assert_array_equal(y[[0, 1, 3], 0, 0], 1.0)
        self.assertEqual(float(y[3].sum()), 1.0)
        self.assertEqual(float(y[2].sum()), 0.0)
        self.assertTrue(np.isfinite(y).all())
        self.assertEqual(float(cell_inputs.reduce_grid(np.ones_like(grid)).min()), 1.0)

    def test_month_gap(self) -> None:
        times = np.array(
            [
                hour(datetime(2025, month, day, tzinfo=UTC))
                for month in range(1, 13)
                for day in (1, 12, 28)
            ]
        )
        seen = np.zeros(len(times), int)
        for k in range(4):
            train, test = cell_net.partition(times, k)
            self.assertGreater(int(np.abs(times[train, None] - times[test]).min()), 48)
            seen[test] += 1
        np.testing.assert_array_equal(seen, 1)

    def test_corrections_bounded_and_no_creation(self) -> None:
        z = np.linspace(0, 60, 128**2, dtype="f").reshape(128, 128)
        # All archived forecasts use integer hundredths of a dBZ.
        z = np.around(z, 2)
        z[z < 5] = -32
        x = np.flip(z, 0)
        for value in (0.0, 1.0):
            forecast = cell_policy.reconstruct(np.full((3, 32, 32), value, "f"))
            for m in cell_policy.screen().values():
                out = m.apply((z, x, z), forecast)
                self.assertFalse(np.any((z < 5) & (out >= 5)))
                self.assertLessEqual(
                    float(abs(out[out >= 5] - z[out >= 5]).max()), 10.01
                )
                if m.weak == 0:
                    np.testing.assert_array_equal(out >= 20, z >= 20)
        with self.assertRaises(ValueError):
            cell_policy.reconstruct(np.full((3, 32, 32), 1.01, "f"))


class Scorecard(unittest.TestCase):
    def test_archive_hour_and_schedule(self) -> None:
        d = datetime(2026, 1, 2, 6, tzinfo=UTC)
        self.assertTrue(cases.scheduled(hour(d), 48))
        self.assertFalse(cases.scheduled(hour(d), 49))
        self.assertTrue(cases.scheduled(hour(d) + 1, 18))
        self.assertFalse(cases.scheduled(hour(d) + 1, 19))
        line = b"17:230:d=2026010206:REFC:entire atmosphere:6 hour fcst:\n18:460:d=2026010206:OTHER:surface:6 hour fcst:\n"
        self.assertEqual(offline.interval(line, d, 6), (230, 459))
        for body, h in [(line, 5), (line * 2, 6), (line.replace(b"0206", b"0212"), 6)]:
            with self.assertRaises(ValueError):
                offline.interval(body, d, h)

    def test_no_reverse_import(self) -> None:
        base = Path(__file__).resolve().parents[1]
        for folder in ("scripts/fart_analysis", "pipeline/plains"):
            for f in (base / folder).glob("*.py"):
                for node in ast.walk(ast.parse(f.read_text())):
                    if isinstance(node, (ast.ImportFrom, ast.Import)):
                        self.assertNotIn("fart_scorecard", ast.unparse(node), str(f))
