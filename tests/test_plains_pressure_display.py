"""Pressure chart estimates must never turn into model observations."""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi import HTTPException

from pipeline.plains import cities, profiles, render, render_hours
from pipeline.plains.pressure_display import FIELDS, PressureDisplay, chart_values, marker
from pipeline.plains.products import LEVELS, Hour
from web import plains

STAMP = "2026122600"


class PressureChartTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.ground = np.zeros((4, 6), np.float32)
        self.ground[:, 0] = [995, 905, 834, 825]
        self.ground[:, 5] = [300, 900, 1500, 1620]
        self.upper = np.zeros((4, len(LEVELS), 5), np.float32)
        self.upper[:, LEVELS.index(925)] = [5, 8, 3, 4, 800]
        self.upper[:, LEVELS.index(850)] = [1, -4, 5, 0, 1500]
        self.display = PressureDisplay.from_forecast(self.ground, self.upper)

    def test_only_missing_underground_chart_cells_are_replaced(self) -> None:
        values = np.array([np.nan, np.nan, np.nan, 12.5], dtype=np.float32)
        for key, level in FIELDS.items():
            result = self.display.fill(key, values)
            self.assertTrue(np.isnan(result[0]))
            self.assertEqual(np.isnan(result[1]), level == 850)
            self.assertTrue(np.isfinite(result[2]))
            self.assertEqual(result[3], 12.5)
        self.assertEqual(self.display.fill("temp_925mb", values)[1], 41)
        self.assertEqual(self.display.fill("rh_925mb", values)[1], 100)
        self.assertEqual(self.display.fill("wind_925mb", values)[1], 5)
        self.assertEqual(self.display.fill("wind_850mb_dir", values)[2], 270)
        np.testing.assert_equal(values, [np.nan, np.nan, np.nan, 12.5])
        for name in ("temp_700mb", "cape", "lapse_rate_850_500", "psfc"):
            self.assertIs(self.display.fill(name, values), values)
        with self.assertRaises(ValueError):
            chart_values("temp_500mb", self.upper[:, 0])

    def test_api_requires_request_and_published_chart_and_terrain_gap(self) -> None:
        reader = SimpleNamespace(
            folder=self.folder, point=Mock(return_value=None), cell_index=lambda *args: 3,
            _row=Mock(return_value=np.array([np.nan])), hours={"gh_850mb": [12]},
            centers=lambda: (np.arange(4), np.arange(4)), horizon=84,
        )
        args = STAMP, 12, "wind_850mb", 39.74, -105
        anchors = self.ground[3:], self.upper[3:], np.array([0])
        with patch.object(plains, "reader", return_value=reader), patch.object(
            profiles, "pressure_anchors", return_value=anchors
        ) as rebuild:
            with self.assertRaises(HTTPException):
                plains.point(*args, terrain=True)
            marker(self.folder, 12).touch()
            with self.assertRaises(HTTPException) as caught:
                plains.point(*args)
            self.assertEqual(caught.exception.detail["reason"], "below_ground")
            rebuild.assert_not_called()
            point = plains.point(*args, terrain=True)
            self.assertTrue(point["estimated"] and point["below_ground"])
            self.assertEqual(point["value"], 5)
            self.assertEqual(point["direction_deg"], 270)
            self.assertEqual(point["depth_below_ground_m"], 120)
            self.assertEqual(point["pressure_mb"], 825)
            reader._row.return_value = np.array([1500])
            with self.assertRaises(HTTPException):
                plains.point(*args, terrain=True)
            reader.point.return_value = {"value": 20, "source": "plains"}
            self.assertNotIn("estimated", plains.point(*args, terrain=True))
            rebuild.assert_called_once_with(reader, 3, 12, 13)

    def test_map_uses_estimate_after_writing_the_physical_grid(self) -> None:
        physical = np.array([30, 31, np.nan, np.nan], np.float32)
        writer = SimpleNamespace(folder=self.folder, add=Mock(side_effect=lambda k, h, v: v))
        with patch.object(cities, "NATIONAL", False), patch.object(cities, "cell_index", return_value=2):
            maps = render.Maps(self.folder, writer)
        maps.cities.cells = np.array([0, 2])
        with patch.object(render, "write_frame"), patch.object(render, "SHADED", set()), patch.object(
            maps, "fill"
        ) as fill:
            maps.render(0, Hour({"temp_850mb": physical}, {}), self.display)
        self.assertTrue(np.isnan(writer.add.call_args.args[2][2]))
        self.assertAlmostEqual(fill.call_args.args[1][2], 33.8, places=4)
        self.assertEqual(maps.cities.frames["temp_850mb"][0], [30, None])
        self.assertEqual(maps.cities.terrain["temp_850mb"][0], {"1": 33.8})
        self.assertTrue(marker(writer.folder, 0).exists())

    @unittest.skipUnless(hasattr(os, "fork"), "Requires the production fork renderer")
    def test_worker_receipts_keep_estimates_separate_and_hide_unreleased_hours(self) -> None:
        with patch.object(cities, "NATIONAL", False), patch.object(cities, "cell_index", return_value=2):
            city = cities.CityValues()
        city.cities, city.cells = [("A", 40, -105)], np.array([3])
        writer = SimpleNamespace(hours={})
        key = "gh_850mb"
        (self.folder / key).mkdir()

        def record(h: int, frame: Hour, display: PressureDisplay) -> None:
            raw = frame.fields[key]
            writer.hours[key] = [h]
            city.record(key, h, raw)
            city.estimates(key, h, display.fill(key, raw))

        maps = SimpleNamespace(writer=writer, cities=city, render=record)
        with patch.object(render_hours, "NATIONAL", True), patch.dict(
            os.environ, WX_PLAINS_WORKERS="2", WX_PLAINS_TAIL_WORKERS="2"
        ), render_hours.RenderHours(self.folder, maps, 0, lambda _: None, None) as workers:
            for h in range(2):
                workers.submit(h, Hour({key: np.full(4, np.nan)}, {}), self.ground, self.upper)
        self.assertEqual(writer.hours[key], [0, 1])
        self.assertEqual(city.terrain[key][1], {"0": 1500})
        city.write(self.folder, STAMP, through=0)
        table = json.loads((self.folder / key / "cities.json").read_text())
        self.assertEqual(table["frames"], {"0": [None]})
        self.assertEqual(table["terrain_estimates"], {"0": {"0": 1500}})
