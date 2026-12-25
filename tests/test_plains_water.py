"""Quality gates and clocks for snow depth and water measurements."""

import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar

import numpy as np

from pipeline.plains.observations import hour
from pipeline.plains.snow_water import SHAPES, SnowWater
from pipeline.plains.water_samples import paired


class PairedSnowTests(unittest.TestCase):
    site: ClassVar = {b"US1NEAB0022": (4, 13, "America/Chicago")}
    depth = b"US1NEAB0022,20230201,SNWD,254,,,N,0700"
    water = b"US1NEAB0022,20230201,WESD,381,,,N,0700"

    def test_metric_to_inch_measurement_conversion(self) -> None:
        rows = list(paired([self.water, self.depth], self.site))
        valid = hour(datetime(2023, 2, 1, 13, tzinfo=UTC))
        self.assertEqual(rows, [(valid, b"US1NEAB0022", 4, 13, 10, 1.5)])

    def test_require_matching_reports(self) -> None:
        for line in (
            self.water.replace(b"0700", b"0800"),
            self.water.replace(b"0201", b"0202"),
            self.water.replace(b"N,", b"7,"),
            self.water.replace(b",,,", b",,L,"),
            self.water.replace(b",,,", b",P,,"),
            self.water.replace(b"WESD", b"WESF"),
            self.water.replace(b"0022", b"0023"),
            self.water.replace(b"381", b"-9999"),
            self.water.replace(b"381", b"5000"),
            self.depth,
        ):
            self.assertEqual(list(paired([self.depth, line], self.site)), [], line)
        self.assertFalse(list(paired([self.depth, self.water, self.water], self.site)))

    def test_explicit_trace_and_zero_are_valid(self) -> None:
        rows = list(
            paired(
                [
                    self.water.replace(b"381,,", b"0,T,"),
                    self.depth.replace(b"254", b"0"),
                ],
                self.site,
            )
        )
        self.assertEqual(rows[0][-2:], (0, 0))


class DensityTests(unittest.TestCase):
    def setUp(self) -> None:
        params = tuple(np.zeros(s, dtype=np.float32) for s in SHAPES)
        params[-1][:] = np.log(0.20 / 0.80)
        self.net = SnowWater(params, 100, 0.15)
        self.points = np.array([[-100.1, 38.5, 620], [-85.5, 33.2, 335]], np.float32)

    def test_saved_weights_zero_depth_and_water_balance(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "water.npz"
            self.net.save(path)
            model = SnowWater.load(path)
        z = np.array([0, 8], np.float32)
        np.testing.assert_allclose(model.predict(102, z, self.points), [0, 1.6])
        with self.assertRaises(ValueError):
            model.predict(100, z, self.points)
        with self.assertRaises(ValueError):
            model.predict(101, -z, self.points)
        with self.assertRaises(ValueError):
            model.predict(101, z, self.points[:, :2])

    def test_block_boundary_and_per_report_times(self) -> None:
        coords = np.tile(self.points, (17001, 1))
        depth = np.linspace(0, 60, len(coords), dtype=np.float32)
        times = np.arange(len(coords)) + 101
        expect = depth * 0.2
        actual = self.net.predict(times, depth, coords)
        np.testing.assert_allclose(actual, expect)
        self.assertTrue(np.all((actual >= 0) & (actual <= depth)))

    def test_load_rejects_future_selection_and_mismatched_source(self) -> None:
        files = {
            "water.npz": "density",
            "snow.pt": "depth",
            "calibration.npz": "c",
            "terrain.npy": "t",
            "x.pt": "member",
        }
        meta = {"members": ["x.pt"], "files": files, "snow": ["snow_depth"]}
        src = {
            "start": 101,
            "end": 315,
            "issues": 200,
            "reports": 12500,
            "members": ["member"],
            "terrain": "t",
            "calibration": "c",
            "snow": "depth",
        }
        fit = {
            "model": "density",
            "fitted": 10001,
            "cutoff": 100,
            "mae": 0.3,
            "constant": 0.5,
        }
        row = {
            "n": 12500,
            "snowy": 2000,
            "model": {"mae": 0.1, "rmse": 0.2},
            "fixed": {"mae": 0.3, "rmse": 0.4},
            "historical": {"mae": 0.2, "rmse": 0.3},
        }
        scores = dict.fromkeys(("all", "snow", "early", "middle", "late"), row)
        report = {"selection": fit, "replay": src, "sparse": scores, "full": scores}
        self.net.check_replay(meta, report)
        for change in (
            {"snow": "another model"},
            {"start": 100},
            {"members": ["other"]},
        ):
            with self.assertRaises(ValueError):
                self.net.check_replay(meta, {**report, "replay": src | change})
        row["model"]["rmse"] = 0.5
        with self.assertRaises(ValueError):
            self.net.check_replay(meta, report)
