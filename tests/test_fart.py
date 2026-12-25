"""National FART forecast, observation cutoff and private grid regression tests."""

from __future__ import annotations

import subprocess
import sys
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from pipeline.plains import (
    compressed,
    cwop,
    cwop_data,
    extended_grid,
    national_grid,
    pressure,
    service,
)
from pipeline.plains.coverage import LOWER_48, REGIONS


class CommunityTests(unittest.TestCase):
    hour = 494784

    def test_unreachable_host_falls_back_to_same_noaa_hour_and_checks_cutoff(self) -> None:
        observations = self.readings(self.hour)
        with (
            patch.dict("os.environ", WX_PLAINS_CWOP_HOST="weather"),
            patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("ssh", 8)),
            patch.object(cwop_data, "collect", return_value=observations) as fetch,
        ):
            self.assertIs(cwop.live(self.hour), observations)
            self.assertEqual(fetch.call_args.args[1], self.hour)
            self.assertFalse(fetch.call_args.kwargs["cache"])
            observations["time"][0] = self.hour * 3600
            with self.assertRaises(ValueError):
                cwop.live(self.hour)

    @staticmethod
    def readings(t: int) -> np.ndarray:
        obs = np.zeros(40, cwop_data.SAMPLE)
        obs["site"] = [f"Station{i:02d}".encode() for i in range(len(obs))]
        obs["lat"] = 40 + np.arange(len(obs)) * 0.016
        obs["lon"] = -97
        obs["height"] = 400
        obs["time"] = t * 3600 - 300
        obs["received"] = t * 3600 + 180
        obs["temp"], obs["rh"] = 60, 80
        # Give instruments different absolute offsets on purpose.
        obs["altimeter"] = 1008 + np.arange(len(obs)) / 4
        return obs

    def test_cutoff_rejects_impossible_reports_and_late_deliveries(self) -> None:
        t = self.hour
        obs = self.readings(t)
        cwop.validate(obs, t)
        for field, value in [
            ("time", t * 3600),
            ("time", t * 3600 - 1801),
            ("received", t * 3600 + 901),
            ("temp", np.nan),
            ("rh", 101),
            ("lat", np.nan),
            ("height", 4800),
            ("site", obs[1]["site"]),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                sample = obs.copy()
                sample[field][0] = value
                cwop.validate(sample, t)
        obs["rh"] = np.nan
        cwop.validate(obs, t)

    def test_pressure_uses_same_instrument_over_three_hours(self) -> None:
        later = self.readings(self.hour)
        early = self.readings(self.hour - pressure.LAG)
        later["altimeter"] -= 3
        early["height"][0] += 2
        early["lat"][1] += 0.01
        later["altimeter"][2] = np.nan
        early["altimeter"][3] -= 25
        early["time"][4] -= 1000
        early["site"][5] = b"other"
        later["time"][6] -= 180
        early["altimeter"][6] -= 0.05
        with patch.object(
            pressure, "projected", side_effect=lambda xyz: xyz * [100, 100, 1]
        ):
            points, changes, stamp = pressure.paired(later, early[::-1], self.hour)
        self.assertEqual(len(points), len(early) - 6)
        self.assertEqual(len(stamp), len(points))
        np.testing.assert_allclose(changes, -3, atol=0.0001)
        self.assertTrue((stamp < self.hour * 3600).all())

    def test_asos_pressure_change_never_substitutes_sea_level_pressure(self) -> None:
        earlier = np.full((3, 16), np.nan, np.float32)
        earlier[:, 6:8] = 0
        later = earlier.copy()
        later[:, 6] = 7
        later[:, 7] = [1.5, 19.0, np.nan]
        np.testing.assert_allclose(pressure.asos(later, earlier), [1.5, np.nan, np.nan])

    def test_spatial_qc_requires_independent_barometers(self) -> None:
        points = np.column_stack((1.5 * np.arange(40), np.zeros((40, 2))))
        ref = pressure.Reference(pressure.cKDTree(points[:, :2]), np.full(40, 1.0))
        changes = np.full(40, 1.4)
        changes[18] = 3.8
        trend = pressure.Barometers(ref, points, changes, np.ones(40))
        self.assertEqual(trend.stats["pressure"], 39)
        self.assertFalse(trend.valid[18])
        base, anomaly, fade = trend.predict(np.array([[20, 0], [20, 30], [500, 500]]))
        self.assertAlmostEqual(base[0], 1.0)
        self.assertEqual(fade[0], 0)
        self.assertGreater(anomaly[1], 0)
        self.assertGreater(fade[1], 0)
        self.assertEqual(anomaly[2], 0)
        self.assertTrue(np.isnan(base[2]))

    def test_unavailable_stations_do_not_block_airports(self) -> None:
        with (
            patch.object(cwop, "snapshot", side_effect=OSError("offline")),
            self.assertLogs(cwop.LOG, "WARNING"),
        ):
            change, status = cwop.current(
                cwop.Response(np.ones((7, 3)), {}), self.hour, None, None
            )
        self.assertIsNone(change)
        self.assertEqual(status, {"available": False, "accepted": 0})

    def test_public_cwop_errors_match_enabled_leads_and_exclude_raw_data(self) -> None:
        case = {"reports": 124, "mae": 3.4, "adjusted_mae": 2.5, "site": "private"}
        report = {
            "test": True,
            "year": 2026,
            "version": cwop.VERSION,
            "verification_issues": 110,
            "heldout_asos_folds": 4,
            "inputs": ["private"],
            "gain": [[1.0, 0.0, 1.0]] + [[0.0, 0.0, 0.0]] * 6,
            "scores": [{"temp_f": case, "pressure_hpa": case}] + [{} for _ in range(6)],
        }
        public = cwop.validation_summary(report)
        self.assertEqual(set(public["by_hour"]), {"0"})
        self.assertEqual(set(public["by_hour"]["0"]), {"temp_f", "pressure_hpa"})
        self.assertNotIn("private", str(public))
        for bad in ({"test": False}, {"scores": []}, {"verification_issues": 30}):
            with self.assertRaises(ValueError):
                cwop.validation_summary(dict(report, **bad))

    def test_invalid_observation_host_is_never_executed(self) -> None:
        with (
            patch.dict("os.environ", WX_PLAINS_CWOP_HOST="-oops"),
            patch.object(subprocess, "run") as run,
            self.assertRaises(ValueError),
        ):
            cwop.live(self.hour)
        run.assert_not_called()


class StorageTests(unittest.TestCase):
    def test_out_of_order_hours_partial_blocks_and_extremes_roundtrip(self) -> None:
        n = 2 * compressed.BLOCK + 1
        values = np.random.default_rng(87).integers(
            -32768, 32768, (3, n), dtype=compressed.CODE
        )
        values[:, :4] = [32767, -32768, -1, 0]
        with TemporaryDirectory() as folder:
            store = compressed.Storage(Path(folder), n, 60)
            hours = [0, 6, 60]
            for i in (2, 0, 1):
                store.write("temp_2m", hours[i], values[i])
            with self.assertRaises(ValueError):
                store.write("temp_2m", 60, values[0])
            with self.assertRaises(ValueError):
                store.verify("temp_2m", [0, 60])
            for indexed in (False, True):
                if indexed:
                    store.finalize("temp_2m", hours)
                for i, h in enumerate(hours):
                    np.testing.assert_array_equal(store.read("temp_2m", h), values[i])
                for index in (0, 1, compressed.BLOCK - 1, compressed.BLOCK, n - 1):
                    np.testing.assert_array_equal(
                        store.series("temp_2m", hours, index), values[:, index]
                    )
                with self.assertRaises(ValueError):
                    store.read("temp_2m", 1)
            with self.assertRaises(ValueError):
                store.write("temp_2m", 2, values[0])
            for index in (-1, n):
                with self.assertRaises(ValueError):
                    store.series("temp_2m", hours, index)
            with self.assertRaises(ValueError):
                store.path("../temp_2m")
            path = store.path("temp_2m")
            packed = bytearray(path.read_bytes())
            packed[-1] ^= 1
            path.write_bytes(packed)
            with self.assertRaises(ValueError):
                store.read("temp_2m", 60)
            path.write_bytes(packed[:-3])
            with self.assertRaises(ValueError):
                store.verify("temp_2m", hours)


class NationalTests(unittest.TestCase):
    @unittest.skipUnless(extended_grid.MANIFEST.exists(), "Requires prepared continental terrain")
    def test_continental_domain_preserves_domestic_geography_and_crosses_borders(self) -> None:
        g = extended_grid
        self.assertNotEqual(g.DEFINITION, national_grid.DEFINITION)
        self.assertEqual(g.SPACING, 3000)
        self.assertEqual(g.BOUNDS, {"north": 58, "west": -145, "south": 15, "east": -50})
        self.assertEqual(len(g.verify()), 64)
        for a, b in zip(g.grid(), national_grid.grid(), strict=True):
            np.testing.assert_array_equal(a[g.INNER], b)
        keep = national_grid.mask()
        np.testing.assert_array_equal(g.terrain()[g.INNER][keep], national_grid.terrain()[keep])
        self.assertTrue((g.domestic_cells() >= 0).all())
        for lat, lon in ((43.65, -79.38), (49.3, -123.12), (25.7, -100.3), (28, -86.5),
                         (45, -126), (38, -70), (44, -86.7), (49.1, -97)):
            i = g.cell_index(lat, lon)
            self.assertIsNotNone(i)
            self.assertTrue(g.zone(i))
            x, y = g.centers()
            self.assertEqual(i, g.cell_index(y[i], x[i]))
        for lat, lon in ((19, -97), (55, -100), (38, -145), (25, -60)):
            self.assertIsNone(g.cell_index(lat, lon))

    def test_extended_radar_uses_the_same_domestic_coverage_gate(self) -> None:
        from pipeline.plains import sensors
        from pipeline.plains.motion import Scene

        sample = np.array([np.nan, 1, 2, np.nan, 0, np.nan])
        with (
            patch.object(sensors, "EXTENDED", True),
            patch.object(extended_grid, "domestic_cells", return_value=np.array([1, 2, 3, 4])),
        ):
            ratio = sensors.domestic_coverage(sample)
        self.assertEqual(ratio, 0.75)
        scene = Scene(sample, sample, {"coverage": 0.5, "domestic_coverage": ratio})
        self.assertTrue(scene.radar_ready)
        self.assertFalse(Scene(sample, sample, {"coverage": 0.5}).radar_ready)

    def test_coverage_groups_include_all_states_exactly_once(self) -> None:
        areas = " ".join(REGIONS).split()
        self.assertCountEqual(areas, LOWER_48)
        self.assertTrue("DC" in areas and "AK" not in areas and "HI" not in areas)
        self.assertEqual(len(set(areas)), 49)
        self.assertEqual(national_grid.SPACING, 3000)

    @unittest.skipUnless(
        national_grid.MASK_FILE.is_file(), "Requires prepared national geography"
    )
    def test_coverage_matches_web_and_native_cells(self) -> None:
        for lat, lon in [
            (47.61, -122.33),
            (40.71, -74.01),
            (38.90, -77.04),
            (25.76, -80.19),
            (32.72, -117.16),
            (41.26, -95.94),
            (39.73, -104.99),
        ]:
            idx = national_grid.cell_index(lat, lon)
            self.assertIsNotNone(idx)
            x, y = national_grid.centers()
            self.assertEqual(
                idx, national_grid.cell_index(float(y[idx]), float(x[idx]))
            )
        for lat, lon in [
            (21.3, -157.8),
            (58.3, -134.4),
            (43.65, -79.38),
            (32.5, -117.0),
            (35, -45),
            (np.nan, -90),
        ]:
            self.assertIsNone(national_grid.cell_index(lat, lon))

    def test_hourly_budget_leaves_time_for_cleanup(self) -> None:
        t = datetime(2026, 4, 5, 23, 16, tzinfo=UTC)
        next_collection = t + timedelta(hours=1)
        cleanup = timedelta(minutes=2, seconds=service.HEARTBEAT)
        with patch.object(service, "NATIONAL", True):
            self.assertIsNone(service.slot(t.replace(minute=15)))
            # The 84-hour run can finish across midnight. Late attempts get
            # only the remaining time before cleanup for the next collection.
            for minute, second, slot in ((16, 0, 16), (29, 0, 29), (43, 0, 43), (51, 59, 43)):
                with self.subTest(minute=minute, second=second):
                    start = t.replace(minute=minute, second=second)
                    self.assertEqual(service.slot(start), ("2026040523", slot))
                    budget = timedelta(seconds=service.budget(start))
                    if slot == 16:
                        self.assertEqual(budget, timedelta(minutes=57))
                    else:
                        self.assertEqual(start + budget + cleanup, next_collection)
            self.assertIsNone(service.slot(t.replace(minute=52)))

    def test_supervisor_heartbeat_and_deadline(self) -> None:
        calls = []
        with (
            patch.object(service, "HEARTBEAT", 0.04),
            self.assertRaises(subprocess.TimeoutExpired),
        ):
            service.supervise(
                [sys.executable, "-c", "import time;time.sleep(30)"],
                0.25,
                lambda: calls.append(True),
            )
        self.assertTrue(calls)
        with self.assertRaises(subprocess.CalledProcessError):
            service.supervise(
                [sys.executable, "-c", "raise SystemExit(2)"], 5, lambda: None
            )
