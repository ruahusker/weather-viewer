"""The Pacific extension cannot change measured echoes or inland points."""

import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pipeline.plains import echo_pacific as pacific
from pipeline.plains.publish import attach_pacific
from scripts.check_fart_release import digest, verify_echo_sources


class PacificEchoTests(unittest.TestCase):
    def test_publisher_keeps_observation_metadata_separate_from_radar_mask(self) -> None:
        predictor = SimpleNamespace(clouds=object())
        radar = SimpleNamespace(
            y=np.array([0, 0, 1]),
            x=np.array([1, 3, 2]),
            launch=np.array([[-32, np.nan], [np.nan, np.nan], [np.nan, 25.0]]),
        )
        system = SimpleNamespace(open=predictor, radar=radar)
        wide, strip = np.ones((2, 2, 2, 4)), np.ones((2, 2, 2, 1))
        with (
            patch.object(pacific.grid, "mask", return_value=np.ones((2, 4), bool)),
            patch.object(pacific, "Offshore") as adapter,
        ):
            adapter.return_value.recovered = {}
            counts = attach_pacific(system, strip, wide)
            self.assertIs(system.open, adapter.return_value)
            self.assertIs(system.radar, radar)
            np.testing.assert_array_equal(
                adapter.call_args.args[-1], [[False, True, False, False], [False, False, True, False]]
            )
            system.open.recovered["1"] = 3
            self.assertEqual(counts, {"1": 3})

    def test_missing_observations_preserve_the_ordinary_forecast(self) -> None:
        data = np.ones(1)
        for gap in ("strip", "full_disk", "radar", "clouds"):
            predictor = SimpleNamespace(clouds=None if gap == "clouds" else object())
            system = SimpleNamespace(open=predictor, radar=None if gap == "radar" else object())
            counts = attach_pacific(
                system, None if gap == "strip" else data, None if gap == "full_disk" else data
            )
            self.assertEqual(counts, {})
            self.assertIs(system.open, predictor)

    def test_snapshot_must_match_the_validated_cloud_source(self) -> None:
        with TemporaryDirectory() as work:
            snapshot = Path(work)
            path = Path("plains/echo_domain.py")
            (snapshot / path).parent.mkdir()
            (snapshot / path).write_text("original")
            pins = {"echo_domain": digest(snapshot / path)}
            report = {"selection": {"dependencies": pins}}
            verify_echo_sources(snapshot, {path}, report)
            with self.assertRaisesRegex(ValueError, "omitted"):
                verify_echo_sources(snapshot, set(), report)
            (snapshot / path).write_text("changed")
            with self.assertRaisesRegex(ValueError, "echo_domain"):
                verify_echo_sources(snapshot, {path}, report)

    def test_supplement_requires_original_order_and_preissue_scans(self) -> None:
        issue = datetime(2026, 1, 1, tzinfo=UTC)
        files, ends = [], []
        for lag in (22, 2):
            end = issue - timedelta(minutes=lag)
            start = end - timedelta(minutes=9)
            for band in ("13", "09"):
                files.append(
                    f"OR_ABI-L2-CMIPF-M6C{band}_G19_"
                    f"s{start:%Y%j%H%M%S}0_e{end:%Y%j%H%M%S}0_c{end:%Y%j%H%M%S}9.nc"
                )
                ends.append(end.isoformat())
        late = files[-1].split("_c")[0] + f"_c{issue:%Y%j%H%M%S}1.nc"
        with patch.object(pacific.disk, "fetch") as fetch, self.assertLogs(pacific.LOG):
            for bad in (files[::-1], files[:3], [*files[:3], late]):
                scan = {"files": bad, "ends": ends}
                self.assertIsNone(pacific.collect_strip(issue, scan))
                self.assertNotIn("pacific_columns", scan)
            fetch.assert_not_called()
            fetch.side_effect = TimeoutError("server unavailable")
            scan = {"files": files, "ends": ends}
            self.assertIsNone(pacific.collect_strip(issue, scan))
            self.assertEqual(scan, {"files": files, "ends": ends})
            fetch.assert_called_once()

    def test_water_tapers_away_from_coast_and_clear_radar_gates(self) -> None:
        land = np.zeros((24, 160), bool)
        land[:, :8] = True
        observed = np.zeros_like(land)
        observed[:, 78:82] = True
        weight = pacific.offshore_weight(land, observed)
        np.testing.assert_array_equal(weight[land | observed], 0)
        np.testing.assert_array_equal(weight[:, 120:], 1)
        self.assertTrue(0 < weight[1, 8] < weight[1, 20] < 1)
        self.assertTrue(1 > weight[1, 67] > weight[1, 77] > 0)
        with self.assertRaises(ValueError):
            pacific.offshore_weight(land[:-1], observed)

    def test_strip_matches_native_grid(self) -> None:
        self.assertEqual(pacific.EXTRA % 4, 0)
        x, y = pacific.strip_coordinates()
        self.assertEqual(x.shape, (pacific.HEIGHT, pacific.EXTRA))
        east, north = pacific.grid.transform().transform(x[100, -1], y[100, -1])
        self.assertAlmostEqual(
            east, pacific.grid.LEFT - (pacific.PAD + 0.5) * pacific.grid.SPACING, places=4,
        )
        self.assertAlmostEqual(
            north, pacific.grid.TOP - (100 - pacific.PAD + 0.5) * pacific.grid.SPACING, places=4,
        )

    def test_unchanged_interior_and_missing_inputs(self) -> None:
        tile = np.zeros((pacific.HEIGHT, pacific.EXTRA + pacific.OVERLAP, 16), "f")
        old = np.zeros((8, 16), "f")
        old[1] = 0.25
        old[2] = 1
        pts = np.array([
            [-3, 80], [1, 80], [2, 80], [36, 80], [-999, 80],
            [-3, -200], [-3, 2800], [10, 110],
        ], "f")
        np.testing.assert_array_equal(pacific.sample(old, pts, tile), old)
        tile[80, :, :] = 1
        tile[80, pacific.EXTRA - 3, 0] = -2
        result = pacific.sample(old, pts, tile)
        np.testing.assert_array_equal(result[1:3], 1)
        self.assertEqual(result[0, 0], -2)
        self.assertEqual(result[0, -1], 1)
        np.testing.assert_array_equal(result[3:], old[3:])
        self.assertEqual(old[0, 0], 0)
        self.assertEqual(old[1, -1], 0.25)

    def test_support_never_doubled_and_continuous_taper(self) -> None:
        tile = np.zeros((pacific.HEIGHT, pacific.EXTRA + pacific.OVERLAP, 16), "f")
        tile[50, :, :] = 0.75
        pts = np.array([[30, 50], [33, 50], [36, 50]], "f")
        old = np.full((3, 16), 0.5, "f")
        values = pacific.sample(old, pts, tile)
        np.testing.assert_allclose(values[:, -1], [0.875, 0.6875, 0.5])
        with self.assertRaises(ValueError):
            pacific.sample(old, pts[:1], tile)
        with self.assertRaises(ValueError):
            pacific.Pacific(tile, old)
