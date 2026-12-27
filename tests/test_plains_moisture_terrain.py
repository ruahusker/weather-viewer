"""Check terrain grid registration, historical taper, split and scoring boundaries."""

import unittest
from unittest.mock import patch

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.train_terrain_physics_v2b import taper_weight
from scripts.fart_moisture import terrain_fit, terrain_static, terrain_trials
from scripts.fart_moisture.surface_scores import records
from scripts.fart_moisture.terrain_score import summary


class TerrainTest(unittest.TestCase):
    def test_inland_depression_is_not_an_ocean(self) -> None:
        z = np.ones((13, 9))
        z[0:5, :2] = -1
        z[4, 2:5] = -1
        z[5, 5] = -40
        z[7, 4] = -11
        mask = terrain_static.open_sea(z)
        self.assertEqual(int(mask.sum()), 13)
        self.assertTrue(mask[4, 4])
        self.assertFalse(mask[5, 5])
        self.assertFalse(mask[7, 4])
        with self.assertRaises(ValueError):
            terrain_static.open_sea(z * np.nan)

    def test_cells_use_the_extended_origin_and_reject_missing_data(self) -> None:
        rows = np.asarray([107, 501, 872])
        cols = np.asarray([362, 722, 1337])
        lon, lat = grid.transform(True).transform(
            grid.LEFT + grid.SPACING * (cols + 0.5),
            grid.TOP - grid.SPACING * (rows + 0.5),
        )
        mask = np.zeros((grid.HEIGHT, grid.WIDTH), bool)
        mask[rows, cols] = True
        with patch.object(grid, "mask", return_value=mask):
            i, j = terrain_static.coordinates(lon.astype("f"), lat.astype("f"))
            np.testing.assert_array_equal(i, rows)
            np.testing.assert_array_equal(j, cols)
            self.assertFalse(mask[i - grid.Y0, j - grid.X0].any())
            mask[rows[1], cols[1]] = False
            with self.assertRaises(ValueError):
                terrain_static.coordinates(lon, lat)
            with self.assertRaises(ValueError):
                terrain_static.coordinates(lon, lat[:-1])

    def test_taper_weakens_far_from_airports(self) -> None:
        t = taper_weight(np.asarray([0, 25, 45, 55, 65, 85]), 45, 10)
        np.testing.assert_array_equal(t[:3], 1.0)
        self.assertAlmostEqual(float(t[3]), float(np.exp(-1.0)), 6)
        self.assertTrue((np.diff(t[2:]) < 0).all())
        self.assertLess(t[-1], 0.0001)

    def test_select_can_decline_an_adverse_correction(self) -> None:
        x = np.ones((80, 14), "f")
        y = np.ones(80, "f")
        d = np.arange(80, dtype="f")
        best, coef = terrain_fit.select((x, y, y, d), (x, -y, y, d))
        self.assertEqual(best["strength"], 0)
        np.testing.assert_array_equal(coef, np.zeros(14))

    def test_all_forecasts_begin_and_end_in_the_reserved_period(self) -> None:
        t = terrain_trials.calendar()
        self.assertEqual(len(t), 682)
        self.assertEqual(len(np.unique(t)), len(t))
        self.assertEqual(np.unique(t % 24).size, 24)
        for a in (t, t + max(terrain_trials.LEADS)):
            np.testing.assert_array_equal(
                a.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970,
                2026,
            )

    def test_missing_observations_and_small_sensor_groups(self) -> None:
        truth = np.array([[20.0, np.nan], [54.0, 32.0], [81.0, 68.0]])
        pred = np.nan_to_num(truth[..., None]) + [3.0, -2.0, 0.25]
        block = records(np.array([0, 169, 337]), draws=100)
        s = summary(pred, truth, block)
        self.assertEqual((s["n"], s["sites"]), (5, 2))
        self.assertEqual(s["gain"], [2.75, 1.75])
        self.assertEqual(s["better_sites"], 2)
        self.assertEqual(summary(pred, truth, block, np.array([True, False]))["n"], 3)
        pred[1, :, 1] = np.nan
        with self.assertRaises(ValueError):
            summary(pred, truth, block)
