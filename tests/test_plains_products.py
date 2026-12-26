"""Independent numeric and data-availability checks for FART comparison maps."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from pipeline.plains.columns import PRESSURES
from pipeline.plains.comparison import AdjacentHours, calculate, indices
from pipeline.plains.grids import pack, unpack
from pipeline.plains.kinematics import (
    EARTH_ROTATION,
    FEET,
    KNOT,
    MAJOR,
    Geometry,
    boundary_height,
)
from pipeline.plains.products import (
    COMPARISONS,
    HOURLY_COMPARISONS,
    PARAMETERS,
    SHADED,
    WINDS,
    Hour,
    first_hour,
)
from pipeline.weather_indices import heat_index, wind_chill


class HourTests(unittest.TestCase):
    def test_omega_is_shared_with_extended_echo_generation(self) -> None:
        base = {
            name: np.ones(2, np.float32)
            for name in ("temp_2m", "dewpoint_2m", "wind_speed", "rh_2m",
                         "max_temp_1h", "min_temp_1h", "max_wind", "pbl_height")
        }
        ground = np.zeros((2, 6), np.float32)
        upper = np.ones((2, 8, 5), np.float32)
        omega = np.array([-0.12, np.nan], np.float32)
        with patch("pipeline.plains.comparison.geometry") as geometry, patch(
            "pipeline.plains.comparison.indices", side_effect=lambda fields, keys: dict.fromkeys(keys)
        ):
            motion = geometry.return_value.pressure_motion
            motion.return_value = omega.copy()
            frame = Hour(dict(base, omega_700mb=omega), {}, previous_pressure=ground[:, 0])
            calculate(17, frame, ground, upper)
            motion.assert_not_called()
            self.assertIs(frame.fields["omega_700mb"], omega)
            earlier = Hour(base.copy(), {}, previous_pressure=ground[:, 0])
            calculate(12, earlier, ground, upper)
            motion.assert_called_once()
            np.testing.assert_array_equal(earlier.fields["omega_700mb"], omega)

    def test_products(self) -> None:
        self.assertEqual(len(set(PARAMETERS)), len(PARAMETERS))
        self.assertTrue({"omega_700mb", "dewpoint_850mb", "vort_500mb"} <= SHADED)
        self.assertIn("max_wind", WINDS)
        for key in COMPARISONS:
            self.assertEqual(first_hour(key), int(key in HOURLY_COMPARISONS))
        for key, top in (
            ("msi", 910.5),
            ("scp", 342.3),
            ("pbl_height", 27000),
            ("vort_500mb", 45.5),
        ):
            data = np.array([0.0, np.nan, top], np.float32)
            np.testing.assert_allclose(
                unpack(key, pack(key, data)), data, equal_nan=True
            )

    def test_extrema_use_only_adjacent_endpoints_and_corresponding_direction(
        self,
    ) -> None:
        def frame(t: list[int], speed: list[int], direction: list[int]) -> Hour:
            return Hour(
                {"temp_2m": np.array(t), "wind_speed": np.array(speed)},
                {"wind_speed": np.array(direction)},
            )

        a = AdjacentHours()
        ground = np.array([[932], [990]])
        initial = frame([22, 39], [1, 12], [77, 115])
        a.attach(0, initial, ground)
        self.assertIsNone(initial.previous_pressure)
        self.assertFalse(set(HOURLY_COMPARISONS).intersection(initial.fields))
        initial.fields["temp_2m"][:] = 300
        ground[:] -= 2
        row = frame([20, 40], [10, 7], [120, 80])
        a.attach(1, row, ground)
        np.testing.assert_array_equal(row.previous_pressure, [932, 990])
        np.testing.assert_array_equal(row.fields["max_temp_1h"], [22, 40])
        np.testing.assert_array_equal(row.fields["min_temp_1h"], [20, 39])
        np.testing.assert_array_equal(row.fields["max_wind"], [10, 12])
        np.testing.assert_array_equal(row.directions["max_wind"], [120, 115])
        second = frame([19, 41], [10, 9], [140, 40])
        a.attach(2, second, ground)
        np.testing.assert_array_equal(second.fields["max_wind"], [10, 9])
        np.testing.assert_array_equal(second.directions["max_wind"], [140, 40])
        np.testing.assert_array_equal(second.fields["max_temp_1h"], [20, 41])
        with self.assertRaises(ValueError):
            a.attach(4, row, ground)

    def test_thermal_limits_and_native_index_units(self) -> None:
        chill = wind_chill(np.array([30.0, 51.0, 45.0]), np.array([10.0, 11.0, 3.0]))
        self.assertAlmostEqual(chill[0], 21.25, places=1)
        self.assertTrue(np.isnan(chill[1:]).all())
        heat = heat_index(np.array([90.0, 60.0]), np.array([70.0, 45.0]))
        self.assertAlmostEqual(heat[0], 105.92, places=1)
        self.assertTrue(np.isnan(heat[1]))
        f = dict(
            cape=1500,
            cin=-50,
            srh_01km=150,
            shear_06km=40,
            srh_03km=100,
            omega_700mb=-11,
            wind_250mb=130,
        )
        fields = {k: np.array([v], np.float32) for k, v in f.items()}
        current = indices(fields, {"stp", "scp", "ascent"})
        self.assertAlmostEqual(float(current["stp"][0]), 1)
        self.assertAlmostEqual(float(current["scp"][0]), 3)
        self.assertAlmostEqual(float(current["ascent"][0]), 1.2)
        self.assertEqual(fields.keys(), f.keys())
        with self.assertRaisesRegex(ValueError, "Missing inputs"):
            indices(fields, {"cti"})


class VerticalTests(unittest.TestCase):
    def test_bulk_richardson_first_above_ground_crossing(self) -> None:
        ground = np.array([[950, 19, 13, 3, 2, 500]] * 3, np.float32)
        x = np.zeros((len(ground), len(PRESSURES), 5), np.float32)
        x[:, :, 4] = 500 + (950 - PRESSURES) * 9
        x[:, :, :2] = [25, 12]
        x[:, :, 2] = 20
        x[1, PRESSURES >= 950, :2] = [50, 20]
        x[2, :, 2] = 1e5
        h = boundary_height(ground, x)
        self.assertTrue(0 < h[0] < 225 * FEET)
        self.assertEqual(h[0], h[1])
        self.assertTrue(np.isnan(h[2]))

    def setUp(self) -> None:
        row, col = np.mgrid[-24:25, -24:25].astype(float)
        # Rotated axes test both off-diagonal terms of the grid Jacobian.
        lon = -99 + 0.025 * (0.6 * col + 0.8 * row)
        lat = 0.025 * (0.8 * col - 0.6 * row)
        self.x = MAJOR * np.deg2rad(lon + 99)
        self.geom = Geometry.from_centers(lon, lat, np.ones_like(lat, bool))
        self.mid = lon.size // 2
        self.zeros = np.zeros(lon.size, np.float32)
        self.lat = lat

    def test_vorticity_units_direction_and_missing_cells(self) -> None:
        u = self.zeros.copy()
        u[20] = np.nan
        vort = self.geom.absolute_vorticity(u, self.zeros)
        expected = 2 * EARTH_ROTATION * np.sin(np.deg2rad(self.lat)).ravel() * 1e5
        expected[20] = np.nan
        np.testing.assert_allclose(vort, expected, atol=1e-5, equal_nan=True)
        north = self.x.ravel() * 2.3e-4
        vort = self.geom.absolute_vorticity(self.zeros, north)
        self.assertAlmostEqual(float(vort[self.mid]), 23.0, places=3)

    def test_pressure_velocity_sign_terrain_and_units(self) -> None:
        g = np.zeros((len(self.zeros), 6), np.float32)
        a = np.zeros((len(g), 8, 5), np.float32)
        g[:, 0] = 1000
        g[0, 0] = 660
        old = g[:, 0] + 3.6
        result = self.geom.pressure_motion(g, a, old)
        self.assertTrue(np.isnan(result[0]))
        np.testing.assert_allclose(result[1:], -0.1, atol=1.0e-5)
        g[:, 3] = self.x.ravel() * -4e-5 / KNOT
        a[:, :, 2] = g[:, 3, None]
        result = self.geom.pressure_motion(g, a, g[:, 0])
        self.assertAlmostEqual(float(result[self.mid]), -1.2, places=3)
        # Pressure thickness is 100 hPa here. Underground winds have no influence.
        g[:, 0] = 800
        a[:, :2, 2] = 400
        result = self.geom.pressure_motion(g, a, g[:, 0])
        self.assertAlmostEqual(float(result[self.mid]), -0.4, places=3)


class CloudTrainingTests(unittest.TestCase):
    def test_selected_checkpoint_preserves_version_counters(self) -> None:
        import torch
        from pipeline.plains import train_cloud

        rng = np.random.default_rng(0)
        rows = rng.standard_normal((50, 22)).astype(np.float32)
        with patch.object(
            train_cloud, "training_device", return_value=torch.device("cpu")
        ):
            best, step = train_cloud.optimize(rows, rows, 1, 101)
        self.assertEqual(step, 1)
        for tensor in best.state_dict().values():
            self.assertFalse(torch.is_inference(tensor))
        with torch.inference_mode():
            self.assertTrue(torch.isfinite(best(torch.from_numpy(rows[:, :-2]))).all())
