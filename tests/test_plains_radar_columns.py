"""FART radar geometry, vertical integrals, motion limits and station coverage."""

import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import numpy as np

from pipeline.plains import echo_phase, ground, radar_columns, volume
from pipeline.plains.grids import pack, unpack
from pipeline.plains.products import RADAR_PRODUCTS, SENSORS


class Columns(unittest.TestCase):
    def test_beam_geometry_and_azimuth_gaps(self) -> None:
        distance, z = volume.beam(np.array([0, 100000]), np.array([0.5, 0.5]), 240)
        self.assertEqual(z[0], 240)
        self.assertAlmostEqual(z[1], 1701.4, delta=1)
        self.assertGreater(distance[1], 100000)
        rows, good = volume.rays(
            np.array([269, 359.9, 94, 33]), np.array([0.2, 269, 135])
        )
        np.testing.assert_array_equal(rows[:2], [1, 0])
        np.testing.assert_array_equal(good, [True, True, False])

    def test_accepted_volume_is_unique_and_cannot_see_future(self) -> None:
        end = datetime(2026, 7, 1, tzinfo=UTC)
        received = volume.Volumes(end)
        with patch.object(volume, "sample", return_value=object()) as sample:
            for a, b in (
                (-600, 1),
                (-1201, -360),
                (-440, -70),
                (-610, -50),
                (-860, -200),
            ):
                received.collect(
                    "KABC",
                    None,
                    {
                        "start": (end + timedelta(seconds=a)).isoformat(),
                        "end": (end + timedelta(seconds=b)).isoformat(),
                        "lat": 39,
                        "lon": -95,
                        "z": 370,
                    },
                )
            sample.assert_called_once()
            self.assertEqual(list(received.sites), ["KABC"])

    def test_vertical_sampling_and_overshoot(self) -> None:
        data = np.array(
            [[40, -32, 60, 10], [20, -32, 60, np.nan], [10, -32, 60, np.nan]],
            np.float32,
        )
        z = np.array(
            [
                [500, 750, 2100, 2400],
                [1500, 2200, 4200, 3100],
                [4500, 5000, 6300, 5600],
            ],
            np.float32,
        )
        tower = volume.SweepStack(np.arange(4), np.full(4, 40000), z, data, {})
        result = radar_columns.metrics(
            tower, np.zeros(4), np.full(4, 1900), np.full(4, 3900)
        )
        self.assertEqual(result["reflectivity"][0], 40)
        self.assertAlmostEqual(result["refl_1km"][0], 10 * np.log10(5050), places=4)
        self.assertAlmostEqual(result["echo_tops"][0], 2100 / 0.3048, places=2)
        self.assertEqual(result["hail"][0], 0)
        self.assertEqual(result["refl_1km"][1], -32)
        for key in ("vil", "echo_tops", "hail"):
            self.assertEqual(result[key][1], 0)
            self.assertGreater(result[key][2], 0)
        self.assertTrue(np.isnan(result["refl_1km"][2]))
        self.assertTrue(all(np.isnan(field[3]) for field in result.values()))
        self.assertAlmostEqual(result["vil"][2], 3.44e-6 * 10**3.2 * 4200, places=4)
        self.assertEqual(set(result), set(RADAR_PRODUCTS) - {"precip_type"})

    def test_melting_levels_ignore_underground_and_include_warm_nose(self) -> None:
        surface = np.zeros((2, 6), np.float32)
        surface[:, 1] = [-4, -8]
        surface[:, 5] = 800
        upper = np.zeros((2, 4, 5), np.float32)
        upper[:, :, 4] = [500, 1200, 2200, 4200]
        upper[0, :, 0] = [20, 4, -4, -36]
        upper[1, :, 0] = [20, -10, -20, -30]
        freezing, cold = radar_columns.melting_levels(surface, upper)
        np.testing.assert_allclose(freezing, [1700, 800])
        np.testing.assert_allclose(cold, [3200, 2200])

    def test_high_tops_round_trip_and_transient_availability(self) -> None:
        tops = np.array([0, 20000, 57521, 82123, np.nan])
        stored = unpack("echo_tops", pack("echo_tops", tops))
        np.testing.assert_allclose(tops, stored, atol=5)
        self.assertTrue(set(RADAR_PRODUCTS) <= set(SENSORS))
        self.assertEqual(radar_columns.RadarColumns({}, {}).fields(4, None), {})

    def test_wet_bulb_triangle_splits(self) -> None:
        wet = np.array([[-2, 2, -2], [2, -2, -4], [-5, -4, -3]], np.float32)
        z = np.broadcast_to(np.array([0, 1000, 2000], np.float32), wet.shape)
        melt, refreeze, elevated = echo_phase.energy(wet, z, np.array([2, 2, 2]))
        unit = 500 * echo_phase.GRAVITY / echo_phase.K
        np.testing.assert_allclose(melt, [2 * unit, unit, 0], rtol=1e-6)
        np.testing.assert_allclose(refreeze, [unit, 0, 0], rtol=1e-6)
        np.testing.assert_allclose(elevated, [2 * unit, 0, 0], rtol=1e-6)

    def test_hydrometeors_and_ambiguous_mix(self) -> None:
        types = echo_phase.dominant(
            np.array([5, -2, -6, -2, -1]),
            np.array([0, 1, 1, 0, 0.5]),
            np.array([0, 0, 80, 0, 0]),
            np.array([0, 0, 300, 0, 0]),
            np.array([0, 0, 80, 0, 0]),
        )
        np.testing.assert_array_equal(types, [0, 1, 2, 3, -1])
        fraction = echo_phase.ice_fraction(np.array([-22, -15, -10, -6, 0]))
        self.assertTrue(0 < fraction[2] < 1)
        np.testing.assert_array_equal(fraction[[0, 1, 3, 4]], [1, 1, 0, 0])

    def test_ground_coverage_respects_domain(self) -> None:
        with patch.object(ground, "NATIONAL", True):
            self.assertTrue(
                ground.sufficient({**dict.fromkeys(range(40), 10), "DC": 0})
            )
            self.assertFalse(ground.sufficient({"IA": 1000}))
            self.assertFalse(ground.sufficient(dict.fromkeys(range(40), 3)))
        with patch.object(ground, "NATIONAL", False):
            self.assertTrue(ground.sufficient(dict.fromkeys(range(4), 45)))
            self.assertFalse(
                ground.sufficient({"KS": 100, "IA": 20, "NE": 90, "MO": 60})
            )
