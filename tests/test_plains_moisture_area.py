"""Domain registration, upstream steering and matched cloud controls."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains import moisture_area as area
from pipeline.plains.moisture_echo import (
    AREA_MODES,
    CORE_FIELDS,
    INPUT_NAMES,
    LIFT_FIELDS,
    NO_WATER,
    WATER_FIELDS,
    Calibration,
    names,
    restrict,
)
from pipeline.plains.moisture_lift import FORCING
from scripts.fart_moisture.learn import Matrix
from tests.test_plains_moisture import profiles


class SpatialTests(unittest.TestCase):
    def test_training_and_inference_use_the_same_transport_state(self) -> None:
        data = np.concatenate(
            [
                np.full((2, len(field)), value, dtype="f")
                for value, field in enumerate(
                    (
                        CORE_FIELDS,
                        WATER_FIELDS,
                        WATER_FIELDS,
                        LIFT_FIELDS,
                        area.FIELDS,
                        area.FIELDS,
                        WATER_FIELDS,
                        area.FIELDS,
                    ),
                    start=1,
                )
            ],
            axis=1,
        )
        src = Matrix(
            data,
            np.empty((2, 8)),
            np.ones(2),
            np.zeros(2),
            np.zeros(2),
            {"thermal": True},
        )
        sel = np.array([True, False])
        for mode, water, around in [
            ("area_isolated", 3, 6),
            ("area_coupled", 2, 5),
            ("area_thermal", 7, 8),
        ]:
            x = src.features(mode, sel)
            self.assertEqual(x.shape, (1, len(names(mode))))
            for label, value in [
                ("temp", 1),
                ("cloud", water),
                ("dew_850", 4),
                ("neighborhood_fall", around),
            ]:
                self.assertEqual(x[0, names(mode).index(label)], value)
        src.report["thermal"] = False
        with self.assertRaises(ValueError):
            src.features("parcel", sel)

    def setUp(self) -> None:
        self.active = np.ones((51, 51), bool)
        self.raw = profiles(*self.active.shape, u=10.0)
        self.metric = np.broadcast_to(
            np.array([1.0, 0.0, 0.0, -1.0], dtype="f") / 15000, (*self.active.shape, 4)
        )
        self.water = np.full((*self.active.shape, len(area.ALL)), 0.5, dtype="f")

    def result(self, key: str) -> np.ndarray:
        return area.diagnose(self.raw, self.metric, self.active, self.water)[
            ..., area.FIELDS.index(key)
        ]

    def test_westerly_uses_western_air_with_bounded_displacement(self) -> None:
        x, y = area.steer(self.raw, self.metric, self.active)
        self.assertAlmostEqual(float(25 - x[25, 25]), 2.4 / np.hypot(1, 0.6), places=5)
        self.assertEqual(y[25, 25], 25)
        self.raw[..., 18:20] = 300.0
        x, y = area.steer(self.raw, self.metric, self.active)
        self.assertLess(x[25, 25], 25)
        self.assertGreater(y[25, 25], 25)
        self.assertLess(np.hypot(x[25, 25] - 25, y[25, 25] - 25), 4.0)

    def test_cold_side_displacement_tracks_wind_direction(self) -> None:
        self.water[..., area.ALL.index("mid_rh_3h")] = np.arange(51) / 50.0
        value = self.result("upstream_mid")[25, 25]
        self.raw[..., 18] *= -1.0
        opposite = self.result("upstream_mid")[25, 25]
        self.assertLess(value, 0.47)
        self.assertGreater(opposite, 0.53)
        self.assertAlmostEqual(float(opposite + value), 1.0, places=5)

    def test_uses_only_valid_air(self) -> None:
        self.raw[..., 0] = 680
        self.raw[..., 18:20] = np.nan
        x, y = area.steer(self.raw, self.metric, self.active)
        self.assertLess(x[25, 25], 24)
        self.assertEqual(y[25, 25], 25)
        self.raw[..., 5] = 6200
        x, y = area.steer(self.raw, self.metric, self.active)
        self.assertEqual(x[25, 25], 25)
        self.assertEqual(y[25, 25], 25)

    def test_holes_and_partial_coasts_are_renormalized(self) -> None:
        self.active[:, :10] = False
        self.active[24:26, 24:26] = False
        self.water[~self.active] = np.nan
        for name in ("upstream_low", "neighborhood_mid", "upstream_deep"):
            z = self.result(name)
            self.assertEqual(np.count_nonzero(z[~self.active]), 0)
            np.testing.assert_allclose(z[self.active], 0.5, atol=1e-6)

    def test_tile_matches_larger_domain_inside_halo(self) -> None:
        rng = np.random.default_rng(312)
        mask = np.ones((77, 77), bool)
        data = rng.random((*mask.shape, len(area.ALL)), dtype=np.float32)
        air = profiles(*mask.shape, u=49.0)
        m = np.broadcast_to(self.metric[0, 0], (*mask.shape, 4))
        all_values = area.diagnose(air, m, mask, data)
        crop = np.s_[13:-13, 13:-13]
        part = area.diagnose(air[crop], m[crop], mask[crop], data[crop])
        np.testing.assert_allclose(all_values[crop][crop], part[crop], atol=5e-6)

    def test_same_atmosphere_and_independent_switches(self) -> None:
        common = np.arange(len(names("area_coupled")), dtype="f") + 1
        for mode in AREA_MODES:
            result = restrict(common.copy(), mode)
            for i, name in enumerate(names(mode)):
                skip = mode in NO_WATER and (
                    len(CORE_FIELDS) <= i < len(INPUT_NAMES)
                    or name in area.PRECIP_FIELDS
                )
                skip |= (
                    mode
                    in ("area_profiles", "area_fixed", "area_moving", "area_parcel")
                    and name in FORCING
                )
                self.assertEqual(result[i], 0 if skip else common[i], (mode, name))

    def test_saved_calibration_cannot_change_control(self) -> None:
        mode = "area_profiles"
        n = len(names(mode))
        a, b = np.zeros(n, "f"), np.ones(n, "f")
        layers = [np.ones(d, "f") * 0.1 for d in ((n, 3), 3, (3, 3), 3, (3, 8), 8)]
        net = Calibration(mode, a, b, [layers])
        x = np.random.default_rng(9).random((32, n), dtype=np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "example.npz"
            net.save(dest)
            copy = Calibration.load(dest, mode)
            with self.assertRaises(ValueError):
                Calibration.load(dest, "area_coupled")
        y = net.predict(x)
        x[:, -len(area.PRECIP_FIELDS) :] = 999.0
        np.testing.assert_array_equal(y, copy.predict(x))

    def test_simple_control_has_no_cloud_or_forcing_diagnostics(self) -> None:
        for mode in ("weather", "soundings"):
            columns = names(mode)
            x = restrict(np.ones((3, len(columns)), dtype="f"), mode)
            active = {k for k, flag in zip(columns, x[0], strict=True) if flag}
            self.assertIn("omega700", active)
            self.assertEqual("dew_change_700" in active, mode == "soundings")
            self.assertTrue(
                active.isdisjoint(("pw", "lift", "low_rh", "fall", "lift_3h", *FORCING))
            )
