"""Manufactured winds, fronts and forecast-history isolation."""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.plains.kinematics import KNOT
from pipeline.plains.moisture_echo import (
    CORE_FIELDS,
    INPUT_NAMES,
    PROFILE_MODES,
    names,
    restrict,
)
from pipeline.plains.moisture_lift import FEATURES, POINT, TIMESTEP, diagnose
from tests.test_plains_moisture import geometry, profiles


class LiftTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mask = np.ones((37, 39), bool)
        self.geo = geometry(self.mask)
        self.base = profiles(*self.mask.shape)
        self.x = np.arange(39)[None, :, None] - 19

    def field(self, a: np.ndarray, b: np.ndarray, key: str) -> float:
        return float(np.sinh(diagnose(self.geo, a, b)[18, 19, FEATURES.index(key)]))

    def test_wind_towards_cooler_air_lifts_when_temperature_is_steady(self) -> None:
        a = self.base
        a[..., 3::5] = 12.0 / KNOT
        a[..., 1::5] -= 0.25 * self.x
        expected = 12.0 * 0.25 * TIMESTEP / 15000.0
        self.assertAlmostEqual(
            self.field(a, a, "low_warm_advection"), expected, places=4
        )
        self.assertGreater(self.field(a, a, "thermal_lift"), 0.0)
        a[..., 3::5] *= -1.0
        self.assertLess(self.field(a, a, "thermal_lift"), 0.0)

    def test_tendency_cancels_adiabatic_lift(self) -> None:
        a = self.base
        a[..., 3::5] = 12.0 / KNOT
        a[..., 1::5] -= 0.25 * self.x
        b = a.copy()
        b[..., 1::5] += 12.0 * 0.25 * TIMESTEP / 15000.0
        self.assertAlmostEqual(self.field(a, b, "thermal_lift"), 0.0, places=4)
        self.assertAlmostEqual(self.field(a, b, "low_convergence"), 0.0, places=4)

    def test_convergence_strengthens_a_front(self) -> None:
        a = self.base
        a[..., 3::5] = -0.30 * self.x / KNOT
        a[..., 1::5] += 0.15 * self.x
        self.assertAlmostEqual(self.field(a, a, "low_convergence"), 2.0, places=4)
        self.assertGreater(self.field(a, a, "low_flux_convergence"), 0.0)
        self.assertAlmostEqual(self.field(a, a, "front_strengthening"), 0.216, places=4)
        a[..., 3::5] *= -1.0
        self.assertAlmostEqual(
            self.field(a, a, "front_strengthening"), -0.216, places=4
        )

    def test_terrain_updraft_has_physical_units(self) -> None:
        a = self.base
        a[..., 3::5] = 15.0 / KNOT
        a[..., 5] += 5.0 * self.x[..., 0]
        self.assertAlmostEqual(self.field(a, a, "upslope") / 10.0, 0.005, places=6)

    def test_poisoned_subsurface_levels_do_not_influence_neighbors(self) -> None:
        a = self.base
        a[:, :20, 0] = 797.0
        a[:, :20, 5] = 2000.0
        b = a.copy()
        b[:, :20, 6:16] = np.nan
        x = diagnose(self.geo, a, a)
        y = diagnose(self.geo, b, b)
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_array_equal(x, y)

    def test_same_environment_in_all_pressure_ablations(self) -> None:
        state = len(INPUT_NAMES) + len(POINT)
        for mode in PROFILE_MODES:
            a = restrict(np.ones((2, len(names(mode))), np.float32), mode)
            self.assertTrue(a[:, : len(CORE_FIELDS)].all())
            self.assertTrue(a[:, len(INPUT_NAMES) : state].all())
            self.assertEqual(
                a[:, len(CORE_FIELDS) : len(INPUT_NAMES)].any(),
                mode not in ("profiles", "lifting"),
            )
            self.assertEqual(
                a[:, state:].any(), mode not in ("profiles", "fixed", "moving")
            )
