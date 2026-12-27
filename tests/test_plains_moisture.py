"""Physical invariants of the offline FART cloud and precipitation operator."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.moisture import Domain, Kernel, Options
from scripts.fart_moisture.build import build


def profiles(h: int, w: int, depression: float = 10.0, u: float = 0.0) -> np.ndarray:
    t = np.array([19, 14, 9, 1, -15, -27], float)
    z = np.array([120, 810, 1510, 3060, 5610, 7150], float)
    row = np.r_[
        1000.0,
        np.column_stack(
            [t, t - depression, np.full(6, u / KNOT), np.zeros(6), z]
        ).ravel(),
    ]
    return np.broadcast_to(row, (h, w, 31)).astype(np.float32).copy()


def geometry(mask: np.ndarray) -> Geometry:
    c = np.full(mask.shape, 1.0 / 15000, np.float32)
    zero = np.zeros_like(c)
    return Geometry(c, zero, zero, -c, zero, zero, mask)


@unittest.skipUnless(shutil.which("c++"), "A C++17 compiler is required")
class MoistureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.file = build(Path(cls.folder.name))
        cls.kernel = Kernel(cls.file)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.folder.cleanup()

    def setUp(self) -> None:
        self.mask = np.ones((13, 25), bool)
        self.domain = Domain(self.kernel, geometry(self.mask))
        self.no_sources = Options(
            vapor_seconds=0,
            thermal_seconds=0,
            convection=0,
            periodic=True,
            microphysics=False,
        )

    def test_still_air_is_stationary(self) -> None:
        f = self.domain.prepare(profiles(*self.mask.shape), 24)
        before = self.domain.initial(f)
        before[5, 10, 0, 1] = 0.002
        result = self.domain.advance(f, f, before, self.no_sources)
        np.testing.assert_allclose(result.state, before, atol=1.0e-9)
        self.assertAlmostEqual(result.budget.relative, 0.0, places=7)
        self.assertEqual(result.budget.lateral, 0)
        self.assertEqual(result.budget.top, 0)

    def test_translation_and_periodic_budget(self) -> None:
        # A uniform 12.5 m/s easterly component moves a marker 3 cells east.
        f = self.domain.prepare(profiles(*self.mask.shape, u=12.5), 24)
        before = self.domain.initial(f)
        before[5, 5, 0, 1] = 0.001
        result = self.domain.advance(f, f, before, self.no_sources)
        marker = result.state[5, :, 0, 1]
        self.assertAlmostEqual(float(marker.sum()), 0.001, places=8)
        self.assertAlmostEqual(
            float(marker @ np.arange(len(marker)) / marker.sum()), 8.0, places=4
        )
        self.assertEqual(before[5, 6, 0, 1], 0)
        self.assertLess(abs(result.budget.relative), 1e-6)
        self.assertGreaterEqual(result.state[..., :3].min(), 0.0)

    def test_open_sides_and_internal_holes(self) -> None:
        self.mask[3:6, 3:6] = False
        domain = Domain(self.kernel, geometry(self.mask))
        raw = profiles(*self.mask.shape, u=25.0)
        raw[~self.mask] = np.nan
        f = domain.prepare(raw, 36)
        q = domain.initial(f)
        q[:, -1, 0, 1] = 0.001
        test = Options(vapor_seconds=0, convection=0, microphysics=False)
        result = domain.advance(f, f, q, test)
        self.assertLess(result.budget.lateral, 0)
        self.assertLess(result.budget.after, result.budget.before)
        self.assertTrue((result.diagnostics[~self.mask] == 0).all())
        self.assertLess(abs(result.budget.relative), 1e-6)

    def test_pressure_change_matches_open_top(self) -> None:
        raw = profiles(*self.mask.shape)
        a = self.domain.prepare(raw, 13)
        raw[..., 0] -= 3.0
        b = self.domain.prepare(raw, 14)
        result = self.domain.advance(a, b, self.domain.initial(a), self.no_sources)
        self.assertLess(result.budget.top, 0)
        self.assertGreater(result["lift"].min(), 0.0)
        self.assertLess(abs(result.budget.relative), 1e-6)

    def test_adiabatic_expansion_and_no_double_counting(self) -> None:
        # Move an isolated test layer up in pressure coordinates without
        # a lateral mass source. Hold the prescribed temperature constant
        # first and then give it the exact dry parcel temperature.
        a = self.domain.prepare(profiles(*self.mask.shape), 30)
        b = a.copy()
        b[..., 1:45:9] *= 0.94
        temp = a[..., 2:45:9]
        expected = (temp + 273.15) * (0.94 ** (287.05 / 1004.0) - 1.0)
        cfg = replace(self.no_sources, adiabatic=True)
        result = self.domain.advance(a, b, self.domain.initial(a), cfg)
        np.testing.assert_allclose(result.state[..., 3], expected, atol=1.0e-4)
        b[..., 2:45:9] += expected
        given = self.domain.advance(a, b, self.domain.initial(a), cfg)
        np.testing.assert_allclose(given.state[..., 3], 0.0, atol=1.0e-4)
        with self.assertRaises(ValueError):
            replace(cfg, transport=False).array()

    def test_warm_advection_moves_temperature_without_creating_water(self) -> None:
        a = self.domain.prepare(profiles(*self.mask.shape, u=12.5), 30)
        a[:, 6, 2:45:9] += 5.0
        q = self.domain.initial(a)
        cfg = replace(self.no_sources, adiabatic=True)
        result = self.domain.advance(a, a, q, cfg)
        delta = result.state[..., 3]
        self.assertTrue(np.all(delta[:, 6] < 0.0))
        self.assertTrue(np.all(delta[:, 9] > 0.0))
        np.testing.assert_allclose(delta.sum(axis=1), 0.0, atol=0.0004)
        self.assertLess(abs(result.budget.relative), 1e-6)
        self.assertFalse(q[..., 3].any())

    def test_open_domain_uniform_theta_and_converging_air(self) -> None:
        raw = profiles(*self.mask.shape)
        raw[..., 3::5] = (12 - np.arange(25)[None, :, None]) * 1.5
        f = self.domain.prepare(raw, 24)
        cfg = replace(self.no_sources, adiabatic=True, periodic=False)
        cool = self.domain.advance(f, f, self.domain.initial(f), cfg)
        self.assertLess(cool.state[6, 12, 2, 3], 0.0)
        f[..., 2:45:9] = 305.0 * (f[..., 1:45:9] * 0.001) ** (287.05 / 1004.0) - 273.15
        neutral = self.domain.advance(f, f, self.domain.initial(f), cfg)
        np.testing.assert_allclose(neutral.state[..., 3], 0.0, atol=0.0002)

    def test_convergence_lifts_a_vapor_marker(self) -> None:
        raw = profiles(*self.mask.shape)
        raw[..., 3::5] = (12 - np.arange(25)[None, :, None]) * 1.5
        f = self.domain.prepare(raw, 24)
        q = self.domain.initial(f)
        q[..., 0, 1] = 0.0003
        result = self.domain.advance(
            f, f, q, Options(vapor_seconds=0, convection=0, microphysics=False)
        )
        self.assertGreater(result["lift"][6, 12], 0)
        self.assertGreater(result.state[6, 12, 1, 1], 0.0)
        self.assertLess(abs(result.budget.relative), 1e-6)

    def test_saturation_condenses_and_falls(self) -> None:
        f = self.domain.prepare(profiles(*self.mask.shape, depression=0), 36)
        state = self.domain.initial(f)
        test = Options(vapor_seconds=0, convection=0)
        result = self.domain.advance(f, f, state, test)
        self.assertGreater(result["condensation"].min(), 0.0)
        self.assertGreater(result["conversion"].min(), 0.0)
        self.assertGreater(result["fall"].min(), 0.0)
        self.assertLess(result["vapor"].mean(), result["initial_pw"].mean())
        self.assertGreater(result["heating"].min(), 0.0)
        self.assertTrue((result["frozen"] <= result["fall"]).all())
        self.assertLess(abs(result.budget.relative), 1e-6)
        self.assertAlmostEqual(result.budget.relaxation, 0.0)

    def test_dry_air_evaporates_incoming_rain_and_cools(self) -> None:
        f = self.domain.prepare(profiles(*self.mask.shape, depression=35.0), 36)
        state = self.domain.initial(f)
        test = Options(vapor_seconds=0, convection=0)
        clear = self.domain.advance(f, f, state, test)
        self.assertEqual(clear.budget.condensation, 0)
        self.assertEqual(clear.budget.fallout, 0.0)
        state[:, :, 2, 2] = 0.0003
        wet = self.domain.advance(f, f, state, test)
        self.assertGreater(wet["rain_evaporation"].min(), 0)
        self.assertLess(wet["heating"].max(), 0.0)
        self.assertGreater(wet["vapor"].min(), clear["vapor"].max())
        self.assertLess(abs(wet.budget.relative), 1e-6)

    def test_buried_levels_are_ignored(self) -> None:
        raw = profiles(*self.mask.shape)
        raw[..., 0] = 784
        raw[..., 5] = 2130
        f = self.domain.prepare(raw, 60)
        raw[..., 6:16] = np.nan
        np.testing.assert_array_equal(self.domain.prepare(raw, 60), f)

    def test_invalid_top_fails_without_changing_state(self) -> None:
        raw = profiles(*self.mask.shape)
        raw[..., 26:] = np.nan
        with self.assertRaisesRegex(ValueError, "top of column"):
            self.domain.prepare(raw, 60)
        with self.assertRaisesRegex(ValueError, "digest"):
            Kernel(self.file, "abcd")

    def test_high_wind_timestep_and_air_balance(self) -> None:
        raw = profiles(*self.mask.shape, u=69.0)
        raw[..., 4::5] = 43.0
        f = self.domain.prepare(raw, 48)
        wet = self.domain.advance(f, f, self.domain.initial(f))
        self.assertGreater(wet.budget.steps, 20)
        self.assertLessEqual(wet.budget.courant, 0.751)
        self.assertLess(abs(wet.budget.relative), 1e-6)
        self.assertGreaterEqual(wet.budget.minimum, 0.0)

    def test_control_has_no_transport_or_periodic_leakage(self) -> None:
        raw = profiles(*self.mask.shape, u=55.0)
        f = self.domain.prepare(raw, 24)
        q = self.domain.initial(f)
        q[:, 3, 2, 1] = 0.002
        r = self.domain.advance(
            f, f, q, Options(transport=False, microphysics=False, vapor_seconds=0)
        )
        np.testing.assert_array_equal(q, r.state)
        self.assertEqual(r.budget.lateral, 0.0)
        self.assertEqual(r.budget.top, 0.0)

    def test_interpolate_only_physical_layers(self) -> None:
        raw = profiles(*self.mask.shape, u=2.0)
        f = raw.copy()
        f[..., 6:11] = np.nan
        result = self.domain.integrate(np.array([12, 15, 16]), np.stack([raw, f, raw]))
        self.assertTrue(np.isfinite(result.state).all())
        self.assertLess(abs(result.budget.relative), 1e-6)
        with self.assertRaises(ValueError):
            self.domain.integrate(np.array([15, 15]), np.stack([f, raw]))
