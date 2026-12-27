"""Check the forecast-only wind stencil and the paired radar diagnostics."""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import storm_motion as sm
from scripts.fart_moisture import (
    storm_scores,
    transport_test,
)
from scripts.fart_moisture import storm_synthesis as synth


class Transport(unittest.TestCase):
    def setUp(self) -> None:
        ok = np.ones((6, 6), bool)
        zero = np.zeros(ok.shape, "f")
        # Orthogonal, north-up 15 km mesh. Positive row points south.
        col = np.full(ok.shape, 1.0 / 15000.0, "f")
        self.geometry = Geometry(col, zero, zero, -col, zero, zero, ok)
        self.sampler = Interpolation(ok, (27, 27), 1)
        raw = np.zeros((*ok.shape, 31), "f")
        raw[..., 0] = 990.0
        for k in range(5):
            raw[..., 8 + 5 * k : 11 + 5 * k] = (10.0, -5.0, 750.0 + 1450 * k)
        self.raw = raw

    def test_wind_scale_and_orientation(self) -> None:
        w = sm.Wind.read(self.geometry, self.raw, self.sampler)
        for name in sm.LAYERS:
            x = w.layer(name)
            np.testing.assert_allclose(x[..., 0], 10 * KNOT * 3600 / 3000, rtol=2e-6)
            np.testing.assert_allclose(x[..., 1], 5 * KNOT * 3600 / 3000, rtol=2e-6)
        self.assertTrue(np.isfinite(w.original()).all())
        self.raw[..., 18:20] = 100.0
        x = sm.Wind.read(self.geometry, self.raw, self.sampler).layer("700")
        np.testing.assert_allclose(np.hypot(*np.moveaxis(x, -1, 0)), 34.0, rtol=1.0e-6)
        np.testing.assert_allclose(x[..., 0], -x[..., 1])

    def test_terrain_uses_highest_valid_information(self) -> None:
        self.raw[..., 0] = 671.0
        self.raw[..., 5] = 3300.0
        self.raw[..., 18] = 104.0
        self.raw[..., 23] = -10.0
        w = sm.Wind.read(self.geometry, self.raw, self.sampler)
        self.assertTrue(np.all(w.layer("700")[..., 0] < 0.0))
        self.raw[..., 5] = 6000.0
        w = sm.Wind.read(self.geometry, self.raw, self.sampler)
        self.assertTrue(np.all(w.layer("700")[..., 0] > 0.0))
        self.raw[..., 0] -= 925.0
        with self.assertRaises(ValueError):
            sm.Wind.read(self.geometry, self.raw, self.sampler)

    def test_no_boundary_wrap(self) -> None:
        z = np.zeros((12, 12), "f")
        z[:, 1] = 1.0
        z[:, -1] = 3.0
        step = np.zeros((*z.shape, 2), "f")
        step[..., 0] = 2.0
        seen = sm.sample(z, step)
        self.assertTrue(np.all(seen[:, :2] == 0.0))
        np.testing.assert_array_equal(seen[:, 2:], z[:, :-2])
        with self.assertRaises(ValueError):
            sm.capped(step * np.nan)

    def test_observed_transport_is_a_separate_diagnostic(self) -> None:
        a = np.zeros((2, 29, 33), "f")
        a[0, 10:15, 10:14] = 38.0
        a[1, 10:15, 13:17] = 38.0
        step = np.zeros((*a.shape[1:], 2), "f")
        step[..., 0] = 3.0
        z = transport_test.diagnostic({"hold": step * 0.0, "move": step}, a)
        np.testing.assert_array_equal(z[0, :, 0], z[1, :, 0])
        self.assertTrue(np.all(z[1, :, 1] > z[0, :, 1]))
        np.testing.assert_allclose(z[1, :, 1], z[1, :, 2], rtol=1.0e-6)

    def test_common_clearing(self) -> None:
        obs = np.array([[[25, 25, 0, 0, np.nan]], [[0, 25, 25, 0, 0]]], "f")
        p = np.stack([np.nan_to_num(obs[0])] * 2)
        q = np.stack([p[0], obs[1]])
        n = storm_scores.compare(p, q, obs)
        np.testing.assert_array_equal(
            n[1], np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1], [1, 0, 0]])
        )

    def test_feed_and_wake(self) -> None:
        mask = np.ones((80, 80), bool)
        weather = np.zeros((*mask.shape, 5), "f")
        z = np.zeros(mask.shape, "f")
        a = np.zeros((*mask.shape, 4), "f")
        p = np.zeros((*mask.shape, 8), "f")
        p[:, 25:55] = [0.7, 0.4, 0.1, 0.02, 0.85, 0.57, 0.12, 0.03]
        wind = np.zeros((*mask.shape, 2), "f")
        wind[..., 0] = 10.0
        state = synth.State.compute(mask, weather, z, z, p, a, wind)
        self.assertGreater(state.flow[40, 55], 0.9)
        self.assertLess(state.flow[40, 25], -0.9)
        self.assertEqual(state.flow[40, 0], 0.0)
        self.assertEqual(state.flow[40, 79], 0.0)
        for response in synth.designs().values():
            self.assertTrue(np.isfinite(response.predict(state)).all())
