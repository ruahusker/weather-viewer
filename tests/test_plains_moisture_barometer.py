"""Pressure study checks for wind transport, reports and forecast dates."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from scripts.fart_moisture import barometer_samples as sample
from scripts.fart_moisture import pressure_context, pressure_fit, surface_history
from scripts.fart_moisture import pressure_dynamics as dyn


class Barometer(unittest.TestCase):
    def test_single_initialization(self) -> None:
        data = np.zeros((13, 8, 18), "f")
        t = np.r_[0, 37:49]
        data[..., 6] = t[:, None]
        got = surface_history.select(data, t, 48, 8)
        np.testing.assert_array_equal(got[:, 0, 6], [0, 42, 48])
        with self.assertRaises(ValueError):
            surface_history.select(data, t + 1, 48, 8)
        data[-1, 0, 6] = 1005.0
        with self.assertRaises(ValueError):
            surface_history.select(data, t, 48, 8)
        with self.assertRaises(ValueError):
            sample.read(Path("unopened"), 2026)

    def test_affine_gradient(self) -> None:
        r, c = np.mgrid[-6:7, -6:7]
        xy = np.stack([-92.0 + c, 42.0 + r * 0.65, np.zeros_like(r)], axis=-1).reshape(
            -1, 3
        )
        grid = dyn.Operator.create(xy, 135.0, 49)
        f = np.column_stack([np.full(r.size, 20), c.ravel(), r.ravel()]).astype("f")
        mean, dx, dy = grid.apply(f[None])
        np.testing.assert_allclose(mean[..., 0], 20, atol=0.0001)
        np.testing.assert_allclose(dx[..., 0], 0, atol=0.00001)
        np.testing.assert_allclose(dy[..., 0], 0, atol=0.00001)
        mid = r.size // 2
        self.assertAlmostEqual(float(dx[0, mid, 1]), 1.21, delta=0.05)
        self.assertAlmostEqual(float(dy[0, mid, 2]), 1.38, delta=0.05)
        self.assertAlmostEqual(float(dx[0, mid, 2]), 0, delta=0.02)

    def test_disjoint_report_errors(self) -> None:
        z = np.array([[0.0, np.nan, 2.0, -2.0], [1.0, 1.0, -1.0, -1.0]])
        summary = pressure_context.events(np.array([100, 104]), np.tile(z, (1, 4)))
        self.assertEqual(summary["n"], 28)
        self.assertEqual(summary["bias"], 0.0)
        self.assertEqual(summary["broad_fraction_mse"], 0.0)
        with self.assertRaises(ValueError):
            pressure_context.events(np.array([100, 100]), z)

    def test_station_calibration(self) -> None:
        x = np.arange(40, dtype=float)
        y = x * 0.05 - 0.2
        y[20:28] = np.nan
        mom = pressure_fit.Normal.empty(1)
        mom.add(x[:, None], y)
        self.assertEqual(mom.n, 32)
        np.testing.assert_allclose(mom.solve(0.000001), [-0.2, 0.05], atol=1.0e-5)
        with self.assertRaises(ValueError):
            mom.solve(0)
