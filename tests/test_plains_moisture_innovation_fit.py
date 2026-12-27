"""Regression and recipes for later pressure forecast corrections."""

import unittest

import numpy as np

from scripts.fart_moisture import innovation_fit as study


class Fit(unittest.TestCase):
    def test_ridge_is_neutral_without_data_and_handles_redacted_groups(self) -> None:
        rng = np.random.default_rng(29)
        x = rng.standard_normal((5, 200, 3))
        x[..., 2] = 0
        y = 1.2 * x[..., 0] - 0.8 * x[..., 1]
        y[2] = np.nan
        reg = study.fit.Normal.empty(3)
        reg.add(x, y)
        keep = np.ones(3, bool)
        coeff = study.weights(reg, keep, 1e-8)
        np.testing.assert_allclose(coeff, [1.2, -0.8, 0], atol=1e-5)
        self.assertEqual(np.zeros(3) @ coeff, 0)
        self.assertEqual(reg.n, 800)
        narrow = study.mask(
            ["launch_miss6", "forecast_revision6", "air_wind"], "revision"
        )
        limited = study.weights(reg, narrow, 0.5)
        np.testing.assert_array_equal(limited[[0, 2]], 0)
        with self.assertRaises(ValueError):
            study.weights(reg, keep, 0)
        with self.assertRaises(ValueError):
            study.mask(["air_temp"], "local")

    def test_future_years_fail_before_reading_stations(self) -> None:
        with self.assertRaises(ValueError):
            study.fit_recipe(None, "pressure", None, (2026,))
        with self.assertRaises(ValueError):
            study.fit_recipe(None, "temp", None, (2021, 2021))
