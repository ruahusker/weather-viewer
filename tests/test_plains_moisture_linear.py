"""Independent checks on the deliberately simple ridge control."""

import unittest

import numpy as np
from scipy.special import expit

from pipeline.plains.moisture_echo import Calibration, names
from scripts.fart_moisture.linear import linear_member, regress


class LinearTests(unittest.TestCase):
    def test_counts_affect_rate_without_intercept_penalty(self) -> None:
        x = np.zeros((10, 2))
        y = np.arange(10) / 10
        w = np.arange(1, 11) / 11
        theta = regress(x, y, w, 0.01)
        self.assertAlmostEqual(
            float(expit(theta[0])), float(np.average(y, weights=w)), places=6
        )
        np.testing.assert_array_equal(theta[1:], 0)

    def test_fitted_gradient(self) -> None:
        rng = np.random.default_rng(6)
        x = rng.normal(size=(700, 6))
        wet = expit(-2 + x[:, 0] - 0.5 * x[:, 1])
        w = rng.integers(18, 26, len(x))
        b = regress(x, wet, w, 0.015)
        grad = x.T @ ((expit(b[0] + x @ b[1:]) - wet) * w) / w.sum() + 0.015 * b[1:]
        np.testing.assert_allclose(grad, 0, atol=2.1e-8)
        self.assertGreater(b[1], 0.0)
        self.assertLess(b[2], 0.0)

    def test_shared_network_path_is_exact(self) -> None:
        rng = np.random.default_rng(491)
        n = len(names("coupled"))
        x = rng.normal(size=(20, n)).astype("f")
        a = rng.normal(size=(n + 1, 8)) * 0.22
        cal = Calibration(
            "coupled", np.zeros(n, "f"), np.ones(n, "f"), [linear_member(a)]
        )
        y = expit(a[0] + x @ a[1:])
        y[:, :4] = np.minimum.accumulate(y[:, :4], axis=1)
        y[:, 4:] = np.maximum(y[:, :4], np.minimum.accumulate(y[:, 4:], axis=1))
        np.testing.assert_allclose(cal.predict(x), y, atol=2.0e-6)
