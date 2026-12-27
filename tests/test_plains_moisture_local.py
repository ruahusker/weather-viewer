"""Test the calibration, station selection and independent sensor join."""

import unittest

import numpy as np

from scripts.fart_moisture import local_fit as fit
from scripts.fart_moisture import local_score, local_test, local_weather, reference_air
from scripts.fart_moisture.rain_samples import timestamp


class StationReports(unittest.TestCase):
    def fixture(self) -> tuple:
        site = {"wban": "63899", "lon": -87.05, "lat": 31.14}
        line = b"63899 20260101 0100 20251231 1900  7.003  -87.05   31.14     5.2     0.0 -99999 0 -9999.0 U 0    61 0 -99.000 -9999.0  1197 0 -99.00 0"
        return site, line

    def test_reference_hour_and_flag(self) -> None:
        site, line = self.fixture()
        raw = b"\n".join(
            [
                line.replace(b"0100", b"0055"),
                line,
                line.replace(b"0100", b"0200").replace(b"61 0", b"61 3"),
            ]
        )
        v, x = reference_air.parse(site, raw)
        np.testing.assert_array_equal(v, [timestamp(2026) + 1, timestamp(2026) + 2])
        np.testing.assert_allclose(x, [[5.2, 61], [5.2, np.nan]])
        for invalid in (
            line + b"\n" + line,
            line.replace(b"31.14", b"39.14"),
            line[:30],
        ):
            with self.assertRaises(ValueError):
                reference_air.parse(site, invalid)

    def test_deterministic_leads(self) -> None:
        for h in [438713, 441687, 491331]:
            a = local_weather.leads(h)
            np.testing.assert_array_equal(a, local_weather.leads(h))
            self.assertTrue(((a >= [1, 6, 14, 31]) & (a <= [5, 13, 30, 60])).all())

    def test_finite_feature_basis(self) -> None:
        v = np.zeros((3, 18), "f")
        v[:, :2] = [80, 52]
        x, c0, c1 = fit.basis(
            timestamp(2025) + 10,
            5,
            np.full((3, 3), 10.0, "f"),
            np.ones((3, 6), "f"),
            np.array([1.0, 44.0, 200.0]),
            v,
        )
        self.assertTrue(0 < c0 < c1 < x.shape[1])
        self.assertTrue(np.isfinite(x).all())
        self.assertLess(x[-1, 0], 1e-5)

    def test_guard_fixed_station_and_saturation(self) -> None:
        v = np.zeros((3, 18), "f")
        v[:, :2] = [72, 71]
        x = np.ones((3, 2), "f")
        delta = np.zeros((2, 2, 6), "f")
        delta[1, :, 1] = 2.0
        z = local_test.predict(x, v, v, np.array([0.0, 14.0, 150.0]), delta)
        self.assertTrue((z[..., 0] >= z[..., 1]).all())
        np.testing.assert_array_equal(z[0, -1], v[0, :2])
        np.testing.assert_array_equal(z[1, -1], [72, 72])
        with self.assertRaises(ValueError):
            local_test.influence(np.array([np.nan]))

    def test_training_window_and_robustness(self) -> None:
        v = np.zeros((200, 6), "f")
        y = v + 2
        y[5, :] = 8000
        a = fit.Data(
            2024,
            np.ones((len(v), 1), "f"),
            y,
            v,
            v,
            np.arange(len(v)),
            np.ones(len(v)),
            np.ones(len(v), bool),
            {},
            "",
        )
        b = fit.coefficients(a, 0.002, 0.0, 1)
        self.assertLess(np.max(abs(b - 2)), 0.05)
        a.year = 2026
        with self.assertRaises(ValueError):
            fit.coefficients(a, 0.002, 0.0, 1)

    def test_observation_support_is_paired(self) -> None:
        v = np.arange(12) * 24
        obs = np.ones((12, 3, 2), "f")
        obs[:2, 2] = np.nan
        x = np.zeros((12, 2, 3, len(local_test.ARMS), 2), "f")
        x[..., -1, :] = 0.9
        active = np.ones((12, 2, 3), bool)
        active[0] = False
        d = local_score.summarize(v, obs, x, active)["dewpoint"]
        self.assertEqual(d["n"], 64)
        np.testing.assert_allclose(
            d["methods"]["candidate"]["mae_delta"], [-0.9] * 3, atol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
