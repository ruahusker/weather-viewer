"""Snow water conservation, forecast-hour ordering and ASOS ceiling tests."""

from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from pipeline.plains.ceiling import (
    CAP,
    HEIGHTS,
    N_INPUTS,
    SHAPES,
    Ceiling,
    category,
    features,
    median,
)
from pipeline.plains.columns import PRESSURES
from pipeline.plains.products import SNOW_TOTALS, WINTER, first_hour
from pipeline.plains.winter import SnowWindows, snow_fraction, warmest_k
from pipeline.weather_indices import snow_ratio


class WinterTests(unittest.TestCase):
    def test_partition_and_snow_ratio(self) -> None:
        # Wang et al., Eq 1; mixed rain and snow are permitted near freezing.
        p = snow_fraction(np.array([-90, -5, 0, 0.8142, 5, 70], np.float32))
        self.assertTrue(np.all(np.diff(p) < 0))
        self.assertAlmostEqual(float(p[2]), 0.836, places=2)
        self.assertAlmostEqual(float(p[3]), 0.5, places=2)
        self.assertGreater(p[1], 0.999)
        self.assertLess(p[4], 0.001)
        np.testing.assert_allclose(
            snow_ratio(np.array([265.16, 271.16, 274.16, 280])), [18, 12, 6, 0]
        )

    def test_column_checks_terrain_inversions_and_top(self) -> None:
        ground = np.array(
            [[860, -9, -14, 0, 0, 1550], [760, 2, 1, 0, 0, 2350]], np.float32
        )
        profile = np.zeros((2, len(PRESSURES), 5), np.float32)
        profile[:, :, 4] = (1000 - PRESSURES) * 12
        profile[:, :, 0] = -10
        profile[:, PRESSURES >= 875, 0] = 20
        profile[:, PRESSURES < 500, 0] = 29
        profile[0, PRESSURES == 800, 0] = -2
        profile[0, PRESSURES == 850, 4] = 1400
        profile[0, PRESSURES == 850, 0] = 25
        np.testing.assert_allclose(
            warmest_k(ground, profile), [271.15, 275.15], atol=0.0001
        )
        profile[1, PRESSURES == 500, 0] = 6
        self.assertAlmostEqual(float(warmest_k(ground, profile)[1]), 279.15, places=4)

    def test_windows_and_cumulative_roundoff_over_sixty_hours(self) -> None:
        self.assertEqual(set(WINTER.values()), {1, 6, 12, 24})
        rng = np.random.default_rng(18)
        amounts = rng.uniform(0, 0.08, (60, 9)).astype(np.float32)
        temp = rng.uniform(256, 279, (60, 9)).astype(np.float32)
        history = SnowWindows(amounts.shape[1])
        for h in range(1, 61):
            obs = history.advance(h, amounts[h - 1], temp[h - 1])
            allowed = {
                k
                for k in WINTER
                if k.startswith(("kuchera_", "snow_10to1_")) and first_hour(k) <= h
            }
            self.assertEqual(obs.keys(), allowed)
            for key in obs:
                selected = slice(0 if key in SNOW_TOTALS else h - WINTER[key], h)
                ratio = snow_ratio(temp[selected]) if key.startswith("kuchera_") else 10
                expected = (ratio * amounts[selected]).sum(0)
                np.testing.assert_allclose(obs[key], expected, atol=2e-5)
        with self.assertRaises(ValueError):
            history.advance(60, amounts[-1], temp[-1])

    def test_missing_wet_bulb_and_dry_percentage(self) -> None:
        chain = SnowWindows(3)
        fields = {
            "precip": np.array([0.13, 0.0001, 0], np.float32),
            "wet_bulb_2m": np.full(3, 24, np.float32),
        }
        warm = np.full(3, 271.16, np.float32)
        with self.assertRaises(ValueError):
            chain.update(1, fields, None, warm)
        for h in range(1, 13):
            if h == 12:
                fields["precip_12h"] = fields["precip"] * 12
            chain.update(h, fields, np.full(3, 23, np.float32), warm)
        self.assertTrue(np.isnan(fields["frozen_pct"][1:]).all())
        self.assertGreater(fields["frozen_pct"][0], 99.9)
        self.assertTrue(fields["snow_10to1_12hr"][1] > 0)
        self.assertEqual(fields["kuchera_12hr"][2], 0)
        self.assertAlmostEqual(float(fields["snow10_12hr"][0]), 15.6, places=4)
        self.assertLessEqual(fields["snow_10to1_12hr"][0], fields["snow10_12hr"][0])
        self.assertAlmostEqual(
            float(fields["kuchera_6hr"][0]), 6 * 0.13 * 12.0, places=2
        )

    @unittest.skipUnless(hasattr(os, "fork"), "Linux production worker")
    def test_late_worker_can_finish_column_first(self) -> None:
        chain = SnowWindows(2)
        amount = np.ones(2, np.float32)
        warm = np.full(2, 271.16, np.float32)
        pid = os.fork()
        if not pid:
            status = 1
            try:
                chain.advance(2, amount, warm)
                status = 0
            finally:
                os._exit(status)
        time.sleep(0.05)
        chain.advance(1, amount, warm)
        self.assertEqual(os.waitpid(pid, 0)[1], 0)
        self.assertEqual(chain.done.value, 2)
        np.testing.assert_allclose(chain.sums[2, 0], [2, 2])
        np.testing.assert_allclose(chain.sums[2, 1], [24, 24])


class CeilingTests(unittest.TestCase):
    def test_median_and_censored_bin(self) -> None:
        height = np.array([500, 1000, 12000, 15000])
        codes = category(height)
        probability = np.eye(len(HEIGHTS))[codes]
        np.testing.assert_array_equal(median(probability), np.minimum(height, CAP))
        probability[1] = 0.51 * probability[0] + 0.49 * probability[3]
        self.assertEqual(median(probability)[1], 500)

    def test_forecast_and_weight_validation(self) -> None:
        x = np.zeros((83, 18), np.float32)
        elev = np.arange(len(x))
        inputs = features(4100, 3, x, elev)
        self.assertEqual(inputs.shape, (len(x), N_INPUTS))
        weights = tuple(np.zeros(s, np.float32) for s in SHAPES)
        weights[-1][-1] = 7.0
        model = Ceiling(np.zeros(N_INPUTS), np.ones(N_INPUTS), weights, 4097)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ceiling.npz"
            model.save(path)
            deployed = Ceiling.load(path)
            np.testing.assert_array_equal(
                deployed.forecast(4100, 3, x, elev), np.full(len(x), CAP)
            )
            with self.assertRaises(ValueError):
                deployed.forecast(4100, 4, x, elev)
            deployed.scale[0] = 0
            with self.assertRaises(ValueError):
                deployed.save(path)
