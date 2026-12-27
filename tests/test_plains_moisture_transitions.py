"""Check the 2025 storm-transition fits and a one-hour cloud transport step."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.fart_moisture import storm_fit as fit
from scripts.fart_moisture import storm_flux, storm_labels, storm_synthesis
from scripts.fart_moisture.rain_samples import timestamp


class Profile:
    def __init__(self, speed: float):
        self.speed = speed

    def layer(self, name: str) -> np.ndarray:
        shift = np.zeros((128, 128, 2), "f")
        shift[..., 0] = self.speed if name == "upper" else self.speed * 0.6
        return shift


class Transition(unittest.TestCase):
    def test_leakage_buffer(self) -> None:
        hours = np.arange(timestamp(2025), timestamp(2026), 24)
        count = np.zeros(len(hours), int)
        for i in range(4):
            train, test = fit.masks(hours, i)
            count += test
            self.assertGreater(train.sum(), 200)
            self.assertGreater(test.sum(), 50)
            self.assertGreater(np.min(abs(hours[train, None] - hours[test])), 7 * 24)
        np.testing.assert_array_equal(count, 1)
        with self.assertRaises(ValueError):
            fit.group(np.array([timestamp(2026)]))

    def test_paired_radar_denominators(self) -> None:
        hits, totals = fit.targets(np.array([[5, 3, 7, 10]]))
        np.testing.assert_array_equal(hits, [[13, 3, 10]])
        np.testing.assert_array_equal(totals, [[25, 8, 17]])
        with self.assertRaises(ValueError):
            fit.targets(np.array([[6, 3, 5, 5]]))
        a = np.zeros((128, 128), "f")
        b = np.full_like(a, 25.0)
        a[60:70, 60:70] = 30.0
        b[40:60, 40:60] = np.nan
        pairs = storm_labels.labels(a, b)
        self.assertFalse(pairs[..., 0].any())
        self.assertFalse(pairs[..., 2].any())
        self.assertEqual(pairs[..., 1].max(), 25)
        self.assertGreater(np.count_nonzero(pairs[..., 3]), 0)
        self.assertGreater(np.count_nonzero(pairs.sum(-1) == 0), 0)

    @staticmethod
    def state() -> storm_synthesis.State:
        mask = np.ones((128, 128), bool)
        weather = np.zeros((*mask.shape, 5), "f")
        noise = np.random.default_rng(501).standard_normal(mask.shape).astype("f")
        sharp = np.zeros(mask.shape, "f")
        air = np.zeros((*mask.shape, 4), "f")
        p = np.zeros((*mask.shape, 8), "f")
        p[:, 25:55] = [0.7, 0.4, 0.0, 0.0, 0.85, 0.57, 0.12, 0.03]
        wind = Profile(12).layer("upper")
        return storm_synthesis.State.compute(mask, weather, noise, sharp, p, air, wind)

    def test_motion_and_missing_footprint(self) -> None:
        w = self.state()
        donor = storm_flux.Donor.create(w)
        f = storm_flux.Flux.create(w, donor, donor, Profile(20))
        self.assertGreater(f.feed[66, 58], 0.9)
        self.assertLess(f.feed[66, 30], -0.9)
        self.assertFalse(f.trust[:, :11].any())
        self.assertEqual(f.trust[66, 11], 1.0)
        self.assertAlmostEqual(f.pulse[66, 51], donor.field[66, 40, 2], places=5)
        d = donor.field.copy()
        d[:] = 0.0
        missing = storm_flux.Flux.create(w, storm_flux.Donor(d), donor, Profile(20))
        prob = np.full((*w.support.shape, 3), [0.17, 0.08, 0.36], "f")
        for setting in storm_flux.designs().values():
            ref = setting.predict(w, prob, None)
            np.testing.assert_array_equal(setting.predict(w, prob, missing), ref)
            self.assertTrue(np.isfinite(setting.predict(w, prob, f)).all())
        with self.assertRaises(ValueError):
            next(iter(storm_flux.designs().values())).predict(
                w, np.full_like(prob, np.nan), None
            )

    def test_partial_transport_recovers_contrast(self) -> None:
        rng = np.random.default_rng(378)
        a, b = rng.normal(size=(2, 128, 128)).astype("f")
        w = np.full_like(a, 0.5)
        w[:18] = 0
        moved = storm_flux.advected(a, b, w)
        np.testing.assert_array_equal(moved[:18], a[:18])
        variance = np.mean(moved[30:] ** 2)
        self.assertGreater(variance, 0.88)
        self.assertLess(variance, 1.06)
        np.testing.assert_array_equal(storm_flux.advected(a, a, w), a)
        for value in (-0.04, 1.04, np.nan):
            with self.assertRaises(ValueError):
                storm_flux.advected(a, b, np.full_like(a, value))

    def test_sampling_limit_does_not_change_storm_probabilities(self) -> None:
        from dataclasses import replace

        from scripts.fart_moisture import storm_limits

        w = self.state()
        p = w.cover.copy()
        forcing = w.structure.forcing.copy()
        prob = np.full((*w.support.shape, 3), [0.17, 0.08, 0.36], "f")
        for setting in storm_limits.designs().values():
            drawn = setting.predict(w, prob, None)
            self.assertTrue(np.isfinite(drawn).all())
            self.assertFalse((drawn[:, 70:] >= 5).any())
            np.testing.assert_array_equal(w.cover, p)
            np.testing.assert_array_equal(w.structure.forcing, forcing)
            if not isinstance(setting, storm_limits.Gaps):
                continue
            t = setting.rule.base.main.texture
            orig = t.target(p)
            current = replace(t, allowance=np.full(p.shape[:2], 0.45, "f")).target(p)
            np.testing.assert_array_equal(current[..., 0], orig[..., 0])
            self.assertTrue((current[..., 1:] <= orig[..., 1:] + 1.0e-6).all())
            self.assertLessEqual(current[..., 1].max(), 0.450001)
            self.assertTrue((np.diff(current, axis=-1) <= 0).all())
            with self.assertRaises(ValueError):
                replace(t, allowance=np.full(p.shape[:2], np.nan)).target(p)
