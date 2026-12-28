"""Invariants for the regional maps, forecast lags, and transitions."""

import unittest
from unittest.mock import patch

import numpy as np

from scripts.fart_unified import (
    features,
    lagged,
    lagged_short,
    overlap,
    transition_inputs,
    transport,
    window_maps,
)


class MovingAreas(unittest.TestCase):
    def test_no_padding_wrap(self) -> None:
        v = np.zeros((2, 128, 128), "f")
        v[0, 0, 0] = 2
        v[1, 64, 64] = 1
        s = overlap.total(v)
        self.assertEqual(s[0].sum(), 2 * 17**2)
        self.assertEqual(s[1].sum(), 33**2)
        self.assertEqual(s[0, -1, -1], 0)

    def test_constant_coverage_at_coast(self) -> None:
        p = np.full((2, 128, 128), 0.25, "f")
        mask = np.ones_like(p, bool)
        mask[1, :, :55] = False
        q = np.full((2, 4, 4), 0.25, "f")
        f = overlap.fraction(p, q, mask)
        np.testing.assert_allclose(f[mask], 0.25, atol=1e-5)
        p[~mask] = 0.9
        self.assertTrue(np.array_equal(f, overlap.fraction(p, q, mask)))

    def test_preserve_reference_and_weather(self) -> None:
        rng = np.random.default_rng(42)
        x = rng.uniform(-12, 45, (4, 128, 128)).astype("f")
        p = rng.random(x.shape, dtype="f")
        q = np.full((4, 4, 4), 0.06, "f")
        valid = rng.random(x.shape) > 0.1
        h = np.array([13, 15, 30, 60])
        y = []
        for k in ("location", "light"):
            y.append(overlap.adjust(x, valid, h, p, q, k))
        y.append(window_maps.centered(*y))
        for a in y:
            self.assertTrue(np.array_equal(a[:2], x[:2]))
            fixed = (x < 5) | (x >= 35) | ~valid
            self.assertTrue(np.array_equal(a[fixed], x[fixed]))
            self.assertTrue(np.array_equal(a >= 5, x >= 5))
            self.assertTrue(np.array_equal(a >= 35, x >= 35))
            self.assertGreater(np.count_nonzero((x >= 20) != (a >= 20)), 0)
        self.assertTrue(np.all(y[2] >= np.minimum(y[0], y[1])))
        self.assertTrue(np.all(y[2] <= np.maximum(y[0], y[1])))
        y[0][3, 9, 9] = 4
        y[1][3, 9, 9] = 6
        with self.assertRaises(ValueError):
            window_maps.centered(y[0], y[1])

    def test_no_seam_in_homogeneous_rain(self) -> None:
        x = np.full((1, 128, 128), 20.0, "f")
        p = np.full_like(x, 0.125)
        q = np.full((1, 4, 4), 0.125, "f")
        y = overlap.adjust(x, np.ones_like(x, bool), np.array([48]), p, q, "location")
        np.testing.assert_allclose(y, x, atol=1e-5)


class PriorForecast(unittest.TestCase):
    def test_echo_codes(self) -> None:
        a = np.array([-32, 4.999, 5, 19.999, 20, 34.999, 35, 89, np.nan])
        x = lagged.encode(a, np.isfinite(a))
        self.assertEqual(x.tolist(), [0, 0, 20, 79, 80, 139, 140, 254, 255])
        with self.assertRaises(ValueError):
            lagged.encode(a, np.ones_like(a, bool))

    def test_last_two_launch_frames(self) -> None:
        f = np.zeros((2, 128, 128), "f")
        stamps = np.array([[2400, 2100, 2340], [3600, 3300, 3600]])
        flow = lagged_short.motion
        with (
            patch.object(flow, "velocity", return_value=None),
            patch.object(flow, "projected", return_value=f[0]) as run,
        ):
            a = lagged_short.project(f, stamps, 8)
            self.assertEqual(a.shape, (3, 128, 128))
            hours = [x.args[2] for x in run.call_args_list]
            np.testing.assert_allclose(hours, np.array([6, 7, 8]) + 150 / 3600)
        stamps[1, 2] += 1
        with self.assertRaises(ValueError):
            lagged_short.project(f, stamps, 8)

    def test_chronological_prior_only(self) -> None:
        x = np.arange(6, dtype="u1")[:, None, None] * np.ones((6, 128, 128), "u1")
        first = np.full((2, 2, 128, 128), 255, "u1")
        first[1] = np.array([21, 22])[:, None, None]
        h = np.array([13, 14, 15, 36, 37, 38])
        s = np.array(list("AAABBB"))
        y = transition_inputs.sequence(s, h, first, x)
        self.assertEqual(
            y[:, :, 0, 0].tolist(),
            [[255, 255], [255, 0], [0, 1], [21, 22], [22, 3], [3, 4]],
        )
        x[2::3] += 100
        self.assertTrue(np.array_equal(y, transition_inputs.sequence(s, h, first, x)))
        with self.assertRaises(ValueError):
            transition_inputs.sequence(s, h[::-1], first, x)
        with self.assertRaises(ValueError):
            transition_inputs.sequence(np.roll(s, 1), h, first, x)

    def test_alignment_mismatch(self) -> None:
        z = {
            "issue": 42,
            "lead": np.array([20]),
            "site": np.array(["AAA"]),
            "prior": np.zeros((1, 2, 128, 128), "u1"),
            "method": "a",
        }
        args = [z, 42, "a", [("AAA", 20)], np.ones((1, 128, 128), bool)]
        self.assertEqual(lagged.validate(*args).max(), 0)
        z["prior"][0, 1, 3, 2] = 255
        with self.assertRaises(ValueError):
            lagged.validate(*args)
        z["prior"].fill(0)
        z["lead"] += 1
        with self.assertRaises(ValueError):
            lagged.validate(*args)


class Steering(unittest.TestCase):
    def test_true_wind_and_below_ground(self) -> None:
        shape = (32, 32)
        x = np.zeros((*shape, len(features.WX)), "f")
        proj = np.zeros((*shape, 4), "f")
        proj[..., 0] = 0.5
        proj[..., 3] = -0.25
        for k, v in zip(("u700", "v700", "u500", "v500"), (10, 8, 30, 16), strict=True):
            i = features.WX.index(k)
            x[..., i] = (v - features.SHIFT[i]) / features.SCALE[i]
        for k in ("valid", "above700", "above500"):
            x[..., features.WX.index(k)] = 1
        x[1:3, :, features.WX.index("above700")] = 0
        x[2, :, features.WX.index("above500")] = 0
        x[3, :, features.WX.index("valid")] = 0
        v, ok = transport.steering(x, proj)
        np.testing.assert_allclose(
            v[:4, 0], [[10, -3], [15, -4], [0, 0], [0, 0]], atol=1e-5
        )
        self.assertEqual(ok[:4, 0].tolist(), [True, True, False, False])

    def test_forward_reverse_and_holes(self) -> None:
        v = np.zeros((128, 128, 2), "f")
        v[..., 0] = 4.0
        active = np.ones((128, 128), bool)
        active[45, 45] = False
        p = np.zeros((2, 128, 128), "u1")
        p[0, 40, 48] = 180
        p[1, 40, 52] = 90
        xy = transport.departure(v, active)
        z = transport.warp(p, xy)
        self.assertEqual(z[:, 40, 56].tolist(), [90, 180])
        self.assertTrue((z[0, :, :4] == 255).all() and (z[1, :, :8] == 255).all())
        self.assertTrue((z[:, 45, 48] == 255).all())
        self.assertEqual(z[0, 45, 50], 0)
        self.assertEqual(z[1, 45, 50], 255)
        back = transport.warp(p, transport.departure(v, active, True))
        self.assertEqual(back[0, 40, 48], 90)
        self.assertEqual(back[1, 40, 40], 180)

    def test_dry_wet_unobserved(self) -> None:
        y = np.zeros((1, 128, 128), "u1")
        y[0, 0] = [1, 2, 1, 2] * 32
        z = np.full((1, 2, 128, 128), 255, "u1")
        z[0, 0, 0, :4] = [79, 80, 0, 255]
        z[0, 1, 0, :4] = [80, 79, 140, 90]
        a = transport.counts(y, z)
        self.assertEqual(a[0, 0, 0].tolist(), [2, 0, 1, 1, 1, 1, 3, 1])
        self.assertEqual(a[..., ::2].sum(), 7)
        self.assertEqual(a[..., 1::2].sum(), 3)
        s = transport.summary(z)
        self.assertEqual(s.shape, (1, 32, 32, 14))
        np.testing.assert_allclose(s[0, 0, 0, :4], [3 / 16, 2 / 3, 1 / 3, 0], atol=3e-4)
        self.assertEqual(float(s[0, 0, 0, 10]), 0.25)
        self.assertEqual(float(s[0, 1:].sum()), 0.0)
        y[0, 2, 1] = 3
        with self.assertRaises(ValueError):
            transport.counts(y, z)
