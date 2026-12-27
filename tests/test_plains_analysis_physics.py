"""Physical and clock invariants of FART's trial launch and parcel transport."""

from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pipeline.plains.kinematics import Geometry
from scripts.fart_analysis import (
    background,
    increments,
    integrate,
    mapping,
    radar_archive,
    reports,
    synoptic,
    weights,
)
from scripts.fart_analysis import transport as tr
from scripts.fart_analysis.air_report import bootstrap, check
from scripts.fart_analysis.air_score import Cases
from scripts.fart_analysis.calendar import flights, issues

PLAN = (
    Path(__file__).resolve().parents[1] / "docs" / "fart-analysis-radar-20261227.json"
)


class Boundaries(unittest.TestCase):
    def test_complete_calendars_group_repeated_measurements(self) -> None:
        for year in (2025, 2026):
            ts = issues(year)
            i, m = bootstrap(ts)
            valid = ts[:, None] + flights(ts)
            labels = np.broadcast_to(i[:, None], valid.shape)
            self.assertEqual(
                len(set(zip(valid.flat, labels.flat, strict=True))),
                len(np.unique(valid)),
            )
            self.assertEqual(m.shape, (8000, len(np.unique(i))))
            self.assertTrue((m.sum(1) == m.shape[1]).all())
            if year == 2025:
                self.assertEqual(m.shape[1], 24)
            else:
                self.assertLess(m.shape[1], 48)

    def test_verification_is_separate(self) -> None:
        with self.assertRaises(ValueError):
            synoptic.times(2026)
        with self.assertRaises(ValueError):
            Cases.read(Path("."), 2026)
        with self.assertRaises(ValueError):
            bootstrap(np.array([0, 24, 120]))
        self.assertEqual(len(radar_archive.read(PLAN)), 576)

    def test_uncertainty_gates(self) -> None:
        v = {
            q: {
                k: {"joint_vs_r29": {"delta": -0.04, "interval": [-0.08, 0.02]}}
                for k in ("early", "late")
            }
            for q in ("wind", "humidity")
        }
        self.assertFalse(check(v)["pass"])
        v["humidity"]["late"]["joint_vs_r29"]["interval"][1] = -0.01
        self.assertTrue(check(v)["pass"])
        v["wind"]["early"]["joint_vs_r29"]["delta"] = 0.051
        self.assertFalse(check(v)["pass"])

    def test_average_lowers_confidence(self) -> None:
        w = np.ones((1, 3, 1), "f")

        def mean(q: list) -> tuple:
            return reports.average(
                np.array(q, dtype="f")[None, :, None], w, np.array([4.0]), 0.8
            )

        x, strong = mean([2, 2, 2])
        y, weak = mean([2, 2, -50])
        self.assertLess(float(weak.item()), float(strong.item()))
        self.assertGreater(y.item(), 1.8)
        self.assertAlmostEqual(x.item(), 2.0)
        z, missing = mean([np.nan] * 3)
        self.assertEqual(z.item(), 0.0)
        self.assertEqual(missing.item(), 0.0)

    def test_halo_and_terrain(self) -> None:
        m = SimpleNamespace(n=4, mask=np.ones((2, 2), bool))
        p = mapping.Stencil.create(m, np.array([[0.5, 0, 4], [0.5, 1, 1]]))
        raw = np.array([0.0, 100.0, 0.0, 0.0])[:, None, None]
        ok = np.array([True, False, True, True])[:, None]
        np.testing.assert_array_equal(p.apply(raw, ok), 0.0)
        raw[1, 0, 0] = np.nan
        np.testing.assert_array_equal(p.apply(raw, ok), 0.0)
        at = np.stack([np.arange(5), np.arange(5)], 1)
        np.testing.assert_allclose(mapping.at_hour(at, 2, 3), [2 / 3] * 2)
        with self.assertRaises(ValueError):
            mapping.at_hour(at, -1, 3)

    def test_pack_bound(self) -> None:
        f = np.random.default_rng(222).normal(size=(5, 6))
        q = integrate.decode(integrate.encode(f))
        self.assertLessEqual(abs(q - f).max(), 0.0051)
        with self.assertRaises(ValueError):
            integrate.encode(f * 10000)
        with self.assertRaises(ValueError):
            weights.Gain(np.ones((61, 6, 3), "f"))

    def test_no_source_zero_increment(self) -> None:
        values = np.zeros((200, 4))
        y = np.full(200, 5.0)
        beta = increments.regression(values, y, 4.0, 0.2)
        np.testing.assert_array_equal(beta, 0.0)


class Transport(unittest.TestCase):
    def setUp(self) -> None:
        y, x = np.indices((9, 11), dtype="f")
        mask = np.ones_like(y, bool)
        mesh = SimpleNamespace(
            mask=mask,
            geometry=Geometry.from_centers(-100 + x * 0.7, 45 - y * 0.54, mask),
        )
        self.flow = tr.Flow.build(mesh)
        self.n = mask.size
        self.x = x.ravel()
        ground = np.zeros((21, self.n, 6), "f")
        ground[..., 0] = 1000
        air = np.zeros((21, self.n, 6, 5), "f")
        air[..., 4] = np.array([729, 1500, 3100, 5520, 7150, 9250])
        air[..., 0] = np.array([20, 12, 0, -16, -28, -44])
        air[..., 1] = air[..., 0] - 5
        self.weather = background.Weather(0, ground, air, np.empty(0), np.empty(0))
        self.inc = np.zeros((self.n, 6, 3), "f")

    def test_equal_input_equal_output(self) -> None:
        a = self.inc
        self.weather.air[..., 2] = 10.0
        self.weather.air[..., 3] = 5.0
        self.weather.air[..., 1] -= self.x[None, :, None]
        z = tr.evolve(self.flow, self.weather, a, a, last=4)
        np.testing.assert_array_equal(z.fields, 0.0)

    def test_balanced_lift(self) -> None:
        ok = np.ones((2, 6), bool)
        ok[1, 0:2] = False
        surface = np.array([1000.0, 775.0], "f")
        dp, _ = tr.layers(surface, ok)
        np.testing.assert_allclose(dp.sum(1), surface - 250.0)
        np.testing.assert_array_equal(dp[1, :2], 0.0)
        div = np.array([[-2e-5, -1.0e-5, 0.0, 0.0, 1.0e-5, 2.0e-5]] * 2)
        omega, top = tr.vertical(div, surface, ok)
        self.assertLess(omega[0, 2], 0)
        np.testing.assert_allclose(top, 0, atol=1e-5)
        np.testing.assert_allclose(omega[1, :2], 0)
        np.testing.assert_allclose(tr.vertical(0.0 * div, surface, ok)[0], 0)

    def test_motion_changes_moisture_only_in_joint_arm(self) -> None:
        a = self.inc
        a[..., 1] = 4
        self.weather.air[..., 1] -= self.x[None, :, None] * 1.4
        z = tr.evolve(self.flow, self.weather, a, a, last=1)
        np.testing.assert_array_equal(z.fields[1, ..., 0], 0.0)
        self.assertGreater(z.fields[1, self.n // 2, 2, 1], 0.1)
        np.testing.assert_allclose(z.fields[..., 1], z.fields[..., 2], atol=0.0001)
        np.testing.assert_allclose(z.fields[..., 0], z.fields[..., 5])

    def test_saturation_buried_levels_and_air(self) -> None:
        a = self.inc
        a[..., 0] = 200.0
        self.weather.ground[..., 0] = 800.0
        self.weather.ground[..., 5] = 2150.0
        z = tr.evolve(self.flow, self.weather, a, a, last=4)
        np.testing.assert_array_equal(z.fields[:, :, :2], 0.0)
        state = tr.State.at(self.weather, 0)
        self.assertTrue(
            np.all(
                z.fields[0, ..., 0] * 0.01 * state.sat + state.q <= state.sat + 1.0e-7
            )
        )
        self.assertTrue(np.all(z.fields[0, :, 2:, 0] > 0.0))
        a[..., 0] = -200.0
        z = tr.evolve(self.flow, self.weather, a, a, last=1)
        self.assertGreaterEqual(
            (z.fields[0, ..., 0] * 0.01 * state.sat + state.q).min(), -1.0e-7
        )
