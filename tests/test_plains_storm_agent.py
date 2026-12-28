"""Numerical, provenance and isolation tests for a single agent experiment."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.fart_agent import (
    choices,
    environment,
    files,
    issue,
    motion,
    packet,
    transport,
    water,
)


class PrimaryInputs(unittest.TestCase):
    def test_geometry_and_motion_conventions(self) -> None:
        self.assertEqual(files.window(192), (slice(272, 464), slice(1456, 1648)))
        with self.assertRaises(ValueError):
            files.initial("2026122818")
        pts = np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]], "f")
        winds = packet.winds(np.tile([1, 0, 10, 20], (2, 1)), pts, 1.0)
        np.testing.assert_array_equal(winds, [[10, -20], [20, 10]])
        with self.assertRaises(ValueError):
            packet.select(np.full((480, 480), np.nan))

    def test_pressure_column_below_terrain_and_saturation(self) -> None:
        sfc = np.array([2.0, 2.0, 0.0, 0.0, 1013.0])[:, None, None]
        single = np.zeros((1, 1))
        upper = np.array(
            [
                [25, 25, 50, 30, 700],
                [1, 1, 5, -5, 1400],
                [-6, -6, 5, -5, 3000],
                [-22, -22, 5, -5, 5500],
            ]
        )[:, :, None, None]
        p, w, m, rh, steer, low = environment.column(single + 1100, sfc, upper)
        self.assertLess(p.item(), 925.0)
        self.assertEqual(w.item(), 1)
        self.assertGreater(m.item(), 0.0)
        self.assertAlmostEqual(rh.item(), 1.0)
        self.assertAlmostEqual(steer[1].item(), -5.0)
        self.assertLess(low[0].item(), 2)
        bad = upper.astype(float)
        bad[3] = np.nan
        with self.assertRaises(ValueError):
            environment.column(single, sfc, bad)

    def test_optical_match_and_missing_support(self) -> None:
        rng = np.random.default_rng(725)
        target = rng.uniform(0, 45, (64, 64)).astype("f")
        old = np.full((128, 128), np.nan, "f")
        old[36:100, 27:91] = target
        prior = np.zeros(2)
        match, quality = motion.correlate(old, target, prior)
        np.testing.assert_array_equal(match, [15, -12])
        self.assertGreater(quality, 0.9)
        old[:] = np.nan
        _, quality = motion.correlate(old, target, prior)
        self.assertEqual(quality, 0)
        with self.assertRaises(ValueError):
            motion.supported(old)

    def test_rate_and_observed_clear(self) -> None:
        levels = np.array([-32.0, 5.0, 20.0, 30.0, 40.0, 51.0])
        np.testing.assert_allclose(
            motion.intensity(motion.rain(levels)), levels, atol=1.0e-5
        )
        self.assertTrue(np.isnan(motion.rain(np.array([np.nan]))[0]))
        with self.assertRaises(ValueError):
            motion.intensity(np.array([-1.0]))


class WaterEquations(unittest.TestCase):
    def test_fallout_and_water_conservation(self) -> None:
        rng = np.random.default_rng(832)
        for _ in range(12):
            s = water.State(*rng.uniform(0, 10, (3, 15, 13)))
            new, fall = water.advance(
                s, rng.uniform(0, 1000, (15, 13)), rng.uniform(0, 1, (15, 13)), water.DT
            )
            np.testing.assert_allclose(s.total(), new.total() + fall, atol=1.0e-10)
            for v in [new.vapor, new.high, new.low, fall]:
                self.assertGreaterEqual(v.min(), 0)
        state = water.State(
            np.array([5.0]), np.array([water.UPPER]), np.array([water.LOWER])
        )
        new, fall = water.advance(state, np.ones(1), np.ones(1), water.DT)
        self.assertAlmostEqual(fall.item(), water.DT)
        self.assertAlmostEqual(new.low.item(), water.LOWER)

    def test_splat_center_and_fractional_offset(self) -> None:
        water_mm = np.array([1.0, 3.0])
        z = water.deposit(np.array([150.0, 151.5]), np.array([150.0, 151.5]), water_mm)
        self.assertAlmostEqual(z.sum(), 4.0)
        self.assertEqual(z[6, 6], 1.0)
        self.assertEqual(z[8, 8], 0.75)

    def test_nondissipative_uniform_projection(self) -> None:
        v = np.full((files.SIZE, files.SIZE), 11, dtype="f")
        wind = np.stack((v, v * -1.5))
        proj = transport.nondivergent(wind)
        np.testing.assert_allclose(proj, wind, atol=1.0e-5)
        x, y = environment.coordinates()
        xx, yy = transport.trajectory(proj, np.zeros(2), x, y, 0, 1.0)
        np.testing.assert_allclose(xx, x + 11 / 3, atol=4.0e-5)
        np.testing.assert_allclose(yy, y - 5.5, atol=4.0e-5)

    def test_flow_positivity_and_boundary(self) -> None:
        rng = np.random.default_rng(615)
        q = rng.uniform(0, 20, (34, 30))
        flow = transport.Flux.create(rng.uniform(-180, 180, (2, *q.shape)), q, water.DT)
        self.assertGreater(flow.steps, 1)
        other, net = flow.step(q)
        self.assertGreaterEqual(other.min(), 0)
        self.assertAlmostEqual(other.sum() - q.sum(), net, places=8)
        still = transport.Flux.create(np.zeros((2, *q.shape)), q, water.DT)
        np.testing.assert_array_equal(still.step(q)[0], q)

    def test_competing_particles_cannot_overdraw(self) -> None:
        q = np.ones((8, 8))
        x = q * 3.25
        x[0, :] = -1
        coupling = transport.Exchange.make(x, q * 4.25)
        remaining, actual = coupling.take(q, q, 200 * q)
        self.assertAlmostEqual(actual.sum(), 4.0)
        self.assertAlmostEqual(actual.sum() + remaining.sum(), q.sum())
        self.assertEqual(actual[0].sum(), 0.0)
        self.assertGreaterEqual(remaining.min(), 0.0)
        self.assertAlmostEqual(coupling.scatter(q).sum(), 56.0)


class AgentDecisionTests(unittest.TestCase):
    def test_bounded_and_observed(self) -> None:
        radar = np.full((files.SIZE, files.SIZE), 32.0)
        band = {
            "name": "front",
            "center": [83, 72],
            "width_km": 100,
            "evidence": "A test echo with continuity at issue.",
            "hours": [[2.5, 2, 1.3]] * 4,
        }
        a = choices.parse(band, radar)
        base = choices.apply([], 1)
        self.assertEqual(base[2].min(), 1)
        changed = choices.apply([a, a], 4)
        self.assertLessEqual(changed[2].max(), 1.301)
        self.assertGreater(changed[0].max(), 0.0)
        for invalid in (
            dict(band, hours=[[30, 0, 1]] * 4),
            dict(band, hours=[[1.0, 0.0, np.nan]] * 4),
            dict(band, width_km=24),
            dict(band, code="a"),
        ):
            with self.assertRaises(ValueError):
                choices.parse(invalid, radar)
        with self.assertRaises(ValueError):
            choices.parse(band, radar * 0)
        with self.assertRaises(ValueError):
            choices.validate(
                {"issue": files.DRESS, "observations": "x" * 64, "bands": [band, band]},
                files.DRESS,
                "x" * 64,
                radar,
            )

    def test_immutable_evidence_and_repeated_keys(self) -> None:
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "item.json"
            sig = files.record(p, {"v": 4})
            self.assertEqual(files.check(p, sig)["v"], 4)
            with self.assertRaises(ValueError):
                files.record(p, {"v": 5})
            p.write_text('{"a":1,"a":2}')
            with self.assertRaises(ValueError):
                issue.load_decisions(p)
            with self.assertRaises(ValueError):
                files.check(p, sig)
