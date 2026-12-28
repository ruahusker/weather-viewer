"""Checks for the full-domain private 18Z agent trial."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from scripts.fart_agent import continental as c
from scripts.fart_agent import environment as env
from scripts.fart_agent import files as f
from scripts.fart_agent import footprint, motion, national_issue
from scripts.fart_agent import national_packet as n
from scripts.fart_agent import national_water as w


class Geometry(TestCase):
    def test_preserve_observed_rates(self) -> None:
        v = np.full((131, 150), np.nan, "f")
        v[:, 0:30] = 2
        v[:20, 10:25] = 0
        q = c.extend(v)
        np.testing.assert_array_equal(q[:, :30], v[:, :30])
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue((q >= 0).all())
        self.assertGreater(q[95, 40], q[95, 65])
        self.assertLess(q[95, -1], 0.05)
        with self.assertRaises(ValueError):
            c.extend(v[:, 50:])

    def test_rectangular_pressure_projection(self) -> None:
        vector = np.ones((2, 109, 138), dtype="f")
        vector[0] *= 18
        vector[1] *= -12
        all_cells = np.s_[:, :]
        np.testing.assert_allclose(c.project(vector, all_cells), vector, atol=1e-4)
        with self.assertRaises(ValueError):
            c.project(vector[0], all_cells)
        self.assertLessEqual(np.hypot(*c.project(vector * 30, all_cells)).max(), 85.001)

    def test_conversion_coordinates(self) -> None:
        sites = np.array(
            [[f.PAD + 10 - footprint.X0, f.PAD + 25 - footprint.Y0, 7, 0, 1]], "f"
        )
        data = {"station": sites, "sounding": sites}
        a, b = c.locate(data)
        np.testing.assert_array_equal(a[0], [f.PAD + 10, f.PAD + 25, 7, 0, 1])
        np.testing.assert_array_equal(a, b)
        self.assertNotEqual(a[0, 0], sites[0, 0])

    def test_match_regional_observation_analysis(self) -> None:
        rng = np.random.default_rng(14)
        z = rng.uniform(0, f.SIZE, size=(30, 2))
        v = rng.normal(size=30)
        v[10] = np.nan
        a = c.Interpolate((f.SIZE, f.SIZE))
        np.testing.assert_allclose(
            env.field(z, v, 8, 8), a.field(z, v, 8, 8), rtol=0, atol=2e-6
        )
        np.testing.assert_allclose(
            env.field(z, -v, 8, 8), a.field(z, -v, 8, 8), rtol=0, atol=2e-6
        )


class Decisions(TestCase):
    def setUp(self) -> None:
        self.grid = {
            "active": np.ones((96, 124), bool),
            "radar": np.full((1, 1, 96 + 2 * f.PAD, 124 + 2 * f.PAD), 20, dtype="f"),
        }
        self.band = {
            "name": "Measured",
            "width_km": 65,
            "center": [18, 25],
            "evidence": "Strong measured band. Use a local adjustment.",
            "hours": [[9, 12, 1.25]] * 4,
        }
        self.packet = {"issue": n.STAMP, "observations": "0" * 64, "bands": [self.band]}

    def test_validation(self) -> None:
        for key, value in (
            ("hours", [[14, 9, 1]] * 4),
            ("hours", [[8, 1, 1.9]] * 4),
            ("center", [130, 130]),
            ("width_km", 270),
            ("evidence", "none"),
        ):
            with self.assertRaises(ValueError):
                w.validate(
                    dict(self.packet, bands=[dict(self.band, **{key: value})]),
                    n.STAMP,
                    "0" * 64,
                    self.grid,
                )
        with self.assertRaises(ValueError):
            w.validate(self.packet, n.STAMP, "a" * 64, self.grid)
        self.grid["radar"].fill(np.nan)
        with self.assertRaises(ValueError):
            w.validate(self.packet, n.STAMP, "0" * 64, self.grid)

    def test_local_influence_and_divergence(self) -> None:
        b = w.validate(self.packet, n.STAMP, "0" * 64, self.grid)
        form = self.grid["radar"].shape[2:]
        velocity, factor = w.changes(b, form, 2)
        i, j = f.PAD + 25, f.PAD + 18
        np.testing.assert_allclose(velocity[:, i, j], [9, 12], atol=1e-5)
        self.assertEqual(factor[i, j], 1.25)
        self.assertEqual(factor[0, 0], 1.0)
        self.assertEqual(np.abs(velocity[:, 0, 0]).sum(), 0)
        divergence = np.gradient(velocity[0], axis=1) + np.gradient(velocity[1], axis=0)
        self.assertLess(np.abs(divergence).max(), 1e-5)
        velocity, factor = w.changes([*b, *b], form, 4)
        self.assertLessEqual(np.hypot(*velocity).max(), 15.0001)
        self.assertLessEqual(factor.max(), 1.25001)
        with self.assertRaises(ValueError):
            w.changes(b, form, 0)


class Clock(TestCase):
    def test_registration_deadline(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            with patch.object(national_issue, "datetime") as dt:
                dt.now.return_value = n.START
                with self.assertRaises(ValueError):
                    national_issue.register(path)
                dt.now.return_value = n.START - timedelta(minutes=3)
                pin = national_issue.register(path)
            national_issue.check_plan(path, pin)
            with self.assertRaises(ValueError):
                national_issue.check_plan(path, "f" * 64)

    def test_forward_data_cutoff(self) -> None:
        with patch.object(n, "datetime") as current:
            for instant in (n.START, n.END, n.VALID[0]):
                current.now.return_value = instant
                with self.assertRaises(ValueError):
                    n.clock()
            current.now.return_value = n.START + timedelta(minutes=24)
            self.assertEqual(n.clock(), current.now.return_value)
        with self.assertRaises(ValueError):
            n.radar(Path("no-forecasts"), n.VALID[0], np.ones((3, 4), bool))


class Physics(TestCase):
    def test_water_on_rectangular_grid(self) -> None:
        size = (2 * f.PAD + 8, 2 * f.PAD + 17)
        v = np.ones(size, "f")
        wind = np.stack((v * 4, v * -7))
        air = env.Air(
            v * 2,
            v,
            -0 * v + 990,
            v * 100,
            0 * v,
            v * 0.95,
            v * 20,
            wind,
            wind,
            0 * v,
            0 * v,
            wind * 0,
            0 * v,
        )
        echo = motion.Echo(v * 0.6, v * 0.4, wind, v, v * 0, v > 0, wind)
        active = np.ones((8, 17), bool)
        active[:2, :3] = False
        fields, stats = w.advance(active, (air, echo, v, 33), [])
        self.assertEqual(fields["temp_c"].shape, (4, 130))
        self.assertTrue((fields["total_mm"][-1] > 0).all())
        self.assertTrue(all(row["residual"] < 1.0e-7 for row in stats["steps"]))
        self.assertTrue((fields["coverage"] > 0.999).all())
        fields["total_mm"][3, 8] += 1
        with self.assertRaises(ValueError):
            w.validate_fields(fields, 130)
        with self.assertRaises(ValueError):
            national_issue.validate(stats)
