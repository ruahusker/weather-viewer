"""Vibe publishing tests for the extended simulated reflectivity forecast."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pipeline.plains import publish, render, streaming
from pipeline.plains.products import EVOLVING_RADAR


class EchoPublishingTests(unittest.TestCase):
    def test_extended_composite_fades_weak_colors_only(self) -> None:
        values = np.array([-32, 5, 7, 10, 14, 35], dtype=np.float32)
        with patch.object(render, "mask", return_value=np.ones((2, 3), bool)):
            for lead in (13, 17, 60):
                opacity = render.echo_opacity("reflectivity", values, lead, None)
                self.assertEqual(opacity[0], 0)
                self.assertTrue((np.diff(opacity[:5]) > 0).all())
                np.testing.assert_array_equal(opacity[4:], [1, 1])
            for name, lead in (("reflectivity", 12), ("base_echo", 1), ("refl_1km", 2)):
                np.testing.assert_array_equal(render.echo_opacity(name, values, lead, None), values >= 5)

    def test_no_coverage_mask_for_forecasts(self) -> None:
        mask = np.ones((40, 40), bool)
        values = np.full(mask.sum(), -32, "f")
        values[0] = 26
        with patch.object(render, "mask", return_value=mask):
            a = render.echo_opacity("base_echo", values, 1, np.full_like(values, np.nan))
            self.assertEqual(a[0], 1)
            self.assertFalse(a[1:].any())
            measured = render.echo_opacity("base_echo", values, 0, None)
            self.assertLess(measured[0], a[0])

    def test_absent_observation_allowed_only_in_full_domain_forecast(self) -> None:
        writer = SimpleNamespace(horizon=84, simulated_echoes=True, hours={})
        with patch.multiple(publish, SURFACE=(), ALOFT=(), DIAGNOSTICS=()):
            publish.validate_cycle(Path("."), writer, evolving=True, through=0)
            for key in EVOLVING_RADAR:
                writer.hours[key] = list(range(1, 13))
            publish.validate_cycle(Path("."), writer, evolving=True, through=12)
            writer.simulated_echoes = False
            with self.assertRaises(ValueError):
                publish.validate_cycle(Path("."), writer, evolving=True, through=12)
            writer.simulated_echoes = True
            writer.hours["reflectivity"].remove(4)
            with self.assertRaises(ValueError):
                publish.validate_cycle(Path("."), writer, evolving=True, through=12)

    def test_simulation_diagnostics_follow_the_available_hours(self) -> None:
        stats = {"echo_simulation": {"1": 1, "2": 2}, "echo_abi": {"coverage": 1}}
        self.assertEqual(
            streaming.released_observations(stats, 1),
            {"echo_simulation": {"1": 1}, "echo_abi": {"coverage": 1}},
        )
        self.assertIn("2", stats["echo_simulation"])

    def test_refl_gen_extends_reflectivity_and_precip_type_to_60(self) -> None:
        hours = {
            "base_echo": list(range(13)),
            "refl_1km": list(range(13)),
            "reflectivity": list(range(61)),
            "precip_type": list(range(61)),
        }
        writer = SimpleNamespace(horizon=84, simulated_echoes=True, hours=hours)
        with patch.multiple(publish, SURFACE=(), ALOFT=(), DIAGNOSTICS=(), PARAMETERS=(), assets=lambda *a, **k: None):
            publish.validate_cycle(Path("."), writer, evolving=True, refl_gen=True, through=13)
            publish.validate_cycle(Path("."), writer, evolving=True, refl_gen=True, through=60)
            publish.validate_cycle(Path("."), writer, evolving=True, refl_gen=True, through=None)
            with self.assertRaises(ValueError):
                publish.validate_cycle(Path("."), writer, evolving=True, refl_gen=False, through=13)
            bad = dict(hours, precip_type=[h for h in hours["precip_type"] if h != 13])
            writer_bad = SimpleNamespace(horizon=84, simulated_echoes=True, hours=bad)
            with self.assertRaises(ValueError):
                publish.validate_cycle(Path("."), writer_bad, evolving=True, refl_gen=True, through=13)
