"""Guardrails on following the forecast change in radar support."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.fart_moisture import echo_evolution as ev
from scripts.fart_moisture.margin_national import check
from tests import test_plains_moisture_bands as fixture


class EchoEvolution(unittest.TestCase):
    def setUp(self) -> None:
        f = fixture.BandTests()
        f.setUp()
        self.base = f.base
        self.mask = f.mask
        self.positive = f.moist
        self.negative = f.dry
        t = np.zeros((*self.mask.shape, 8), "f")
        t[:] = [0.41, 0.22, 0.35, 0.19, 0.20, 0.13, 0.78, 0.65]
        self.table = t
        self.context = ev.Context.build(self.positive, t)

    def test_existing_cores_and_domain(self) -> None:
        for tag, rule in ev.designs().items():
            with self.subTest(rule=tag):
                for lead in (13, 36, 60):
                    out = rule.apply(self.context, lead)
                    check(out, self.base, self.mask)
                    self.assertEqual(out.dtype, np.float32)
                    self.assertTrue((out[self.mask] < 5).any())

    def test_no_transition_reduces_to_physical_case(self) -> None:
        other = ev.Context.build(self.positive, self.table * 0.5)
        rule = ev.designs()["direct"]
        np.testing.assert_array_equal(
            rule.apply(self.context, 44), rule.apply(other, 44)
        )
        v = ev.designs()["joint"]
        self.assertGreater(
            (v.apply(self.context, 44) >= 20).sum(), (v.apply(other, 44) >= 20).sum()
        )

    def test_positive_support_and_weakening_areas(self) -> None:
        loss = ev.Context.build(self.negative, self.table)
        r = ev.Response()
        self.assertGreater(
            (r.apply(self.context, 48) >= 20).sum(), (r.apply(loss, 48) >= 20).sum()
        )
        with self.assertRaises(ValueError):
            ev.Context.build(self.negative, self.table[..., 4:])
        with self.assertRaises(ValueError):
            replace(r, thermal=-0.1)
        with self.assertRaises(ValueError):
            r.apply(loss, 61)
