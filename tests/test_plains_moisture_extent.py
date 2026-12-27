"""The late-hour envelope operates within the same FART echo field."""

import unittest
from dataclasses import replace

import numpy as np

from scripts.fart_moisture import echo_extent as mod
from scripts.fart_moisture.margin_national import check
from tests import test_plains_moisture_evolution as fixture


class EnvelopeTest(unittest.TestCase):
    def setUp(self) -> None:
        c = fixture.EchoEvolution()
        c.setUp()
        self.data = c
        self.ctx = c.context

    def test_storm_intensity_and_support(self) -> None:
        for name, variant in mod.designs().items():
            with self.subTest(variant=name):
                for h in (13, 24, 60):
                    stage = variant.response.apply(self.ctx, h)
                    out = variant.apply(self.ctx, h)
                    check(out, self.data.base, self.data.mask)
                    if h >= 23:
                        np.testing.assert_array_less(out, stage + 0.0001)
                        self.assertLessEqual((out >= 20).sum(), (stage >= 20).sum())
                    self.assertGreater((out >= 5).sum(), 0)

    def test_online_frame_and_determinism(self) -> None:
        option = mod.designs()["narrow"]
        fresh = option.apply(self.ctx, 31)
        option.apply(self.ctx, 30)
        np.testing.assert_array_equal(fresh, option.apply(self.ctx, 31))
        with self.assertRaises(ValueError):
            replace(option, scale=0.0)
        with self.assertRaises(ValueError):
            option.apply(self.ctx, 12)

    def test_national_uses_no_second_generator(self) -> None:
        c = self.ctx
        st = c.ribbon.state
        s = st.structure
        unused = np.full_like(s.sharp, np.nan)
        state = replace(
            st, structure=replace(s, sharp=unused, organized=unused, anomaly=unused)
        )
        alternate = replace(c, ribbon=replace(c.ribbon, state=state))
        for rule in mod.designs().values():
            np.testing.assert_array_equal(rule.apply(c, 44), rule.apply(alternate, 44))
