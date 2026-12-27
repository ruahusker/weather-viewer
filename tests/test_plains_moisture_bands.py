"""Late-hour band experiments must preserve existing cores and valid coverage."""

import unittest
from dataclasses import replace

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_moisture import storm_axis, storm_synthesis
from scripts.fart_moisture import storm_bands as bands
from scripts.fart_moisture.margin_national import check


class BandTests(unittest.TestCase):
    def setUp(self) -> None:
        shape = (105, 100)
        x = np.ones(shape, "f")
        self.mask = x.astype(bool)
        self.mask[:11] = False
        self.mask[50:65, 21:29] = False
        self.base = np.full(shape, CLEAR_DBZ, "f")
        self.base[13:57, 45:50] = 17.2
        self.base[32:34, 48:60] = 34.97
        self.base[44:53, 54:58] = 35.0
        self.base[73, 56] = 59.05
        self.raw = self.base.copy()
        n = np.random.default_rng(121).standard_normal(shape, dtype="f")
        env = np.zeros((*shape, 5), "f")
        env[:] = [0.05, 0.005, 0, 77, 0]
        cover = np.zeros((*shape, 8), "f")
        cover[:] = [0.386, 0.205, 0.035, 0, 0.632, 0.377, 0.089, 0]
        self.s = storm_synthesis.State.compute(
            self.mask,
            env,
            n,
            self.base,
            cover,
            np.zeros((*shape, 4), "f"),
            np.zeros((*shape, 2), "f"),
        )
        self.pos = storm_axis.Axis(x, 0 * x, x, 0.74 * x, 0.71 * x)
        self.neg = replace(self.pos, forcing=-self.pos.forcing)
        self.moist = bands.Band.build(self.s, self.base, self.pos)
        self.dry = bands.Band.build(self.s, self.base, self.neg)

    def test_full_domain_and_packed_core_invariant(self) -> None:
        for key, experiment in bands.designs().items():
            for lead in (13, 36, 60):
                with self.subTest(method=key, lead=lead):
                    candidate = experiment.apply(self.moist, lead)
                    check(candidate, self.base, self.mask)
                    self.assertEqual(candidate.dtype, np.float32)
                    self.assertGreater(np.count_nonzero(candidate >= 20), 36)
                    self.assertTrue((candidate == CLEAR_DBZ).any())
                    self.assertTrue((candidate[self.mask] < 5).any())
                    np.testing.assert_array_equal(self.raw, self.base)

    def test_convergence_and_neutral_control(self) -> None:
        experiment = bands.designs()["thermal"]
        increase = experiment.apply(self.moist, 48)
        decrease = experiment.apply(self.dry, 48)
        self.assertGreater((increase >= 20).sum(), (decrease >= 20).sum())
        self.assertGreater((increase >= 5).sum(), (decrease >= 5).sum())
        neutral = bands.designs()["omit"]
        np.testing.assert_array_equal(
            neutral.apply(self.moist, 48), neutral.apply(self.dry, 48)
        )

    def test_one_base_generator_and_one_valid_time(self) -> None:
        # Fields other than the public base from the old generator are
        # available only in research patches. None can affect the new map.
        s = self.s.structure
        junk = np.full_like(self.base, 30)
        alternate = replace(
            self.s, structure=replace(s, anomaly=junk, sharp=junk, organized=junk)
        )
        ribbon = bands.Band.build(alternate, self.base, self.pos)
        experiment = bands.Bands()
        np.testing.assert_array_equal(
            experiment.apply(self.moist, 24), experiment.apply(ribbon, 24)
        )
        for lead in (12, 61):
            with self.assertRaises(ValueError):
                experiment.apply(ribbon, lead)
        with self.assertRaises(ValueError):
            bands.Band.build(alternate, self.base[:-1], self.pos)
        with self.assertRaises(ValueError):
            bands.Bands(organize=1.01)

    def test_dry_air_does_not_create_a_front(self) -> None:
        empty = np.full_like(self.base, CLEAR_DBZ)
        barren = replace(self.s, cover=self.s.cover * 0)
        ribbon = bands.Band.build(barren, empty, self.pos)
        for experiment in bands.designs().values():
            np.testing.assert_array_equal(experiment.apply(ribbon, 60), empty)
