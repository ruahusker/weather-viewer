"""Frontogenesis and orientation on a projected grid with pressure surfaces."""

import unittest

import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import storm_axis as fronts


class Fronts(unittest.TestCase):
    def setUp(self) -> None:
        y, x = np.mgrid[-12:13, -12:13].astype("f")
        mask = np.ones(x.shape, bool)
        self.g = Geometry.from_centers(-101 + 0.17 * x, 39.0 - 0.14 * y, mask)
        self.s = Interpolation(mask, (125, 125), 2)
        self.raw = np.zeros((*x.shape, 31), "f")
        self.raw[..., 0] = 1000
        for i in (0, 1, 2, 3, 4):
            u = self.raw[..., 6 + 5 * i : 11 + 5 * i]
            u[..., 0] = x * 0.60
            u[..., 1] = u[..., 0] - 1
            u[..., 2] = -x * 1.4
            u[..., 4] = 850 + 1200 * i

    def test_confluence_normal_to_front(self) -> None:
        o = fronts.Axis.read(self.g, self.raw, self.s)
        self.assertGreater(o.coherence[62, 62], 0.96)
        self.assertGreater(abs(o.cosine[62, 62]), 0.99)
        self.assertGreater(o.forcing[62, 62], 0.4)
        original = np.random.default_rng(4).standard_normal(o.cosine.shape, dtype="f")
        aligned = o.organize(original)
        self.assertTrue(np.isfinite(aligned).all())
        self.assertGreater(
            np.corrcoef(aligned[4:].ravel(), aligned[:-4].ravel())[0, 1], 0.45
        )
        self.assertLess(
            abs(np.corrcoef(aligned[:, 4:].ravel(), aligned[:, :-4].ravel())[0, 1]),
            0.07,
        )
        self.raw[..., 8::5] *= -1
        spreading = fronts.Axis.read(self.g, self.raw, self.s)
        self.assertLess(spreading.forcing[62, 62], -0.4)
        self.assertGreater(abs(spreading.cosine[62, 62]), 0.99)

    def test_mountains_and_homogeneous_air(self) -> None:
        self.raw[..., 0] = 470
        b = fronts.Axis.read(self.g, self.raw, self.s)
        self.assertFalse(b.coherence.any())
        self.assertFalse(b.forcing.any())
        self.raw[..., 0] = 1000
        self.raw[..., 6::5] = 4
        self.raw[..., 7::5] = 4
        c = fronts.Axis.read(self.g, self.raw, self.s)
        self.assertFalse(c.coherence.any())
        self.assertTrue(np.isfinite(c.humidity).all())
