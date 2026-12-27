"""Check steering, terrain exclusion and time split in the FART lifetime study."""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import physics, predict
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.rain_samples import timestamp


class Physics(unittest.TestCase):
    def setUp(self) -> None:
        z = np.zeros((25, 25), "f")
        scale = z + 1 / 15000.0
        ok = np.ones_like(z, dtype=bool)
        self.g = Geometry(scale, z, z, -scale, z, z, ok)
        self.s = Interpolation(ok, (128, 128), 4)
        self.point = np.zeros((25, 25, len(air.LOCAL)), "f")
        self.profiles = np.zeros((25, 25, air.PROFILE_COUNT), "f")
        self.profiles[..., 0] = 1.0
        self.level = self.profiles[..., len(air.SURFACE) :].reshape(
            25, 25, 5, len(air.COLUMN)
        )
        self.level[..., 0] = 1.0
        self.level[..., 3] = 1.0

    def calculate(self) -> physics.Inputs:
        return physics.compute(self.profiles, self.point, self.g, self.s)

    def test_sign_and_stencil(self) -> None:
        a = self.calculate()
        np.testing.assert_allclose(a.cells[..., 0], 30 * 1.852 * 0.83 / 3, rtol=1e-5)
        np.testing.assert_allclose(a.cells[..., 1], 0)
        j = physics.COLUMNS.index("flow_into_drier_air")
        self.level[:, 13:, :, 2] = 2.0
        b = self.calculate()
        self.assertGreater(b.features[12, 12, j], 1.0)
        self.assertEqual(b.features[12, -1, j], 0.0)
        self.level[..., 3] *= -1
        c = self.calculate()
        self.assertLess(c.features[12, 13, j], -1.0)
        self.assertEqual(c.features[12, 0, j], 0.0)

    def test_excludes_masked_levels_and_auxiliary_predictions(self) -> None:
        self.level[..., :3, 0] = 0.0
        a = self.calculate()
        self.level[..., :3, 1:] = 4.0
        self.point[..., 10:] = 2.0
        b = self.calculate()
        np.testing.assert_array_equal(a.cells, b.cells)
        np.testing.assert_array_equal(a.features, b.features)
        self.assertTrue(np.isfinite(a.features).all())

    def test_alignment_of_third_and_fifth_pixel(self) -> None:
        a = self.calculate()
        self.s = Interpolation(self.g.mask, (125, 125), 2)
        b = self.calculate()
        np.testing.assert_allclose(a.features, b.features, rtol=1e-6)
        self.s = Interpolation(self.g.mask, (125, 125), 0)
        with self.assertRaises(ValueError):
            self.calculate()

    def test_week_boundary_is_assigned_by_last_scan(self) -> None:
        t = timestamp(2025) + 28 * 24
        first = {"valid": t - 1, "offset": 0}
        last = {"valid": t, "offset": 1}
        self.assertEqual(predict.key(first, True), predict.key(last, True))
        self.assertEqual(predict.key(first, True), 1)
        with self.assertRaises(ValueError):
            predict.key(last, False)
        later = {"valid": timestamp(2026), "offset": 1}
        self.assertEqual(predict.key(later, False), -1)
        with self.assertRaises(ValueError):
            predict.key(later, True)


if __name__ == "__main__":
    unittest.main()
