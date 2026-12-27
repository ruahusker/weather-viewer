"""Geographic and terrain checks on the late-hour echo experiment."""

import unittest

import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry
from scripts.fart_moisture import spatial_air as a


class SpatialFields(unittest.TestCase):
    def setUp(self) -> None:
        z = np.zeros((27, 29), "f")
        w = z + 1 / 15000.0
        self.geo = Geometry(w, z, z, -w, z, z, np.ones_like(z, bool))
        self.x = np.zeros((*z.shape, 31), "f")
        self.x[:, :, :6] = [1000, 18, 13, 8, 5, 160]
        for i, h in enumerate(a.HEIGHTS):
            self.x[..., 6 + 5 * i : 11 + 5 * i] = [5 - i, 3 - i, 0, 0, h]

    def test_no_influence_from_mountain_levels(self) -> None:
        self.x[..., 0] = 750
        self.x[..., 5] = 2100
        base, paths = a.fields(self.geo, self.x, self.x, self.x)
        self.x[..., 6:16] = np.nan
        test, other = a.fields(self.geo, self.x, self.x, self.x)
        np.testing.assert_array_equal(test, base)
        np.testing.assert_array_equal(paths, other)
        self.assertTrue(np.all(paths[..., : 2 * len(a.PARCEL)] == 0))
        self.assertTrue(np.all(paths[..., 2 * len(a.PARCEL)] == 1))

    def test_flow_follows_grid_and_rejects_empty_paths(self) -> None:
        y, x = np.indices(self.x.shape[:2])
        # Moving two grid cells east and one north in an hour. Along its path
        # the temperature is constant even though the local temperature falls.
        self.x[..., 8] = 30000.0 / (KNOT * 3600.0)
        self.x[..., 9] = 15000.0 / (KNOT * 3600.0)
        self.x[..., 6] = x + y
        new = self.x.copy()
        new[..., 6] -= 1
        _, v = a.fields(self.geo, self.x, self.x, new)
        self.assertEqual(v[10, 10, 0], 1)
        self.assertAlmostEqual(v[10, 10, 1], 0)
        self.assertEqual(v[10, 0, 0], 0)
        self.x[11, 8, 0] = 900.0
        _, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((v[10, 10, : len(a.PARCEL)] == 0).all())

    def test_saturation_approach_and_tendency(self) -> None:
        new = self.x.copy()
        new[..., 6] = 2
        new[..., 7] = 2
        profile, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((v[..., 1] == -1.5).all())
        self.assertTrue((v[..., 3] > 0).all())
        self.assertTrue((v[..., 4] > 0).all())
        self.assertTrue(np.isfinite(profile).all())
        self.geo.mask[:2, :] = False
        new[:2, :] = np.nan
        profile, v = a.fields(self.geo, self.x, self.x, new)
        self.assertTrue((profile[:2] == 0).all())
        self.assertTrue((v[:2] == 0).all())

    def test_does_not_use_buried_motion_or_estimated_display_layers(self) -> None:
        lon = self.x[..., 0] * 0 - 90
        mask = np.zeros_like(lon, bool)
        fine = self.x[..., :14].copy()
        x = a.point(fine, lon, 497000, 24, mask)
        fine[..., 7:12] = np.nan
        np.testing.assert_array_equal(x, a.point(fine, lon, 497000, 24, mask))
