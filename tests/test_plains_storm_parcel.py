"""Verify time and space orientation for two-layer trajectories in FART."""

import unittest

import numpy as np

from scripts.fart_unified import parcel as p
from scripts.fart_unified import parcel_score


class ParcelMotion(unittest.TestCase):
    def setUp(self) -> None:
        self.at = np.array([200, 301])
        self.offset = self.at // 2 * 2 + 1 - p.SIZE
        self.pos = p.centers(self.at, self.offset)
        self.valid = np.ones((80, 80), bool)
        self.x = np.zeros((3, 80, 80, len(p.SOURCE)), dtype="f")
        self.x[..., 4:6] = 0.6

    def test_half_grid_offsets(self) -> None:
        np.testing.assert_array_equal(self.pos[0, 0], [9, 8.5])
        np.testing.assert_array_equal(self.pos[-1, -1], [71, 70.5])
        with self.assertRaises(ValueError):
            p.centers(self.at, self.offset + 2)

    def test_two_hour_translation(self) -> None:
        self.x[..., 0] = 5
        self.x[..., 3] = -5
        x = self.x
        rows, cols = np.indices((80, 80))
        for i in range(3):
            x[i, ..., 4] = 0.5 + (cols - 3 * i) / 300
            x[i, ..., 5] = 0.5 + (rows + 3 * i) / 300
        z, v = p.fields(x, self.valid, self.pos)
        self.assertTrue(v.all())
        np.testing.assert_allclose(z[..., p.NAMES.index("low_along")], 0, atol=1e-6)
        np.testing.assert_allclose(z[..., p.NAMES.index("mid_along")], 0, atol=1e-6)
        np.testing.assert_allclose(z[..., p.NAMES.index("low_fixed")], -0.02, atol=1e-6)
        np.testing.assert_allclose(
            z[..., p.NAMES.index("low_opposite")], -0.04, atol=1e-6
        )
        np.testing.assert_allclose(z[..., p.NAMES.index("mid_fixed")], 0.02, atol=1e-6)

    def test_changing_velocity_and_uncovered_edge(self) -> None:
        v = self.x[..., :2]
        v[1:, ..., 0] = np.array([10, 20])[:, None, None]
        xy, ok = p.trace(v, self.valid, self.pos, -1)
        self.assertFalse(ok[0, 0])
        self.assertTrue(ok[:, 4:].all())
        np.testing.assert_allclose(xy[:, 4:, 0], self.pos[:, 4:, 0] - 12, atol=0.001)
        self.valid[39:42] = False
        z, use = p.fields(self.x, self.valid, self.pos)
        self.assertFalse(use[16].any())
        self.assertTrue((z[~use] == 0).all())
        with self.assertRaises(ValueError):
            p.trace(v, self.valid, self.pos, 0)

    def test_earlier_hours_do_not_change_with_later_fields(self) -> None:
        fields = np.zeros((5, 80, 80, len(p.physics.FEATURES)), "f2")
        a, v = p.sequence(fields, self.valid, self.at, self.offset)
        fields[-1, ..., p.INDEX[4]] = 0.7
        b, w = p.sequence(fields, self.valid, self.at, self.offset)
        np.testing.assert_array_equal(a[:2], b[:2])
        np.testing.assert_array_equal(v, w)
        self.assertGreater(b[-1, ..., p.NAMES.index("low_along")].min(), 0.69)

    def test_equally_weighted_scenes_and_paired_controls(self) -> None:
        a = np.ones((3, 5 + len(p.NAMES)), "d")
        a[:, :4] = [100, 20, 60, 13]
        a[:, 4] = 2
        a[:, 5 + p.NAMES.index("low_along")] = 1.5
        result = parcel_score.detail(a, np.arange(3) * 240)
        self.assertEqual(result["scenes"], 6)
        self.assertEqual(result["covered"], 180)
        self.assertAlmostEqual(result["scores"]["low_along"]["value"], 0.75)
        self.assertAlmostEqual(result["scores"]["low_vs_fixed"]["value"], 0.25)
