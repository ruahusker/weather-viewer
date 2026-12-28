"""Bounded wind placement and local forecast wet growth safeguards."""

import unittest

import numpy as np

from scripts.fart_unified import choices
from scripts.fart_unified import nearby_flow as flow
from scripts.fart_unified import nearby_maps as maps


class TestLocalWind(unittest.TestCase):
    def setUp(self) -> None:
        self.p = np.zeros((128, 128), "f")
        self.mask = np.ones_like(self.p, bool)
        self.v = np.zeros((32, 32, 2), "f")
        self.valid = np.ones((32, 32), bool)

    def test_changes_only_weak_increases_in_growing_area(self) -> None:
        b = self.p.copy()
        b[2, 2] = 38
        b[26:56, 21:52] = 21
        g = b.copy()
        g[21:48, 52:78] = 20.1
        g[10, 9] = 5
        out = flow.limit(b, g, self.mask, 38)
        self.assertLess(np.count_nonzero(out >= 20), np.count_nonzero(g >= 20))
        self.assertTrue(np.all(out <= g))
        self.assertTrue(np.all(g - out <= flow.LIMIT + 1e-5))
        self.assertTrue(np.all(out >= b))
        np.testing.assert_array_equal(g[g == b], out[g == b])
        np.testing.assert_array_equal(out >= 5, g >= 5)
        with self.assertRaises(ValueError):
            flow.limit(b, g, self.mask, 15)
        self.mask[40, 66] = False
        with self.assertRaises(ValueError):
            flow.limit(b, g, self.mask, 55)

    def test_no_adjustment_in_contracting_rain(self) -> None:
        base = self.p + 22
        np.testing.assert_array_equal(
            flow.limit(base, self.p + 16, self.mask, 40), self.p + 16
        )
        base[64, 64] = 19
        small = self.p + 22
        np.testing.assert_array_equal(flow.limit(base, small, self.mask, 44), small)
        small[64, 64] = 35
        with self.assertRaises(ValueError):
            flow.limit(base, small, self.mask, 44)

    def test_earlier_wind_field_and_time_order(self) -> None:
        x = np.zeros((2, 128, 128), "u1")
        x[0, 64, 64] = 80
        x[0, 59:70, 39:50] = 100
        x[1, 59:70, 49:60] = 99
        self.v[..., 0] = 10
        ok, score = flow.history(x, self.mask, self.v, self.valid)
        self.assertTrue(ok[64, 64])
        self.assertEqual(score["wind"][64, 64], 1.0)
        self.assertEqual(score["recent"][64, 64], 1.0)
        # One t-2 echo and one t-1 column touch the stationary window.
        self.assertAlmostEqual(score["still"][64, 64], (1 + 2 * 11) / (3 * 121))
        x[1] = 0
        ok, score = flow.history(x, self.mask, self.v, self.valid)
        self.assertAlmostEqual(score["recent"][64, 64], 1 / 3, places=6)
        self.assertFalse(ok[63, 63])

    def test_no_fabricated_coverage(self) -> None:
        x = np.full((2, 128, 128), 80, "u1")
        self.v[..., 0] = 10
        ok, _ = flow.history(x, self.mask, self.v, self.valid)
        self.assertFalse(ok[64, 24])
        self.assertTrue(ok[64, 25])
        self.valid[:] = False
        self.v[:] = 0
        ok, _ = flow.history(x, self.mask, self.v, self.valid)
        self.assertFalse(ok.any())
        x[0, 7, 42] = 255
        with self.assertRaises(ValueError):
            flow.history(x, self.mask, self.v, self.valid)

    def test_nearby_moves_are_unique_and_conservative(self) -> None:
        x = self.p.copy()
        x[41, 61:64] = [21, 18, 17]
        x[80, 44] = 13
        x[98, 44] = 24
        x[41, 64] = 37
        r = self.p.copy()
        r[41, 62] = 1
        r[41, 63] = 0.65
        r[80, 44] = 1
        out, stats = flow.exchange(x, self.mask, r)
        self.assertEqual(stats[2], 1)
        self.assertEqual(stats[3], 1)
        self.assertEqual(out[41, 62], 21)
        self.assertEqual(out[41, 61], 18)
        self.assertEqual(out[98, 44], 24)
        self.assertEqual(out[41, 64], 37)
        np.testing.assert_array_equal(np.sort(out.ravel()), np.sort(x.ravel()))
        np.testing.assert_array_equal(flow.exchange(x, self.mask, self.p)[0], x)

    def test_stable_tie_order(self) -> None:
        x = self.p.copy()
        x[0, :3] = [18, 21, 18]
        r = self.p.copy()
        r[0, :3] = [1, 0, 1]
        out, _ = flow.exchange(x, self.mask, r)
        self.assertEqual(out[0, 0], 21)
        self.assertEqual(out[0, 2], 18)

    def test_crop_invariance_and_offset(self) -> None:
        rng = np.random.default_rng(25)
        x = rng.uniform(3, 40, self.p.shape).astype("f")
        r = rng.uniform(0, 1, x.shape).astype("f")
        mask = rng.uniform(0, 1, x.shape) < 0.23
        out, _ = flow.exchange(x, mask, r)
        changes = maps.border(x, mask, r, out)
        self.assertEqual(changes[-1, -1], 0)
        rolled = [np.roll(z, 7, axis=1) for z in (x, mask, r)]
        shifted = flow.exchange(*rolled)[0]
        a = np.s_[:, flow.HALO : -flow.HALO - 7]
        np.testing.assert_array_equal(out[a], np.roll(shifted, -7, axis=1)[a])

    def test_all_methods_and_protection(self) -> None:
        h = np.array([13, 14, 15, 35, 36, 37])
        b = np.repeat(self.p[None], len(h), axis=0)
        b[:, 60:68, 62:65] = 21
        m = b.copy()
        m[3:, 58:60, 62:65] = 19
        mask = np.repeat(self.mask[None], len(h), axis=0)
        row = choices.Pair(
            19, np.full(len(h), "AAA"), h, b, m, mask, np.empty((len(h), 0))
        )
        earlier = np.zeros((len(h), 2, 128, 128), "u1")
        earlier[4:, 0, 57:62, 62:65] = 80
        ix = np.array([4, 5])
        winds = np.stack([self.v, self.v])
        valid = np.stack([self.valid, self.valid])
        result, stats, edge = maps.allocate(row, earlier, (ix, winds, valid))
        self.assertEqual(set(result), set(flow.KEYS))
        self.assertEqual(edge.shape, (3, 3))
        self.assertEqual(stats.shape, (4, 5))
        for v in result.values():
            np.testing.assert_array_equal(v[:3], b[:3])
            np.testing.assert_array_equal(v >= 5, m >= 5)
        with self.assertRaises(ValueError):
            maps.allocate(row, earlier, (ix - 1, winds, valid))
