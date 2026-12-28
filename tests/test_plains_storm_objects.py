"""Storm placement must hold coverage fixed and avoid duplicate credit."""

import unittest

import numpy as np

from scripts.fart_storm import displacement
from scripts.fart_unified import storm_objects as obj


class StormObjects(unittest.TestCase):
    def test_equal_budget_uses_only_valid_forecasts(self) -> None:
        x = np.zeros((2, 16, 16), "f")
        x[0, 0:2, :] = 21
        x[1, 4:7, :] = 25
        x[1, 6, :] = 35
        valid = np.ones((16, 16), bool)
        valid[0] = False
        trial = obj.common(x, valid)
        np.testing.assert_array_equal(trial.sum((1, 2)), [16, 16])
        self.assertTrue(trial[1, 6].all())
        self.assertFalse(trial[:, 0].any())
        x[0] = 0
        self.assertFalse(obj.common(x, valid).any())

    def test_one_to_one_assignment(self) -> None:
        a = np.array([[0, 0], [3, 0]])
        b = np.array([[1, 0], [5, 0]])
        n, d = obj.assignments(a, b, np.eye(2), 2)
        np.testing.assert_array_equal(n, [2, 2, 2])
        np.testing.assert_array_equal(d, [1, 2])
        n, _ = obj.assignments(a, b[:1], np.eye(2), 4)
        self.assertEqual(n[2], 1)
        n, _ = obj.assignments(a, b[:0], np.eye(2), 4)
        self.assertEqual(n[2], 0)

    def test_radar_edge_and_geographic_distance(self) -> None:
        radar = np.zeros((96, 96), "f")
        radar[10:13, 10:13] = 25
        radar[45:57, 50:62] = 26
        x = np.stack((radar, np.roll(radar, 13, axis=1)))
        mask = np.ones_like(radar, bool)
        mask[9, 10:13] = False
        matrix = np.diag([1 / 3, -1 / 3])
        count, d = obj.frame(radar, x, mask, matrix)
        self.assertEqual(count.shape, (2, 2, 2, 2, 2, 3))
        for k, n in enumerate(obj.MINIMUM):
            for j, km in enumerate(obj.DISTANCES):
                for arm, v in enumerate(x):
                    expected, _ = displacement.pair_features(
                        radar >= 20, v >= 20, mask, matrix, n, km
                    )
                    np.testing.assert_array_equal(count[k, 0, 0, j, arm], expected[:3])
        self.assertEqual(count[0, 0, 1, 0, 0, 0], 1)
        self.assertEqual(count[0, 0, 0, 0, 1, 2], 0)
        np.testing.assert_allclose(d[0, 0, 0, 1, 1], [39, 39])
        with self.assertRaises(ValueError):
            obj.frame(radar * np.nan, x, mask, matrix)

    def test_paired_zeroes(self) -> None:
        a = np.zeros((3, 2, 3), dtype=int)
        out = obj.summarize(a, np.array([24, 25, 192]))
        self.assertIsNone(out["csi"]["ci"])
        self.assertEqual(out["weeks"], 2)
        self.assertEqual(out["matched"]["delta"], 0)
        with self.assertRaises(ValueError):
            obj.policy("reserve")


class SameOpportunity(unittest.TestCase):
    def test_areal_and_peak_preferences(self) -> None:
        from scripts.fart_unified import storm_shortlist as shortlist

        x = np.zeros((48, 48), "f")
        x[5:10, 5:10] = 23
        x[13:16, 20:23] = 31
        x[31:33, 31:33] = 50
        a, b = shortlist.select(x >= 20, x, 9)
        np.testing.assert_array_equal(a, [[7, 7], [21, 14]])
        np.testing.assert_array_equal(b, a[::-1])
        with self.assertRaises(ValueError):
            shortlist.select(x, x, 9)

    def test_equal_opportunities(self) -> None:
        from scripts.fart_unified import storm_shortlist as shortlist

        y = np.zeros((80, 100), "f")
        y[3:7, 3:7] = 24
        m = y.copy()
        m[64:69, 42:47] = 22
        fields = np.stack((y, m))
        c = shortlist.matched(y, fields, np.isfinite(y), np.diag([1 / 3, -1 / 3]))
        np.testing.assert_array_equal(c[0, 0, 0, 0], [[1, 1, 1], [1, 1, 0]])
        np.testing.assert_array_equal(c[0, 0, 1, 0], [[1, 1, 1], [1, 1, 1]])
        np.testing.assert_array_equal(c[0, 1, 0, 0], [[1, 1, 1], [1, 1, 1]])
        self.assertFalse(c[1].any())
