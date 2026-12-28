"""Storm supply transport and conditional timing checks."""

import unittest

import numpy as np

from scripts.fart_unified import supply
from scripts.fart_unified import supply_score as score


class TestSupply(unittest.TestCase):
    def setUp(self):
        w = supply.parcel.SIZE
        self.wind = np.zeros((3, w, w, 2), "f")
        self.valid = np.ones((w, w), bool)
        self.mask = np.ones((128, 128), bool)
        self.cells = np.array([64 * 128 + 64, 65 * 128 + 70])
        self.at = np.array([231, 360])
        self.offset = self.at // 2 * 2 + 1 - w

    def test_time_and_sign(self):
        self.wind[..., 0] = np.array([0, 10, 20])[:, None, None]
        self.wind[..., 1] = -5
        p, v = supply.positions(self.wind, self.valid, self.at, self.offset, self.cells)
        self.assertTrue(v.all())
        np.testing.assert_array_equal(p[:, 0], [[64, 64], [70, 65]])
        np.testing.assert_allclose(p[:, 1], [[40, 76], [46, 77]], atol=1e-5)
        np.testing.assert_allclose(p[:, 2], [[88, 52], [94, 53]], atol=1e-5)
        q, w = supply.positions(
            self.wind[1:], self.valid, self.at, self.offset, self.cells
        )
        np.testing.assert_allclose(q[:, 1], [[46, 70], [52, 71]], atol=1e-5)
        self.assertTrue(w.all())

    def test_earlier_rain_and_missing_area(self):
        self.wind[..., 0] = 10
        b = np.zeros((2, 128, 128), "f")
        c = b.copy()
        c[0, 59:70, 35:46] = 20
        c[0, 64, 64] = 20
        c[1, 64, 64] = 30
        args = (self.wind, self.valid, self.at, self.offset)
        ids, ok, z = supply.forecast(b, c, self.mask, *args)
        k = np.flatnonzero(ids == 64 * 128 + 64)[0]
        self.assertTrue(ok[k])
        for name, value in (
            ("gentle_33_upstream", 1),
            ("gentle_33_downstream", 0),
            ("r29a_33_upstream", 0),
            ("gentle_33_fixed", 1 / 121),
        ):
            self.assertAlmostEqual(z[k, supply.KEYS.index(name)], value)
        c[1] = 0
        _, _, p = supply.forecast(b, c, self.mask, *args)
        np.testing.assert_equal(p[:, 2:], z[:, 2:])
        self.mask[64, 40] = False
        ids, ok, _ = supply.forecast(b, c, self.mask, *args)
        self.assertFalse(ok[ids == 64 * 128 + 64].any())

    def test_bad_flow_or_broken_trajectory(self):
        self.valid[:] = False
        _, ok = supply.positions(
            self.wind, self.valid, self.at, self.offset, self.cells
        )
        self.assertFalse(ok.any())
        self.wind[0, 3, 3] = np.nan
        with self.assertRaises(ValueError):
            supply.positions(self.wind, self.valid, self.at, self.offset, self.cells)
        with self.assertRaises(ValueError):
            supply.positions(
                self.wind, self.valid, self.at, self.offset + 1, self.cells
            )

    def test_fixed_count_and_initial_population(self):
        y = np.zeros((2, 128, 128), "f")
        b = y[0].copy()
        b[0, :3] = 20
        y[0, 0, :6] = 20
        y[1, 0, [1, 2, 3]] = 20
        y[1, 0, 5] = np.nan
        scores = np.zeros((6, len(supply.KEYS)), "f")
        scores[[0, 4], 1] = 21
        scores[[1, 3], 2] = 1
        v = np.array([True, True, False, True, True, True])
        a = score.evaluate((np.arange(6), v, scores), y, b)
        np.testing.assert_array_equal(a[0, :6], [3, 2, 2, 1, 1, 1])
        np.testing.assert_array_equal(a[1, :6], [2, 1, 2, 1, 1, 1])
        for row in a:
            np.testing.assert_array_equal(row[6:12], [0.5, 0.5, 0, 0, 1, 1])
        d = score.describe(a, np.array([10, 190]))
        self.assertEqual(d["scores"]["r29a"]["auc"]["value"], 0.5)
        self.assertEqual(d["scores"]["r29a_33_fixed"]["change_hits"]["value"], 2)
        self.assertEqual(score.describe(0 * a, np.array([10, 190]))["total"], 0)

    def test_different_trajectory_support(self):
        from scripts.fart_unified import supply_extent as extent

        self.wind[..., 0] = 10
        b = np.zeros((2, 128, 128), "f")
        c = b.copy()
        c[0, 64, [0, 25, 35, 64, 97, 120]] = 25
        c[1, 64, 64] = 25
        inputs = (self.wind, self.valid, self.at, self.offset)
        args = (b, c, self.mask, *inputs)
        ids, mask, z = extent.predict(*args)
        np.testing.assert_array_equal(mask[0], [0, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(mask[1], [0, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(mask[2], [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(mask[3], mask[2] & ~mask[0])
        original = supply.forecast(*args)
        np.testing.assert_allclose(z, original[2][:, extent.LOC])
        np.testing.assert_array_equal(ids, original[0])
        np.testing.assert_array_equal(mask[0], original[1])
        y = c.copy()
        values = extent.evaluate((ids, mask, z), y, b[0])
        first = score.evaluate(original, y, b[0])
        np.testing.assert_equal(values[:, 0, :6], first[:, :6])
        np.testing.assert_equal(values[:, 2, -2:], 0)
        detail = extent.summary(
            np.repeat(values[1, 2][None], 3, axis=0), np.arange(3) * 200, False
        )
        self.assertNotIn("downstream", detail)
        self.assertEqual(detail["covered"], 12)
        self.assertEqual(detail["all"], 18)
        self.assertIn("omit_week", detail["gentle"]["delta_hits"])

    def test_no_earlier_wet_positions(self):
        from scripts.fart_unified import supply_extent as extent

        b = np.zeros((2, 128, 128), "f")
        pred = extent.predict(
            b, b, self.mask, self.wind, self.valid, self.at, self.offset
        )
        np.testing.assert_equal(extent.evaluate(pred, b, b[0]), 0)
