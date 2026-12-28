"""Component effects use shared observations, target area and weekly draws."""

import unittest

import numpy as np

from scripts.fart_unified import component_effect as effect


class Exposure(unittest.TestCase):
    def setUp(self) -> None:
        self.y = np.zeros((128, 128), "f")
        self.y[25:49, 21:58] = 20
        self.ctrl = np.zeros_like(self.y)
        self.ctrl[30:46, 23:31] = 24
        self.good = np.where(self.y > 0, 23, 0).astype("f")
        self.bad = np.roll(self.good, 33, axis=0)

    def test_same_area_with_different_parent(self) -> None:
        a = effect.terms(self.y, self.ctrl, self.bad, self.good)
        self.assertEqual(a[0, 0, 2], 888)
        self.assertEqual(a[1, 0, 2], 888)
        self.assertEqual(a[1, 1, 2], 128)
        self.assertEqual(a[0, 1, 2], 128)
        np.testing.assert_array_equal(a[:, 1, 3], [0, 128])
        d = self.good.copy()
        d[35:49] = 0
        b = effect.terms(self.y, self.ctrl, d, self.bad)
        np.testing.assert_array_equal(b[:, 0, 2], [370, 888])
        np.testing.assert_array_equal(b[:, 1, 2], [128, 128])
        np.testing.assert_array_equal(b[:, 1, 3], [128, 0])

    def test_no_shared_area_is_unscored(self) -> None:
        a = effect.terms(self.y, self.ctrl * 0, self.bad, self.good)
        d = effect.describe(a[None], np.array([1]))
        self.assertEqual(d["matched"], 0)
        self.assertIsNone(d["equal33"]["change"])
        self.assertGreater(d["fss33"]["change"], 0)
        y = self.y.copy()
        y[30:46, 23:31] = np.nan
        self.assertFalse(effect.terms(y, self.ctrl, self.bad, self.good)[:, 1].any())

    def test_tie_and_eligibility(self) -> None:
        available = self.y == 20
        a = effect.trim(self.good, 35, available)
        np.testing.assert_array_equal(a, effect.trim(self.good, 35, available))
        self.assertEqual(a.sum(), 35)
        self.assertTrue(np.all(available[a]))
        for n in [-1, 889]:
            with self.assertRaises(ValueError):
                effect.trim(self.good, n, available)

    def test_comparison_is_reversible(self) -> None:
        cases = [self.ctrl, self.good, self.good]
        days = np.array([10, 11, 380])
        rows = np.stack(
            [effect.terms(self.y, base, self.bad, self.good) for base in cases]
        )
        a = effect.describe(rows, days)
        b = effect.describe(rows[:, ::-1], days)
        self.assertEqual(a["weeks"], 2)
        for k in effect.NAMES:
            self.assertAlmostEqual(a[k]["change"], -b[k]["change"])
            np.testing.assert_allclose(
                a[k]["interval"], -np.array(b[k]["interval"])[::-1]
            )
        # The echo masks are disjoint but their 33 km neighborhoods touch.
        self.assertEqual(a["fss33"]["candidate"], 1)
        self.assertGreater(a["fss33"]["reference"], 0)
        self.assertLess(a["fss33"]["reference"], 0.001)
        rows[1, 0, 1, 2] -= 1
        with self.assertRaises(ValueError):
            effect.describe(rows, days)

    def test_fixed_previous_hit_denominator(self) -> None:
        final = self.y.copy()
        final[30:34, 23:31] = np.nan
        final[34:39, 23:31] = 0
        v = effect.tracking(self.y, final, self.ctrl, self.good, self.bad)
        np.testing.assert_array_equal(v, [[40, 40, 0], [56, 56, 0]])
        out = effect.fixed(v[None], np.array([7]))
        self.assertEqual(out["clear"], 40)
        self.assertEqual(out["continue"], 56)
        self.assertEqual(out["spread"]["change"], 0.0)
        v[0, 1] = 41
        with self.assertRaises(ValueError):
            effect.fixed(v[None], np.array([7]))
