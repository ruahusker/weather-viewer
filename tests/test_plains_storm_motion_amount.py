"""Limit the contribution of earlier simulated wet locations during updates."""

import unittest
from unittest import mock

import numpy as np

from scripts.fart_unified import motion_amount as a


def temperatures():
    return {arm: [[1, 0], [1, 0]] for arm in a.cal.ARMS}


class Amount(unittest.TestCase):
    def test_one_two_or_both(self):
        code = np.array([1, 2, 3], "i1")
        z = np.full((4, 6, 3), 0.5, "f")
        z[1, 1] = 0.8
        z[1, 2] = 0.4
        z[3, 1] = 0.1
        s = a.survival(z, code, temperatures())
        np.testing.assert_allclose(s["wind"], [0.8, 0.4, 0.6], atol=1e-6)
        np.testing.assert_allclose(s["raw"], s["wind"], atol=1e-6)
        np.testing.assert_allclose(s["constant"], 0.5)
        np.testing.assert_allclose(s["reverse"], [0.1, 0.5, 0.3], atol=1e-6)
        with self.assertRaises(ValueError):
            a.survival(z, np.array([0, 2, 3], "i1"), temperatures())
        z[1, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            a.survival(z, code, temperatures())

    def test_bounds_and_reversal(self):
        base = np.array([-10, 7, 26, 34.99, 12, 13, 27, 29], "f")
        parent = np.array([21, 23, 17, 16, 20, 22, 18, 18], "f")
        confidence = np.array([0.5, 0.25, 0.5, 0.75, 0, 1, 0, 1], "f")
        result = a.adjust(base, parent, confidence)
        np.testing.assert_allclose(
            result, [13, 11, 21.5, 30.2425, 12, 22, 18, 29], atol=0.00001
        )
        base[6] = 35
        with self.assertRaises(ValueError):
            a.adjust(base, parent, confidence)
        with self.assertRaises(ValueError):
            a.cal.adjust(confidence, [-0.1, 0])
        with self.assertRaises(ValueError):
            a.cal.adjust(np.array([np.inf]), [1.0, 0])
        with self.assertRaises(ValueError):
            a.cal.adjust(np.array([-0.001]), [1.0, 0])

    def test_zero_history_and_early_forecasts_do_not_move(self):
        base = np.full((3, 128, 128), -10, "f")
        base[:, 0, :4] = [18, 23, 39, 21]
        m = base.copy()
        m[:, 0, :5] = [22, 17, 39, 26, 25]
        h = np.array([35, 36, 37])
        row = a.choices.Pair(
            475598,
            np.array(["TWX"] * 3),
            h,
            base,
            m,
            np.ones_like(m, bool),
            np.zeros((3, 0), "f"),
        )
        prev = np.zeros((3, 2, 128, 128), "u1")
        prev[:, 0, 0, :3] = 80
        prev[:, 1, 0, 4] = 90
        v = np.zeros((2, 32, 32, 2), "f")
        valid = np.ones(v.shape[:-1], bool)
        labels = np.full((2, 4, 6, 128, 128), 0.5, "f")
        labels[:, 1, 1] = 0.9
        labels[:, 1, 2] = 0.25
        with mock.patch.object(a.motion_score, "forecast", return_value=labels):
            out, n = a.fields(
                row, prev, (np.array([1, 2]), v, valid), {}, temperatures()
            )
        for item in out.values():
            np.testing.assert_array_equal(item[0], m[0])
            np.testing.assert_array_equal(item >= 5, m >= 5)
            np.testing.assert_array_equal(item[:, 0, 2:4], m[:, 0, 2:4])
        np.testing.assert_allclose(out["wind"][1, 0, :5], [19, 18.5, 39, 26, 23])
        np.testing.assert_allclose(out["constant"][1, 0, :5], [20, 20, 39, 26, 15])
        self.assertEqual(n[1, :, 2].sum(), 2)
        self.assertEqual(n[0, :, 1].sum(), 2)
        with self.assertRaises(ValueError):
            a.fields(row, prev, (np.array([0, 1]), v, valid), {}, temperatures())

    def test_probability_calibration_is_monotone_and_finite(self):
        p = np.linspace(0, 1, 100, dtype="f")
        y = a.cal.adjust(p, [0.45, -0.3])
        self.assertTrue(np.all((y > 0) & (y < 1)))
        self.assertTrue(np.all(np.diff(y) > 0))

    def test_continental_rule_matches_native_probabilities(self):
        from scripts.fart_unified import continental_amount as nation

        rng = np.random.default_rng(55251)
        recent = (
            rng.uniform(0, 35, (128, 128)).astype("f"),
            rng.uniform(0, 35, (128, 128)).astype("f"),
        )
        valid = rng.random((128, 128)) > 0.03
        base = rng.uniform(-10, 45, valid.shape).astype("f")
        trial = rng.uniform(5, 34.99, valid.shape).astype("f")
        fixed = ~valid | (base >= 35)
        trial[fixed] = base[fixed]
        x = np.stack([a.lagged.encode(v, valid) for v in (*recent, base)])
        code = a.motion_maps.groups(x, valid)
        use = a.choose(code, base, trial)
        result = nation.revise(recent, base, trial, valid, 36)
        np.testing.assert_array_equal(
            result[use], a.adjust(base[use], trial[use], np.full(use.sum(), 0.5, "f"))
        )
        np.testing.assert_array_equal(result[~use], trial[~use])
        np.testing.assert_array_equal(result >= 5, trial >= 5)
        np.testing.assert_array_equal(result[base >= 35], base[base >= 35])
        np.testing.assert_array_equal(nation.revise((), base, trial, valid, 35), trial)
        with self.assertRaises(ValueError):
            nation.revise(recent[:1], base, trial, valid, 36)
