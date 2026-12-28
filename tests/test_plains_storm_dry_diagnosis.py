"""Selection and matched location controls on small synthetic radar tiles."""

import unittest

import numpy as np

from scripts.fart_unified import dry_diagnosis as d


class DryDiagnosis(unittest.TestCase):
    def test_no_border_reflection_or_wrap(self) -> None:
        a = np.zeros((16, 16), bool)
        a[0, 0] = True
        n = d.box(a, 3)
        self.assertEqual(int(n.sum()), 4)
        self.assertEqual(n[0, 0], 1)
        self.assertEqual(n[-1, -1], 0)

    def test_score_one_control_per_forecast(self) -> None:
        y = np.full((19, 19), np.nan, "f")
        a = np.zeros_like(y, bool)
        a[0, 0] = a[8, 8] = a[18, 18] = a[12, 17] = True
        y[0, 0] = 21
        y[0, 1] = 20
        y[8, 8] = 0
        y[8, 7] = 20
        y[8, 9] = 5
        y[18, 18] = 31
        old = np.zeros_like(y)
        old[0, 0] = 20
        old[8, 8] = np.nan
        v = d.paired(np.ones_like(a), y, old, (a,))
        self.assertEqual(v.tolist(), [[6, 4, 3, 2, 2, 1, 1.5, 4, 3, 1, 1]])
        res = d.fractions(v)
        self.assertEqual(res["precision"], 2 / 3)
        self.assertEqual(res["local_lift"], -0.25)
        self.assertEqual(res["false"], 1)
        self.assertEqual(res["interval"], [-0.25, -0.25])

    def test_excluding_ineligible_cells(self) -> None:
        valid = np.eye(10, dtype=bool)
        y = np.ones((10, 10), "f") * 35
        a = np.zeros_like(valid)
        a[0, 9] = True
        summary = d.fractions(d.paired(valid, y, None, (a,)))
        self.assertEqual(summary["wet"], 10)
        self.assertEqual(summary["calls"], 0)
        self.assertIsNone(summary["precision"])
        self.assertIsNone(summary["onset_precision"])
        self.assertNotIn("local_lift", summary)

    def test_verified_stages_only(self) -> None:
        valid = np.ones((10, 10), bool)
        raw = np.zeros_like(valid, "f")
        raw[3:5, 3:5] = 25
        m = raw.copy()
        m[3:5, 4] = 7
        phase = np.zeros_like(valid, "u1")
        phase[m >= 20] = 15
        phase[3, 4] = 7
        phase[4, 4] = 5
        survival = m.copy()
        survival[7, 9] = 20
        z = d.proposed(raw, phase, valid, m, survival)
        self.assertEqual([int(a.sum()) for a in z], [4, 4, 4, 3, 2, 1, 1, 2, 2, 1])
        for bad in (5, 11, 13, 16):
            phase[3, 3] = bad
            with self.assertRaises(ValueError):
                d.proposed(raw, phase, valid, m, survival)

    def test_lagged_clear_unknown_and_weak(self) -> None:
        f = np.zeros((19, 19), "f")
        f[0, 0] = f[5, 5] = f[18, 18] = f[18, 12] = 20
        x = np.zeros((2, 19, 19), "u1")
        x[0, 0, 0] = 80
        x[0, 5, 5] = 255
        x[1, 18, 18] = 20
        calls = dict(zip(d.ISSUED, d.issued(f, x, np.ones_like(f, bool)), strict=True))
        self.assertEqual(calls["first"].sum(), 2)
        self.assertTrue(calls["prior_weak"][18, 18])
        self.assertTrue(calls["isolated_first"][18, 12])
        self.assertEqual(calls["recent"].sum(), 1)
        self.assertEqual(calls["group"].sum(), 0)
