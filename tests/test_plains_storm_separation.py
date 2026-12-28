"""Check fixed-coverage ranking with independent forecast and verification roles."""

from __future__ import annotations

import itertools
import unittest
from unittest.mock import Mock

import numpy as np

from scripts.fart_unified import timing_skill as skill
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_probe as probe


class Ranking(unittest.TestCase):
    def test_all_tied_expected_hits(self) -> None:
        wet = np.array([1, 0, 1, 0, 0, 1, 1, 1], bool)
        for count in range(9):
            h, a = skill.rank(np.zeros(8), wet, count)
            self.assertEqual(h, count * 5 / 8)
            self.assertEqual(a, 0.5)
        for bad in [-1, 9]:
            with self.assertRaises(ValueError):
                skill.rank(np.zeros(8), wet, bad)

    def test_rank_matches_exhaustive_cutoff(self) -> None:
        wet = np.array([True, False, False, True, True, True, False])
        z = np.array([5, 5, 5, 5, 9, 1, 0])
        a = np.mean([(p > q) * 1.0 + (p == q) * 0.5 for p in z[wet] for q in z[~wet]])
        for k in range(1, 5):
            hits, b = skill.rank(z, wet, k + 1)
            self.assertAlmostEqual(a, b)
            self.assertEqual(
                hits, 1 + np.mean([sum(r) for r in itertools.combinations(wet[:4], k)])
            )
        self.assertEqual(skill.rank(wet.astype(int), wet, 4), (4.0, 1.0))
        self.assertEqual(skill.rank((~wet).astype(int), wet, 4), (1.0, 0.0))
        self.assertEqual(skill.rank(z, wet & False, 2), (0.0, 0.0))
        self.assertEqual(skill.rank(z, wet | True, 2), (2.0, 0.0))

    def test_common_echo_controls(self) -> None:
        y = np.full((3, 128, 128), np.nan, "f")
        b = np.zeros_like(y)
        c = np.zeros_like(y)
        y[0, 0, :7] = [21, 20, 21, 20, 40, 21, 5]
        y[2, 0, :7] = [0, 20, 0, 20, 21, np.nan, 20]
        b[0, 0, :7] = 20
        c[0, 0, :7] = [20, 20, 20, 20, 0, 20, 20]
        c[1, 0, :4] = [0, 0, 21, 25]
        b[2, 0, :4] = [24, 21, 17, 18]
        c[2, 0, :4] = [18, 21, 12, 29]
        p = np.zeros((1, 128, 128), "f")
        p[:, 0, :4] = [0.5] * 4
        m = skill.measure(y, b, c, 36, p)
        np.testing.assert_array_equal(m[0, :, 3], [1, 2, 1])
        np.testing.assert_array_equal(m[:, 0, 0], [4, 2, 2, 2])
        np.testing.assert_array_equal(m[0, :, 4], [1, 1, 1])
        self.assertEqual(m[0, 2, 6], 1)
        self.assertEqual(m[0, 1, 5], 1.0)
        # The middle radar frame is not needed to identify a forecast gap.
        y[1] = 1
        np.testing.assert_array_equal(m, skill.measure(y, b, c, 36, p))
        self.assertFalse(skill.measure(y, b, c, 15)[3].any())
        p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            skill.measure(y, b, c, 36, p)

    def test_paired_scene_check(self) -> None:
        v = np.zeros((3, 3, len(skill.COLUMNS)))
        v[:, :, :3] = [12, 6, 4]
        v[:, :, 3:6] = [[2, 1, 0.65], [3, 1, 0.7], [4, 1, 0.78]]
        v[:, 2, 6:] = [0.5, 4.0]
        tick = np.array([20, 20, 201])
        d = skill.describe(v, tick, (*skill.BASE, "initial"))
        self.assertEqual(d["weeks"], 2)
        self.assertEqual(d["informative"], 3)
        self.assertEqual(d["methods"]["centered"]["more_hits"], 3.0)
        self.assertAlmostEqual(d["methods"]["r29a"]["stale"], 1 / 3)
        self.assertAlmostEqual(d["methods"]["initial"]["brier"], 0.5 / 12)
        self.assertEqual(d["methods"]["initial"]["brier_vs_initial"], [0.0, 0.0])
        v[0, 0, 0] += 1
        with self.assertRaises(ValueError):
            skill.describe(v, tick, (*skill.BASE, "initial"))

    def test_forecast_and_site_pins(self) -> None:
        s = np.array(["AAA"] * 3 + ["BBB"] * 3)
        h = np.array([13, 14, 15, 58, 59, 60])
        base = np.zeros((6, 128, 128), "f")
        p = np.zeros((2, 1, 128, 128), "f")

        def digest():
            return probe.checksum(122, s, h, base, p)

        before = digest()
        self.assertEqual(before, digest())
        p[0, 0, 10, 12] = 1e-5
        self.assertNotEqual(before, digest())
        p.fill(0)
        base[2, 7, 4] = 2
        self.assertNotEqual(before, digest())
        base.fill(0)
        h[-1] = 59
        with self.assertRaises(ValueError):
            digest()
        h[-1] = 60
        s[1] = "CCC"
        with self.assertRaises(ValueError):
            digest()

    def test_causal_endpoint(self) -> None:
        frame = Mock(spec=src.Frame)
        frame.t = 421900
        for k in ("s", "p", "mask", "wx", "previous", "h"):
            setattr(frame, k, np.arange(6))
        row = probe.endpoint(frame)
        np.testing.assert_array_equal(row.h, [2, 5])
        np.testing.assert_array_equal(row.previous, [2, 5])
        self.assertIsNone(row.pair)
        self.assertIsNone(row.projection)
