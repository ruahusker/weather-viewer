"""Protect rank-only comparisons on the native development calendar."""

import unittest

import numpy as np

from scripts.fart_unified import lift_net as net
from scripts.fart_unified import lift_rank as rank


class RankCases(unittest.TestCase):
    def setUp(self) -> None:
        self.x = np.array(
            [[[12, 24, 20, 42, 3, 35, 21], [28, 34, 14, 2, 5, 21, 20]]] * 5, "f"
        )
        self.h = np.asarray([15, 16, 16, 36, 36])
        self.mask = np.ones_like(self.x, dtype=bool)
        self.mask[:, 1, 1] = False
        self.p = np.full((32, 32, 3, len(net.MODES)), 0.05, "f")

    def test_exact_inventory_by_hour_and_protected_locations(self) -> None:
        r = np.random.default_rng(807)
        x = r.uniform(3, 39, (5, 28, 28)).astype("f")
        ok = r.random(x.shape) > 0.3
        shift = r.uniform(-2.4, 2.4, x.shape).astype("f")
        y = rank.allocate(self.h, x, ok, shift)
        self.assertTrue((y != x).any())
        for id_ in np.unique(self.h):
            m = self.h == id_
            np.testing.assert_array_equal(
                np.sort(x[m], axis=None), np.sort(y[m], axis=None)
            )
        locked = (self.h[:, None, None] <= 15) | (x >= 35) | (x < 5) | ~ok
        np.testing.assert_array_equal(x[locked], y[locked])
        np.testing.assert_array_equal(x >= 5, y >= 5)

    def test_no_effect_of_uniform_shift(self) -> None:
        x = self.x.copy()
        x[3, 0, 1] = np.nextafter(np.float32(20.0), np.float32(0.0))
        for step in (-2.4, 0, 2.4):
            np.testing.assert_array_equal(
                x, rank.allocate(self.h, x, self.mask, np.full_like(x, step))
            )

    def test_displaced_position_must_be_same_lead(self) -> None:
        x = np.asarray([19, 19, 20, 21, 20], dtype="f")[:, None, None]
        d = np.array([2, 2, 0, 0, -2], dtype="f")[:, None, None]
        mask = np.ones_like(x, dtype=bool)
        np.testing.assert_array_equal(
            rank.allocate(self.h, x, mask, d).ravel(), [19, 20, 19, 21, 20]
        )
        np.testing.assert_array_equal(
            rank.allocate(self.h, x, mask, d, by_site=True), x
        )

    def test_equal_score_keeps_original_order(self) -> None:
        x = np.array([20, 21, 19, 19.75, 20], "f")
        np.testing.assert_array_equal(rank.order(x, 20.0 - x), x)

    def test_onset_outcome_channel_cannot_enter(self) -> None:
        self.p[..., net.LABELS.index("onset"), net.MODES.index("lift")] = 0.8
        for name in rank.MODES:
            self.assertFalse(np.any(rank.anomaly(self.p, name)))

    def test_slope_difference_and_clipped_values(self) -> None:
        self.p[..., net.LABELS.index("all"), net.MODES.index("rotated")] = 1
        np.testing.assert_allclose(rank.anomaly(self.p, "slope"), -rank.MAX_ODDS)
        np.testing.assert_allclose(rank.anomaly(self.p, "lift"), 0)
        np.testing.assert_allclose(rank.anomaly(self.p, "rotated"), rank.MAX_ODDS)
        self.p[..., net.LABELS.index("unsupported"), net.MODES.index("lift")] = 0
        np.testing.assert_allclose(rank.anomaly(self.p, "dry"), -rank.MAX_ODDS)
        np.testing.assert_allclose(rank.anomaly(self.p, "lift"), 0)

    def test_no_extrapolation_from_masked_area(self) -> None:
        ok = np.zeros((128, 128), bool)
        ok[2:80, 12:120] = True
        a = np.zeros((32, 32), "f")
        a[:20, 3:30] = 1
        v = rank.signal(a, ok)
        self.assertEqual(int(np.count_nonzero(v[~ok])), 0)
        np.testing.assert_allclose(v[ok], rank.nearby_flow.SOFT, rtol=1e-6)

    def test_missing_or_nonfinite_rejected(self) -> None:
        self.p[1, 1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            rank.anomaly(self.p, "point")
        with self.assertRaises(ValueError):
            rank.allocate(self.h + 55, self.x, self.mask, self.x)
        with self.assertRaises(ValueError):
            rank.order(np.array([36], "f"), np.zeros(1, "f"))
        with self.assertRaises(ValueError):
            rank.allocate(self.h, self.x, self.mask, self.x * np.nan)
