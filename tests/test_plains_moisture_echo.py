"""Isolation, spatial registration and paired radar verification checks."""

from __future__ import annotations

import unittest

import numpy as np

from pipeline.plains.moisture import HISTORY_NAMES, NAMES
from pipeline.plains.moisture_echo import (
    CORE_FIELDS,
    NO_TRANSPORT,
    Conditioning,
    Interpolation,
    inputs,
    names,
    restrict,
)
from scripts.fart_moisture.metrics import (
    SCORES,
    TOTALS,
    Match,
    largest_echo,
    paired,
    reliability,
    scores,
)


class EchoTests(unittest.TestCase):
    def test_probability_bins_and_observed_footprints(self) -> None:
        p = np.broadcast_to(
            np.array([0, 0.01, 0.1, 0.5, 1.0], dtype="f")[:, None], (5, 4)
        )
        y = p >= 0.5
        bins = reliability(p, y)
        np.testing.assert_array_equal(bins.sum(1)[:, 0], 5)
        np.testing.assert_array_equal(bins.sum(1)[:, 2], 2)
        np.testing.assert_allclose(bins.sum(1)[:, 1], 1.61, atol=1e-6)
        np.testing.assert_array_equal(bins[:, -1, 2], 1)
        image = np.full((16, 16), -30.0)
        image[:3] = np.nan
        self.assertEqual(largest_echo(image), 0)
        image[5:10, 6:12] = 20
        image[11:13, 8:12] = 50
        self.assertEqual(largest_echo(image), 30)

    def test_still_and_moving_air_see_identical_feature_groups(self) -> None:
        for prefix in ("", "area_"):
            fixed, moving = prefix + "fixed", prefix + "moving"
            self.assertIn(fixed, NO_TRANSPORT)
            self.assertNotIn(moving, NO_TRANSPORT)
            self.assertEqual(names(fixed), names(moving))
            x = np.ones((4, len(names(fixed))), np.float32)
            a = restrict(x.copy(), fixed)
            np.testing.assert_array_equal(a, restrict(x.copy(), moving))
            self.assertTrue(a[:, len(CORE_FIELDS)].all())
            self.assertFalse(a.all())

    def test_control_does_not_consume_condensate(self) -> None:
        x = np.zeros((6, 14), np.float32)
        x[:, 10:12] = np.nan
        state = np.zeros((6, len(NAMES) + len(HISTORY_NAMES)), np.float32)
        z = np.full(6, 500.0, np.float32)
        p = np.full(6, 950.0, np.float32)
        state[:, NAMES.index("fall")] = 0.2
        wet = inputs(x, state, z, p, 400007, 36, "transport")
        control = inputs(x, state, z, p, 400007, 36, "environment")
        state[:, NAMES.index("fall")] = 9.0
        clear = inputs(x, state, z, p, 400007, 36, "environment")
        np.testing.assert_array_equal(clear, control)
        np.testing.assert_array_equal(
            wet[:, : len(CORE_FIELDS)], control[:, : len(CORE_FIELDS)]
        )
        self.assertTrue(wet[:, len(CORE_FIELDS) :].any())
        self.assertFalse(control[:, len(CORE_FIELDS) :].any())
        self.assertTrue(np.isfinite(control).all())

    def test_registered_interpolation_preserves_wet_coast(self) -> None:
        mask = np.ones((6, 6), bool)
        mask[:, -1] = False
        sample = np.zeros((6, 6, 8), np.float32)
        sample[..., 1] = np.arange(6)[None, :] * 0.1
        op = Interpolation(mask, (30, 30), 2)
        grid = op.interpolate(sample)
        np.testing.assert_allclose(grid[2::5, 2:23:5, 1], sample[:, :5, 1], atol=1.0e-6)
        np.testing.assert_allclose(grid[:, 24, 1], 0.4, atol=1.0e-6)
        self.assertFalse(grid[:, -1, 1].any())

    def test_preserves_tracker_and_does_not_mutate_scalar_fields(self) -> None:
        c = Conditioning()
        p = np.zeros((3, 3), np.float32)
        r = p.copy()
        a = np.full_like(p, -32.0)
        prob = np.full((*p.shape, 4), 0.4, np.float32)
        for h in (0, 1, 3, 6, 12, 61, 84):
            for x, y in zip(c.change(h, a, p, r, prob), (a, p, r), strict=True):
                self.assertIs(x, y)
        changed = c.change(36, a, p, r, prob)
        self.assertTrue((changed[0] > 10).all())
        self.assertTrue((a == -32).all())
        self.assertFalse(p.any())
        self.assertFalse(r.any())

    def test_widespread_return_does_not_imply_storm_cores(self) -> None:
        control = Conditioning(center=0.16, slope=26, stratiform=22, weight=1.0)
        dry = np.zeros(3, np.float32)
        chance = np.array(
            [[0.9, 0.7, 0.01, 0.001], [0.9, 0.7, 0.2, 0.001], [0.9, 0.7, 0.2, 0.09]],
            np.float32,
        )
        thunder = np.array([0.001, 0.001, 0.25], np.float32)
        prior, _, _ = control.change(36, dry, dry, dry, chance, thunder)
        self.assertTrue((np.diff(prior) > 0).all())
        self.assertLess(prior[0], 24.0)
        self.assertLess(prior[1], 30.0)
        self.assertGreater(prior[2], 35.0)
        with self.assertRaises(ValueError):
            control.change(36, dry, dry, dry, chance)

    def test_weak_margin_needs_both_probability_heads(self) -> None:
        cfg = Conditioning(center=0.23, slope=35, weight=1.0, weak=14.0)
        dry = np.zeros(3, dtype="f")
        p = np.array(
            [[0.56, 0.02, 0.0, 0.0], [0.15, 0.11, 0.0, 0.0], [0.55, 0.11, 0.0, 0.0]],
            dtype="f",
        )
        prior = cfg.change(24, dry, dry, dry, p)[0]
        np.testing.assert_array_equal(prior, [-32.0, -32.0, 14.0])
        self.assertIs(cfg.change(12, dry, dry, dry, p)[0], dry)

    def test_neighborhood_denominator_and_missing_data(self) -> None:
        y = np.full((70, 70), -32.0, np.float32)
        y[:15] = np.nan
        y[37:46, 20:30] = 30.0
        pred = np.nan_to_num(y, nan=70.0)
        perfect = Match(y, pred).score(pred)
        self.assertEqual(perfect[1, TOTALS.index("hits")], 90)
        self.assertEqual(perfect[1, TOTALS.index("cells")], 55 * 70)
        self.assertEqual(perfect[1, TOTALS.index("issued")], 90)
        actual = scores(perfect)[1]
        np.testing.assert_allclose(actual[:6], [1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
        pred[45, 33] = np.nan
        with self.assertRaises(ValueError):
            Match(y, pred)

    def test_displacement_and_grouped_uncertainty(self) -> None:
        y = np.full((80, 80), -32.0, np.float32)
        y[32:43, 33:43] = 39.0
        shifted = np.roll(y, 5, axis=1)
        pair = Match(y, shifted)
        block = np.stack((pair.score(shifted), pair.score(y)))
        data = np.repeat(block[None], 12, axis=0)
        point, draw = paired(data, np.repeat(np.arange(4) * 168, 3), draws=100)
        self.assertGreater(
            point[0, 1, SCORES.index("fss99")], point[0, 1, SCORES.index("fss33")]
        )
        self.assertLess(point[0, 1, SCORES.index("fss33")], 1.0)
        self.assertTrue((draw[:, 1, 1, 0] > draw[:, 0, 1, 0]).all())
        self.assertEqual(point[0, 1, SCORES.index("bias")], 1.0)

    def test_equal_area_can_reward_position_but_not_blanket_coverage(self) -> None:
        from scripts.fart_moisture.placement import matched

        obs = np.zeros((48, 48), "f")
        obs[20:28, 10:18] = 40
        old = np.roll(obs, 20, axis=1)
        trial = np.maximum(obs, 25.0)
        m = matched(Match(obs, old), np.stack([old, trial, np.zeros_like(obs)]))
        np.testing.assert_array_equal(m[0, :, :3], [[64, 0, 64], [64, 0, 64]])
        np.testing.assert_array_equal(m[1], 0)
        np.testing.assert_allclose(m[0, :, 4] / m[0, :, 6], 1.0)

    def test_no_skill_credit_when_both_fields_clear(self) -> None:
        y = np.full((80, 80), -32.0, np.float32)
        self.assertTrue(np.isnan(scores(Match(y, y).score(y))[1, :6]).all())
