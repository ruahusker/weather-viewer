"""Physical gates and monotone diagnostic ceilings on dry echoes."""

import unittest

import numpy as np

from scripts.fart_unified import choices
from scripts.fart_unified import support_limits as limits


class SupportCeilings(unittest.TestCase):
    def setUp(self) -> None:
        h = np.array([15, 16, 45])
        b = np.full((len(h), 128, 128), -32, "f")
        p = np.zeros((len(h), 32, 32, 6), "f")
        p[..., 0] = 0.08
        p[..., 1] = 0.03
        self.dry = np.ones_like(b, bool)
        self.x = choices.Pair(
            10, np.array(["AAA"] * 3), h, b, b.copy(), np.ones_like(b, bool), p
        )

    def test_weak_chance_can_block_a_perfect_prediction(self) -> None:
        low, cap, joint = limits.targets(self.x.p, self.dry, self.x.mask)
        np.testing.assert_array_equal(low, self.x.p)
        np.testing.assert_array_equal(cap[..., 1], low[..., 0])
        np.testing.assert_array_equal(joint[..., 0], joint[..., 1])
        a = limits.evaluate(self.x, self.dry)
        self.assertFalse(a[:, :2].any())
        self.assertTrue(a[-1, 2, -1].all())
        self.assertFalse(a[0, :, -1].any())

    def test_regional_floor_can_block_a_sampler(self) -> None:
        self.x.p[..., 0] = 0.65
        self.x.p[..., 1] = 0.155
        a = limits.evaluate(self.x, self.dry)
        self.assertTrue(a[-1, 0, :3].all())
        self.assertFalse(a[-1, 0, -1].any())
        self.assertTrue(a[-1, 1:, -1].all())
        self.x.m[-1, 1, 2] = 20
        with self.assertRaises(ValueError):
            limits.evaluate(self.x, self.dry)

    def test_radar_missing_and_echo_floor(self) -> None:
        a = limits.evaluate(self.x, self.dry)
        y = np.full(self.dry.shape, np.nan, "f")
        y[-1, 0, 0] = 20
        y[-1, 1, 0] = 10
        counts = limits.measured(y, self.x, self.dry, a)
        self.assertEqual(counts[:-1].sum(), 0)
        self.assertEqual(counts[-1, 0, 2], 2)
        self.assertEqual(counts[-1, 1, 2], 1)
        self.assertEqual(counts[-1, 1, -1], 1)

    def test_no_update_to_supported_areas(self) -> None:
        low, cap, joint = limits.targets(self.x.p, ~self.dry, self.x.mask)
        np.testing.assert_array_equal(low, cap)
        np.testing.assert_array_equal(low, joint)
        self.x.b[-1, 1, 1] = 5
        with self.assertRaises(ValueError):
            limits.evaluate(self.x, self.dry)

    def test_residual_ceiling_matches_neural_parameterization(self) -> None:
        import torch

        test = np.linspace(0, 1, 16385, dtype="f2").astype("f")
        logits = limits.formation.logit(torch.from_numpy(test))
        expected = (logits + 1.6).sigmoid().numpy().astype("f2").astype("f")
        bound = limits.highest(test)
        self.assertTrue((bound >= expected).all())
        self.assertTrue((bound >= test).all())
        self.assertLessEqual(float(np.max(bound - expected)), 0.001)
        self.assertLess(limits.highest(np.array([0.01]))[0], 0.048)
        with self.assertRaises(ValueError):
            limits.highest(np.array([1.5]))

    def test_residual_bound_is_no_larger_than_unbounded(self) -> None:
        rng = np.random.default_rng(9923)
        self.x.p[..., :3] = (
            np.sort(rng.random(self.x.p[..., :3].shape), axis=-1)[..., ::-1] ** 3
        )
        self.x.p[..., 3:] = rng.random(self.x.p[..., 3:].shape)
        dry = rng.uniform(size=self.dry.shape) > 0.2
        top = limits.evaluate(self.x, dry)
        capped = limits.evaluate(self.x, dry, True)
        self.assertTrue((top >= capped).all())
        np.testing.assert_array_equal(top[:, 0], capped[:, 0])
        self.assertGreater(int((top != capped).sum()), 0)
