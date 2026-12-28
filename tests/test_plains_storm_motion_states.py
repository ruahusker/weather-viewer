"""Trajectory direction, partial supervision and probability accounting."""

import itertools
import unittest

import numpy as np
import torch

from scripts.fart_unified import motion_archive as bank
from scripts.fart_unified import motion_features as motion
from scripts.fart_unified import motion_fit as fit
from scripts.fart_unified import motion_net as net


class Trajectories(unittest.TestCase):
    def setUp(self) -> None:
        self.x = np.zeros((3, 128, 128), "u1")
        self.x[0, 64:68, 24:28] = 100
        self.x[1, 64:68, 32:36] = 104
        self.x[2, 64:68, 40:44] = 115
        self.valid = np.ones((32, 32), bool)
        self.v = np.zeros((32, 32, 2), "f")
        self.v[..., 0] = 8

    def test_known_velocity_moves_both_forecasts_to_same_destination(self) -> None:
        steps = motion.trajectories(self.v, self.valid)
        np.testing.assert_allclose(steps[0][:, 16, 10, 0], [9, 8, 7])
        np.testing.assert_allclose(steps[1][:, 16, 10, 0], [8, 6, 4])
        z = motion.summary(self.x)
        self.assertEqual(z.shape, (3, 32, 32, 4))
        expected = z[2, 16, 10, 2]
        adv, wide = motion.incoming(z, steps)
        self.assertEqual(expected, 1)
        np.testing.assert_allclose(adv[16, 10, [2, 6]], expected)
        np.testing.assert_allclose(wide[16, 10, [2, 6]], 0.5)
        self.assertEqual(adv[16, 0, 0], 0)
        self.assertEqual(adv[16, 10, 0], 1)

    def test_reverse_is_an_actual_control(self) -> None:
        past = motion.trajectories(self.v, self.valid, True)
        np.testing.assert_allclose(past[0][1, 16, 10], [12, 16])
        np.testing.assert_allclose(past[1][1, 16, 10], [14, 16])
        a = motion.scene(self.x, self.v, self.valid)
        b = motion.scene(self.x, self.v, self.valid, True)
        np.testing.assert_array_equal(a[: motion.LOCAL], b[: motion.LOCAL])
        self.assertGreater(np.abs(a - b).sum(), 0)

    def test_partial_missing_and_unknown_outside(self) -> None:
        self.x[:, :2] = 255
        z = motion.summary(self.x)
        np.testing.assert_allclose(z[:, 0, 0, 0], 0.5)
        self.assertFalse(z[:, 0, 0, 1:].any())
        a = motion.scene(self.x, self.v * 0, self.valid & False)
        self.assertFalse(a[motion.LOCAL :].any())
        self.x[0, 99, 99] = 255
        with self.assertRaises(ValueError):
            motion.summary(self.x)

    def test_velocity_zero_gives_identical_history(self) -> None:
        a = motion.scene(self.x, self.v * 0, self.valid)
        np.testing.assert_array_equal(
            a[: motion.MOVING], a[motion.LOCAL : motion.LOCAL + motion.MOVING]
        )
        np.testing.assert_array_equal(a[: motion.MOVING], a[-motion.MOVING :])

    def test_corrupt_velocity_and_year_rejected(self) -> None:
        s = np.array(["KAAA"])
        t = np.array([int(np.datetime64("2023-02-02T10", "h").astype(int))])
        fields = (np.array([36]), s, self.x[:1], self.v[None], self.valid[None])
        bank.validate(t, *fields)
        with self.assertRaises(ValueError):
            bank.validate(t + 3 * 365 * 24, *fields)
        self.valid[0, 4] = False
        with self.assertRaises(ValueError):
            bank.validate(t, *fields)
        with self.assertRaises(ValueError):
            motion.trajectories(self.v, self.valid)

    def test_no_information_from_target_in_advection(self) -> None:
        a = motion.scene(self.x, self.v, self.valid)
        self.x[2] = 150
        b = motion.scene(self.x, self.v, self.valid)
        np.testing.assert_array_equal(a[motion.LOCAL :], b[motion.LOCAL :])


class States(unittest.TestCase):
    def test_partial_masks_marginalize_every_missing_combination(self) -> None:
        p = torch.arange(1, 9, dtype=torch.float32) / 36
        all_states = list(itertools.product(range(3), repeat=3))
        y = torch.tensor(all_states)[:, :, None, None]
        q = p[None, :, None, None].expand(len(y), 8, 1, 1)
        z = net.compatible(q, y).reshape(-1)
        for i, states in enumerate(all_states):
            mass = sum(
                float(p[k])
                for k, path in enumerate(itertools.product([1, 2], repeat=3))
                if all(test in (0, v) for test, v in zip(states, path, strict=True))
            )
            self.assertAlmostEqual(float(z[i]), mass, places=6)

    def test_reentry_and_continuation_are_different(self) -> None:
        p = torch.arange(1, 9, dtype=torch.float32)[None, :, None, None] / 36
        z = net.probabilities(p).flatten()
        np.testing.assert_allclose(
            z.numpy(), [20 / 36, 12 / 22, 14 / 26, 8 / 14, 6 / 11, 8 / 15], rtol=1e-6
        )
        x = torch.tensor([99.0, 70.0, 105.0]).reshape(1, 3, 1, 1)
        self.assertAlmostEqual(
            net.conditional(p, x).item(), float((z[0] + z[2]) / 2), places=6
        )

    def test_only_prior_hits_can_verify_conditional_score(self) -> None:
        x = torch.tensor([100.0, 50.0, 89.0]).reshape(1, 3, 1, 1)
        y = torch.tensor([2.0, 1.0, 2.0]).reshape_as(x)
        self.assertEqual(
            net.masks(x, y).flatten().tolist(),
            [True, True, False, True, True, True, False],
        )
        y[:, 2] = 0
        self.assertFalse(net.masks(x, y).any())

    def test_probabilities_and_finite_gradients_with_missing(self) -> None:
        x = torch.zeros(1, 3, 128, 128)
        x[:, 0] = 98
        a = torch.zeros(1, motion.TOTAL, 32, 32)
        clock = torch.zeros(1, 5)
        y = torch.zeros_like(x)
        model = net.Motion("wind")
        p = model(x, a, clock)
        torch.testing.assert_close(p.sum(1), torch.ones_like(x[:, 0]))
        self.assertEqual(float(net.objective(p, x, y).detach()), 0)
        y[:, 0] = 2
        y[:, 2] = 1
        net.objective(p, x, y).backward()
        for w in model.parameters():
            self.assertTrue(torch.isfinite(w.grad).all())
        with self.assertRaises(ValueError):
            model(x, a, clock, "still")

    def test_same_parameter_count_and_blinded_channel_control(self) -> None:
        sizes = [
            sum(p.numel() for p in net.Motion(k).parameters()) for k in motion.ARMS
        ]
        self.assertEqual(len(set(sizes)), 1)
        x = torch.randn(2, motion.TOTAL, 32, 32)
        y = x.clone()
        y[:, motion.LOCAL :] = 0
        t = torch.rand(2, 5)
        torch.testing.assert_close(
            net.features(x, t, "still"), net.features(y, t, "still")
        )
        self.assertFalse(
            torch.equal(net.features(x, t, "wind"), net.features(y, t, "wind"))
        )

    def test_selection_uses_only_defined_strata(self) -> None:
        m = np.ones((4, 4, len(net.STRATA)))
        h = np.array([20, 28, 40, 55])
        m[:, 3, :] = 0.1
        m[2:, 3, :] = 0.2
        self.assertAlmostEqual(fit.summarize(m, h)["selection"], 0.17)
        m[:, 0, 2] = 0
        with self.assertRaises(ValueError):
            fit.summarize(m, h)
