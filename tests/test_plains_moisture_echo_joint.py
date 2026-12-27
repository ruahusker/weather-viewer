"""Matched targets, nested intensity constraints and audit of predictor inputs."""

import unittest

import numpy as np
import torch

from scripts.fart_moisture import echo_joint as eq
from scripts.fart_moisture import echo_joint_fit as fit
from scripts.fart_moisture import echo_training, storm_labels


class JointTests(unittest.TestCase):
    def test_exact_observed_block_alignment(self) -> None:
        rng = np.random.default_rng(3)
        pos = rng.integers(-1, 5, size=(2, 105, 105), dtype="i1")
        images = np.full((2, 128, 128), np.nan, "f")
        for j in (0, 1):
            images[j, 12:117, 12:117] = np.array([0, 8, 23, 42, 51, np.nan])[pos[j]]
        target = eq.targets(pos[None])[0]
        np.testing.assert_array_equal(
            target[:, :, 1], storm_labels.labels(*images)[2:-2, 2:-2]
        )
        np.testing.assert_array_equal(target.sum(-1)[..., 0], target.sum(-1)[..., 1])
        with self.assertRaises(ValueError):
            eq.targets(pos[None, :, :90])

    def test_both_times_and_unions_nested(self) -> None:
        rng = np.random.default_rng(200)
        offset = torch.tensor(rng.uniform(-6, 6, (2048, 2)), dtype=torch.float32)
        pred = torch.tensor(
            rng.uniform(-8, 8, (2048, 6)), dtype=torch.float32, requires_grad=True
        )
        j = eq.probabilities(offset, pred)
        p = j.detach().numpy()
        self.assertGreaterEqual(p.min(), -1e-6)
        np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
        dry, on, clear, stay = np.moveaxis(p, -1, 0)
        for s in (on + stay, clear + stay, stay, 1 - dry):
            self.assertTrue((s[:, 0] + 2e-6 >= s[:, 1]).all())
        y = torch.from_numpy(rng.integers(0, 6, p.shape).astype("f"))
        loss = eq.loss(j, pred, y)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_no_alternate_image_or_observation_as_feature(self) -> None:
        weather = np.full((36, len(echo_training.COLUMNS)), 0.12, "f2")
        weather[:, 1] = 0.27
        for family in eq.GROUPS:
            x = eq.features(weather, family)
            altered = weather.copy()
            for label in eq.IGNORE:
                altered[:, echo_training.COLUMNS.index(label)] = np.nan
            np.testing.assert_array_equal(x, eq.features(altered, family))
            estimate, _ = eq.Joint(family)(torch.from_numpy(x))
            table = estimate.detach().numpy()
            np.testing.assert_allclose(
                (table[:, :, 1] + table[:, :, 3])[:, 0], weather[:, 1], atol=2e-5
            )
            self.assertTrue(np.isfinite(fit.scores(np.ones_like(table), table)).all())
        weather[:, 0] = 0.9
        with self.assertRaises(ValueError):
            eq.features(weather, "point")

    def test_change_probabilities_do_not_depend_on_targets(self) -> None:
        features = torch.zeros((24, 2 + len(eq.columns("path"))))
        model = eq.Joint("path")
        joint, theta = model(features)
        self.assertTrue(torch.isfinite(eq.loss(joint, theta, torch.zeros_like(joint))))
        q, _ = model(features)
        torch.testing.assert_close(q, joint)
        self.assertFalse(torch.all(joint[..., 1] == joint[..., 3]))
