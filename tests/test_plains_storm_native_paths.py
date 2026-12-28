"""Pre-generator native onset, estimated survival and unknown-path tests."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.fart_unified import formation, path_model
from scripts.fart_unified import joint_support as joint
from scripts.fart_unified import transition_model as net


class Mixture(unittest.TestCase):
    def setUp(self) -> None:
        self.q = np.full((2, 32, 32, len(formation.TARGETS)), 0.25, "f")
        self.q[..., formation.TARGETS.index("onset")] = 0.75
        self.state = np.zeros((2, 2, path_model.N, 32, 32), "f")
        self.code = np.zeros((2, 128, 128), "u1")
        self.dry = np.full(self.code.shape, True)
        self.valid = self.dry.copy()

    def field(self) -> np.ndarray:
        return joint.combine(self.q, self.state, self.code, self.dry, self.valid)

    def test_probability_of_recent_dry_versus_joint_wet_mass(self) -> None:
        # Two fixed forecast pairs predict different measured histories.
        z = torch.zeros((2, net.PREDICT + 2 * path_model.AUX, 32, 32))
        a = net.PREDICT
        z[:, a : a + path_model.AUX] = np.log(0.25)
        z[:, a : a + 4] = torch.tensor([0.6, 0.1, 0.2, 0.1]).log()[:, None, None]
        z[:, a + 4 : a + 8] = torch.tensor([0.1, 0.3, 0.15, 0.45]).log()[:, None, None]
        b = a + path_model.AUX
        z[:, b + 1] = np.log(3.0)
        z[:, b + 3] = np.log(1 / 3)
        z[:, b + 5] = np.log(3.0)
        z[:, b + 7] = np.log(1 / 3)
        prob = joint.masses(z).numpy()
        np.testing.assert_allclose(prob[0, :, 0, 0, 0], [0.8, 0.1], rtol=1e-6)
        np.testing.assert_allclose(prob[0, :, 1, 0, 0], [0.25, 0.3375], rtol=1e-6)
        z[:, a + 16 : a + 32] = 100
        z[:, b + 16 :] = 100
        np.testing.assert_array_equal(joint.masses(z).numpy(), prob)
        with self.assertRaises(ValueError):
            joint.masses(z[:, : net.PREDICT])

    def test_current_cell_is_a_mixture(self) -> None:
        self.state[:, 0, 0] = 0.8
        self.state[:, 1, 0] = 0.1
        self.state[:, 0, 1] = 0.2
        self.state[:, 1, 1] = 0.35
        self.code[:, 1] = 1
        self.code[:, 2] = path_model.MISSING
        self.code[:, 3] = 3
        self.state[:, 1, 3] = 1.0
        self.valid[:, 3] = False
        # Four cells each for dry, recently wet, unknown and masked out.
        got = self.field()
        np.testing.assert_allclose(got[:, 0], (0.7 + 0.5 + 0.25) / 3, atol=2e-7)
        np.testing.assert_allclose(got[:, 1:], 0.7, atol=2e-7)
        self.dry[:, 1] = False
        np.testing.assert_allclose(self.field()[:, 0], (0.7 + 0.25) / 2, atol=2e-7)

    def test_unknowns_retain_dry_marginal(self) -> None:
        self.state[:, 0] = 1.0
        self.code[:] = path_model.MISSING
        np.testing.assert_array_equal(self.field(), 0.25)
        self.code[:] = 1
        self.dry[:] = False
        np.testing.assert_array_equal(self.field(), 0.25)
        self.dry[:] = True
        self.valid[:] = False
        np.testing.assert_array_equal(self.field(), 0.25)

    def test_conserves_probability_mass(self) -> None:
        self.state[:, 1] = 0.9
        self.state[:, 0] = 0.11
        with self.assertRaises(ValueError):
            self.field()
        self.state[:, 0] = 0.1
        self.q[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.field()
        self.q[0, 0, 0, 0] = 0
        self.code[0, 0, 0] = 5
        with self.assertRaises(ValueError):
            self.field()
        for g in ("reserve", "triplets", "train"):
            with self.assertRaises(ValueError):
                joint.settings(g, "a", "b", "c", "tail")

    def test_ensemble_average_must_use_joint_probability(self) -> None:
        z = torch.zeros((2, net.PREDICT + 2 * path_model.AUX, 32, 32))
        a = net.PREDICT
        z[:, a : a + path_model.AUX] = np.log(0.25)
        z[0, a : a + 4] = torch.tensor([0.45, 0.05, 0.45, 0.05]).log()[:, None, None]
        z[1, a : a + 4] = torch.tensor([0.05, 0.45, 0.05, 0.45]).log()[:, None, None]
        z[0, a + path_model.AUX :] = np.log(9.0)
        z[1, a + path_model.AUX :] = np.log(1 / 9)
        joint_mean = joint.masses(z).mean(0)
        self.assertAlmostEqual(float(joint_mean[1, 0, 0, 0]), 0.09, places=6)
        self.assertNotAlmostEqual(float(joint_mean[1, 0, 0, 0]), 0.25)
