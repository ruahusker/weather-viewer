"""Smoke tests for PhaseResNet-v2 bounded logit deltas and probability normalization."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.phase import probabilities
from pipeline.plains.train_phase_v2 import IN_DIM, PhaseResNet


class TestPhaseV2(unittest.TestCase):
    def test_forward_shape_bounded_and_probs_valid(self) -> None:
        net = PhaseResNet(in_dim=IN_DIM, dim=64, blocks=2, dropout=0.1).eval()
        x = torch.randn(24, IN_DIM) * 5.0
        with torch.inference_mode():
            delta = net(x).numpy()
        self.assertEqual(delta.shape, (24, 3))
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(np.abs(delta) <= 3.0 + 1e-6))
        probs = probabilities(delta)
        self.assertEqual(probs.shape, (24, 3))
        self.assertTrue(np.isfinite(probs).all())
        self.assertTrue(np.all(probs >= 0.0))
        self.assertTrue(np.all(probs.sum(axis=1) <= 1.0 + 1e-6))


if __name__ == "__main__":
    unittest.main()
