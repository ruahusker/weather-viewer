"""Smoke tests for CeilingResNet-v2 outputs and probability normalization."""

from __future__ import annotations

import unittest

import torch

from pipeline.plains.ceiling import N_INPUTS
from pipeline.plains.train_ceiling_v2 import N_CLASSES, CeilingResNet


class TestCeilingV2(unittest.TestCase):
    def test_forward_shape_finite_and_probs_sum_to_one(self) -> None:
        net = CeilingResNet(in_dim=N_INPUTS, dim=64, blocks=2, dropout=0.1).eval()
        x = torch.randn(16, N_INPUTS)
        with torch.inference_mode():
            logits = net(x)
            probs = logits.softmax(dim=1)
        self.assertEqual(tuple(logits.shape), (16, N_CLASSES))
        self.assertTrue(torch.isfinite(probs).all())
        torch.testing.assert_close(probs.sum(dim=1), torch.ones(16), atol=1e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
