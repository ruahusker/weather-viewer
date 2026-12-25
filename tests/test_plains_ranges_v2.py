"""Smoke tests for RangesResNet-v2 outputs and positivity."""

from __future__ import annotations

import unittest

import torch

from pipeline.plains.train_ranges_v2 import IN_DIM, OUT_DIM, RangesResNet


class TestRangesV2(unittest.TestCase):
    def test_forward_shape_positive_and_finite(self) -> None:
        net = RangesResNet(in_dim=IN_DIM, dim=64, blocks=2, dropout=0.1).eval()
        x = torch.randn(16, IN_DIM)
        with torch.inference_mode():
            out = net(x)
        self.assertEqual(tuple(out.shape), (16, OUT_DIM))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(bool((out > 0).all()))


if __name__ == "__main__":
    unittest.main()
