"""Smoke tests for SurfaceResNet-v2 feature augmentation and physical bounds."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.precip_cases import WIDTH
from pipeline.plains.surface_response import CAP
from pipeline.plains.train_response_v2 import IN_DIM, SurfaceResNet, aug_features


class TestSurfaceResponseV2(unittest.TestCase):
    def test_aug_features_shape_and_finite(self) -> None:
        rng = np.random.default_rng(19)
        x = rng.normal(scale=4.0, size=(24, WIDTH)).astype(np.float32)
        x[:, 25] = rng.integers(1, 61, size=24).astype(np.float32)
        z = aug_features(x)
        self.assertEqual(z.shape, (24, IN_DIM))
        self.assertTrue(np.isfinite(z).all())

    def test_output_bounded_strictly_within_cap(self) -> None:
        rng = np.random.default_rng(23)
        x = rng.normal(scale=12.0, size=(16, WIDTH)).astype(np.float32)
        x[:, 25] = np.linspace(1, 60, 16, dtype=np.float32)
        z = torch.from_numpy(aug_features(x))
        net = SurfaceResNet(IN_DIM, dim=64, blocks=2, dropout=0.1).eval()
        with torch.inference_mode():
            delta = net(z).numpy()
        self.assertEqual(delta.shape, (16, len(CAP)))
        self.assertTrue(np.isfinite(delta).all())
        self.assertTrue(np.all(np.abs(delta) <= CAP[None, :] + 1e-6))


if __name__ == "__main__":
    unittest.main()
