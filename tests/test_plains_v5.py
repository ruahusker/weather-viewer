"""Unit tests for end-to-end 100% obs-only PlainsNet-v5."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from pipeline.plains.mslp_specialist import ARCTIC_RAOB_DIM, ARCTIC_SURF_DIM
from pipeline.plains.network import Batch
from pipeline.plains.observations import LEVELS, SURFACE, UPPER
from pipeline.plains.plains_v5 import (
    ArcticUpstreamV5Adapter,
    KNOT_LEADS_V5,
    LIVE_ARCTIC_RAOBS,
    PlainsNetV5,
    fill_surface_mslp_with_alt,
    load_v5_checkpoint,
    save_v5_checkpoint,
)
from pipeline.plains.records import LAGS, N_COEF, UPPER_LAGS, UPPER_STEPS
from pipeline.plains.training import build


class PlainsV5Tests(unittest.TestCase):
    def test_fill_surface_mslp_with_alt_non_mutating(self) -> None:
        surf = torch.full((2, 7, 4, len(SURFACE)), float("nan"))
        surf[..., 0] = 85.0  # t_norm = +1.0
        surf[..., 6] = 15.0
        surf[..., 7] = 14.0
        surf[0, 0, 1, 6] = float("nan")  # must fill using 14 + 0.5 + 0.8*1.0 = 15.3
        alt_a = torch.tensor([0.0, 0.5, 0.0, 0.0])
        alt_b = torch.tensor([0.0, 0.8, 0.0, 0.0])
        out = fill_surface_mslp_with_alt(surf, alt_a, alt_b)
        self.assertTrue(torch.isnan(surf[0, 0, 1, 6]))  # caller untouched!
        self.assertAlmostEqual(float(out[0, 0, 0, 6]), 15.0, places=4)
        self.assertAlmostEqual(float(out[0, 0, 1, 6]), 15.3, places=4)

    def test_arctic_adapter_dropout_and_none_safety(self) -> None:
        rng = np.random.default_rng(19)
        s_c = rng.uniform([-110, 30, 0], [-75, 48, 1000], (10, 3)).astype(np.float32)
        r_c = rng.uniform([-110, 30, 0], [-75, 48, 1000], (5, 3)).astype(np.float32)
        as_c = rng.uniform([-160, 52, 0], [-65, 72, 300], (8, 3)).astype(np.float32)
        ar_c = rng.uniform([-160, 55, 0], [-65, 74, 300], (4, 3)).astype(np.float32)
        ad = ArcticUpstreamV5Adapter(s_c, r_c, as_c, ar_c, out_dim=128, hidden=32, raob_drop=0.45, full_drop=0.10)
        q = torch.arange(10)
        leads = torch.tensor([[1, 12, 24], [3, 18, 48]])
        bleads = torch.tensor([[6, 18], [12, 24]])
        # None safety
        s0, a0 = ad(None, None, leads, bleads, q)
        self.assertEqual(tuple(s0.shape), (2, 3, 10, 128))
        self.assertEqual(tuple(a0.shape), (2, 2, 5, 128))
        self.assertEqual(float(s0.abs().max()), 0.0)
        # Zero-init parity
        asx = torch.randn(2, 8, ARCTIC_SURF_DIM)
        arx = torch.randn(2, 4, ARCTIC_RAOB_DIM)
        ad.train()
        s1, a1 = ad(asx, arx, leads, bleads, q)
        self.assertTrue(torch.isfinite(s1).all() and torch.isfinite(a1).all())
        self.assertEqual(float(s1.abs().max()), 0.0)
        self.assertEqual(float(a1.abs().max()), 0.0)
        self.assertEqual(len(LIVE_ARCTIC_RAOBS), 8)
        self.assertEqual(len(KNOT_LEADS_V5), 23)


if __name__ == "__main__":
    unittest.main()
