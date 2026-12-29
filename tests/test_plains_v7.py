"""Unit tests for PlainsNet-v7, NeuralAtmosV2Adapter, and echo_scores cleanliness."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import buoys, echo_scores
from pipeline.plains.archive import catalog
from pipeline.plains.mslp_specialist import ARCTIC_RAOB_DIM, ARCTIC_SURF_DIM
from pipeline.plains.network import Batch
from pipeline.plains.observations import LEVELS, UPPER
from pipeline.plains.plains_v7 import (
    NA_V2_CHANNELS,
    NeuralAtmosV2Adapter,
    PlainsNetV7,
    load_v7_checkpoint,
    save_v7_checkpoint,
)
from pipeline.plains.records import LAGS, UPPER_LAGS, coordinates
from pipeline.plains.training import build


class TestPlainsV7(unittest.TestCase):
    def test_not_in_echo_scores_dependencies(self) -> None:
        self.assertNotIn("plains_v7", echo_scores.DEPENDENCIES)
        self.assertNotIn("train_plains_v7", echo_scores.DEPENDENCIES)

    def test_neural_atmos_v2_adapter_zero_init_and_shape(self) -> None:
        ad = NeuralAtmosV2Adapter(in_dim=NA_V2_CHANNELS, out_dim=128, hidden=64)
        knots = torch.randn(2, 23, 12, NA_V2_CHANNELS)
        leads = torch.tensor([[3, 12, 24, 60], [6, 18, 36, 48]])
        out = ad(knots, leads)
        self.assertEqual(out.shape, (2, 4, 12, 128))
        self.assertTrue(torch.allclose(out, torch.zeros_like(out)))

    def test_plains_v7_forward_backward_and_roundtrip(self) -> None:
        sites = catalog()
        coords = coordinates(sites["surface"])
        radios = coordinates(sites["balloons"])
        n_surf, n_raob, n_as, n_ar = len(coords), len(radios), 8, 4
        as_coords = np.column_stack((
            np.linspace(-150, -70, n_as),
            np.linspace(55, 70, n_as),
            np.full(n_as, 100.0),
        )).astype(np.float32)
        ar_coords = np.column_stack((
            np.linspace(-148, -75, n_ar),
            np.linspace(58, 71, n_ar),
            np.full(n_ar, 120.0),
        )).astype(np.float32)
        normals = np.zeros((n_surf, 2, 19), dtype=np.float32)
        mslp_normals = np.full((n_surf, 19), 15.0, dtype=np.float32)
        alt_a = np.zeros(n_surf, dtype=np.float32)
        alt_b = np.zeros(n_surf, dtype=np.float32)

        base = build(normals, depth=2, dropout=0.0, upstream=False, adaptive=False, evolve=False)
        model = PlainsNetV7(base, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords)

        n_past = len(LAGS)
        n_ulag = len(UPPER_LAGS)
        bsz, n_l, n_q = 2, 4, 5
        past_t = torch.zeros(bsz, n_past, 19)
        past_t[..., 0] = 1.0
        fut_t = torch.zeros(bsz, n_l, 19)
        fut_t[..., 0] = 1.0
        bat = Batch(
            surface=torch.zeros(bsz, n_past, n_surf, 16),
            upper=torch.zeros(bsz, n_ulag, n_raob, len(LEVELS), len(UPPER)),
            past=past_t,
            future=fut_t,
            leads=torch.tensor([[3, 12, 24, 60], [3, 12, 24, 60]]),
            age=torch.zeros(bsz, 1),
            evolution_times=torch.zeros(bsz, 1, 19),
            balloon_times=torch.zeros(bsz, 5, 19),
            balloon_leads=torch.tensor([[12, 24, 36, 48, 60], [12, 24, 36, 48, 60]]),
        )
        bseq = torch.full((bsz, len(buoys.LAGS), buoys.SITES, buoys.CHANNELS), float("nan"))
        q = torch.tensor([0, 3, 7, 11, 15], dtype=torch.long)
        sk = torch.randn(bsz, 23, n_q, NA_V2_CHANNELS)
        rk = torch.randn(bsz, 23, n_raob, NA_V2_CHANNELS)
        as_x = torch.zeros(bsz, n_as, ARCTIC_SURF_DIM)
        ar_x = torch.zeros(bsz, n_ar, ARCTIC_RAOB_DIM)

        f, a = model(bat, bseq, q, sk, rk, arctic_surf_x=as_x, arctic_raob_x=ar_x)
        self.assertEqual(f.shape, (bsz, n_l, n_q, 18))
        self.assertEqual(a.shape, (bsz, 5, n_raob, len(LEVELS), len(UPPER)))
        self.assertTrue(torch.isfinite(f).all())
        self.assertTrue(torch.isfinite(a).all())
        (f.mean() + a.mean()).backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
        self.assertTrue(np.isfinite(gnorm) and gnorm > 0.0)

        model.eval()
        with torch.no_grad():
            f_eval, a_eval = model(bat, bseq, q, sk, rk, arctic_surf_x=as_x, arctic_raob_x=ar_x)
        with tempfile.TemporaryDirectory() as td:
            ck = Path(td) / "v7.pt"
            meta = {"depth": 2, "dropout": 0.0, "upstream": False, "adaptive": False, "evolve": False}
            save_v7_checkpoint(model, ck, meta)
            loaded, m2 = load_v7_checkpoint(
                ck, normals, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, "cpu"
            )
            self.assertEqual(m2["depth"], 2)
            with torch.no_grad():
                f2, a2 = loaded(bat, bseq, q, sk, rk, arctic_surf_x=as_x, arctic_raob_x=ar_x)
            self.assertTrue(torch.allclose(f_eval, f2))
            self.assertTrue(torch.allclose(a_eval, a2))


if __name__ == "__main__":
    unittest.main()
