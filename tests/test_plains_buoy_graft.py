"""Unit tests for zero-initialized NDBC buoy cross-attention graft onto v2a."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.buoy_graft import BuoyGraftedPlainsNet, lead_ramp
from pipeline.plains.network import PlainsNet, batch
from pipeline.plains.records import LAGS, N_COEF, UPPER_LAGS, Window
from pipeline.plains.synoptic_net import BUOY_LAGS, BUOY_RAW_CH


def _synthetic_inputs(n_s: int = 24, n_r: int = 6):
    rng = np.random.default_rng(13)
    coords = np.column_stack((
        rng.uniform(-105, -88, n_s),
        rng.uniform(35, 45, n_s),
        rng.uniform(100, 600, n_s),
    )).astype(np.float32)
    radios = np.column_stack((
        rng.uniform(-104, -89, n_r),
        rng.uniform(36, 44, n_r),
        rng.uniform(200, 500, n_r),
    )).astype(np.float32)
    normals = rng.normal(scale=0.1, size=(n_s, 2, N_COEF)).astype(np.float32)
    win = Window(
        hours=np.array([491000, 491012], dtype=np.int64),
        surface=rng.normal(size=(2, len(LAGS), n_s, 16)).astype(np.float32),
        upper=rng.normal(size=(2, len(UPPER_LAGS), n_r, 8, 5)).astype(np.float32),
    )
    buoy_seq = rng.normal(loc=1013.0, scale=5.0, size=(2, len(BUOY_LAGS), 20, BUOY_RAW_CH)).astype(np.float32)
    buoy_seq[..., 1:] = rng.normal(scale=4.0, size=(2, len(BUOY_LAGS), 20, BUOY_RAW_CH - 1)).astype(np.float32)
    return coords, radios, normals, win, buoy_seq


class TestBuoyGraft(unittest.TestCase):
    def test_lead_ramp_zero_through_f06_one_at_f24(self) -> None:
        leads = torch.tensor([[0, 1, 3, 6, 15, 24, 48, 60]])
        r = lead_ramp(leads)[0].numpy()
        np.testing.assert_allclose(r[:4], 0.0, atol=1e-6)
        self.assertAlmostEqual(float(r[4]), 0.5, places=4)
        np.testing.assert_allclose(r[5:], 1.0, atol=1e-6)

    def test_zero_init_matches_base_bit_for_bit_and_nan_buoys_safe(self) -> None:
        coords, radios, normals, win, buoy_seq = _synthetic_inputs()
        base = PlainsNet(coords, radios, normals, depth=2, upstream=True, adaptive=True, evolve=True).eval()
        graft = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.0).eval()
        leads = np.array([1, 6, 12, 24, 48], dtype=np.int64)
        b = batch(win, leads)
        q = torch.arange(len(coords), dtype=torch.long)

        with torch.inference_mode():
            f_base, a_base = base(b, q)
            f_graft, a_graft = graft(b, torch.from_numpy(buoy_seq), q)
            torch.testing.assert_close(f_graft, f_base, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(a_graft, a_base, atol=1e-6, rtol=1e-6)

            # Perturb adapter output weights -> F01/F06 MUST stay identical to base, F24+ must change!
            graft.adapter.out_surface.weight.fill_(0.05)
            f_on, _ = graft(b, torch.from_numpy(buoy_seq), q)
            f_nan, _ = graft(b, torch.full_like(torch.from_numpy(buoy_seq), float("nan")), q)
            torch.testing.assert_close(f_on[:, :2], f_base[:, :2], atol=1e-6, rtol=1e-6)
            self.assertGreater(float((f_on[:, 3:] - f_base[:, 3:]).abs().max()), 1e-4)
            torch.testing.assert_close(f_nan, f_base, atol=1e-6, rtol=1e-6)
            self.assertTrue(torch.isfinite(f_on).all())

    def test_stage_a_freezes_base_and_flows_grad_to_adapter(self) -> None:
        coords, radios, normals, win, buoy_seq = _synthetic_inputs()
        base = PlainsNet(coords, radios, normals, depth=2, upstream=True, adaptive=False, evolve=False)
        graft = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.1)
        for p in graft.base.parameters():
            p.requires_grad_(False)
        leads = np.array([12, 24, 48], dtype=np.int64)
        b = batch(win, leads)
        q = torch.arange(len(coords), dtype=torch.long)
        f, a = graft(b, torch.from_numpy(buoy_seq), q)
        loss = f[..., 0].mean() + a[..., 0].mean()
        loss.backward()
        self.assertIsNotNone(graft.adapter.out_surface.weight.grad)
        self.assertGreater(float(graft.adapter.out_surface.weight.grad.abs().sum()), 0.0)
        self.assertTrue(all(p.grad is None for p in graft.base.parameters()))

    def test_bias_free_adapter_zero_on_nan_and_short_leads_with_valid_grads(self) -> None:
        coords, radios, normals, win, buoy_seq = _synthetic_inputs()
        base = PlainsNet(coords, radios, normals, depth=2, upstream=True, adaptive=True, evolve=True)
        graft = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.0, bias_free=True)
        self.assertIsNone(graft.adapter.out_surface.bias)
        self.assertIsNone(graft.adapter.out_air.bias)
        self.assertIsNone(graft.adapter.mix[1].bias)
        self.assertIsNone(graft.adapter.encode_b[-1].weight)
        torch.nn.init.xavier_uniform_(graft.adapter.out_surface.weight, gain=0.05)
        torch.nn.init.xavier_uniform_(graft.adapter.out_air.weight, gain=0.05)

        leads = np.array([1, 6, 12, 24, 48], dtype=np.int64)
        b = batch(win, leads)
        q = torch.arange(len(coords), dtype=torch.long)
        graft.eval()
        with torch.inference_mode():
            f_base, a_base = base(b, q)
            f_nan, a_nan = graft(b, torch.full_like(torch.from_numpy(buoy_seq), float("nan")), q)
            torch.testing.assert_close(f_nan, f_base, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(a_nan, a_base, atol=1e-6, rtol=1e-6)

            f_on, a_on = graft(b, torch.from_numpy(buoy_seq), q)
            torch.testing.assert_close(f_on[:, :2], f_base[:, :2], atol=1e-6, rtol=1e-6)
            self.assertGreater(float((f_on[:, 3:] - f_base[:, 3:]).abs().max()), 1e-4)
            self.assertTrue(torch.isfinite(f_on).all() and torch.isfinite(a_on).all())

        graft.train()
        f_tr, a_tr = graft(b, torch.from_numpy(buoy_seq), q)
        loss = f_tr[..., 0].mean() + a_tr[..., 0].mean()
        loss.backward()
        self.assertIsNotNone(graft.adapter.out_surface.weight.grad)
        self.assertIsNotNone(graft.adapter.out_air.weight.grad)
        self.assertTrue(torch.isfinite(graft.adapter.out_surface.weight.grad).all())
        self.assertTrue(torch.isfinite(graft.adapter.out_air.weight.grad).all())
        self.assertGreater(float(graft.adapter.out_surface.weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
