"""Unit tests for 21 km multi-sensor NeuralAtmosV2Core."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.neural_atmos_v2 import (
    ATMOS_V2_CTX_CH,
    ATMOS_V2_STATE_CH,
    NeuralAtmosV2Core,
    NeuralAtmosV2Grid,
    T925_OFF,
    TD925_OFF,
    decode_goes_ctx,
)


class TestNeuralAtmosV2(unittest.TestCase):
    def test_grid_projection_roundtrip(self) -> None:
        g = NeuralAtmosV2Grid()
        lat, lon = g.latlon()
        self.assertEqual(lat.shape, (240, 384))
        lons = np.array([-130.0, -110.0, -85.0], dtype=np.float32)
        lats = np.array([32.0, 44.0, 54.0], dtype=np.float32)
        c, r = g.project(lons, lats)
        self.assertTrue(np.all((c > 0) & (c < 383)))
        self.assertTrue(np.all((r > 0) & (r < 239)))

    def test_decode_goes_ctx_masking(self) -> None:
        u8 = torch.zeros(2, 6, 16, 16, dtype=torch.uint8)
        u8[0, :, 2:10, 2:10] = 120
        out = decode_goes_ctx(u8)
        self.assertEqual(out.shape, (2, 7, 16, 16))
        self.assertTrue(torch.allclose(out[1], torch.zeros_like(out[1])))
        self.assertEqual(float(out[0, 6, 5, 5].item()), 1.0)
        self.assertEqual(float(out[0, 6, 0, 0].item()), 0.0)
        self.assertTrue(torch.isfinite(out).all())

    def test_step_and_forward_finite_and_constraints(self) -> None:
        g = NeuralAtmosV2Grid()
        m = NeuralAtmosV2Core(grid=g, widths=(16, 24, 32, 48), use_checkpoint=True)
        m.train()
        s0 = torch.randn(1, ATMOS_V2_STATE_CH, g.ny, g.nx) * 0.2
        ctx = torch.zeros(1, ATMOS_V2_CTX_CH, g.ny, g.nx)
        ih = torch.tensor([1000], dtype=torch.long)
        out, aux = m(s0, ctx, ih, (0, 3, 6), return_aux=True)
        self.assertEqual(out.shape, (1, 3, ATMOS_V2_STATE_CH, g.ny, g.nx))
        self.assertEqual(aux["wet_logit"].shape, (1, 3, 1, g.ny, g.nx))
        self.assertEqual(aux["sat700_logit"].shape, (1, 3, 2, g.ny, g.nx))
        self.assertTrue(torch.isfinite(out).all())
        # Verify soft Td <= T at 925 hPa
        self.assertTrue(bool((out[:, 1:, 8] <= out[:, 1:, 7] + (T925_OFF - TD925_OFF) + 1e-4).all()))
        loss = out.mean() + aux["wet_logit"].mean() + aux["sat700_logit"].mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))


if __name__ == "__main__":
    unittest.main()
