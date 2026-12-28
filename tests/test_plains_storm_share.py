"""Regression tests for conditional spatial likelihood and transfer."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.fart_unified import (
    features,
    network,
    share,
    share_forecast,
    share_score,
    transfer,
)


class ShareTest(unittest.TestCase):
    def example(self) -> tuple:
        y = torch.zeros(2, 4, 32, 32)
        y[:, 0] = 16
        y[0, 0, 8:15, 5:21] = 8
        y[0, 2, 8:15, 5:21] = 8
        y[:, :, 0:2] = 0
        z = torch.zeros(2, 3, 32, 32)
        z[0, :, 8:15, 5:21] = 1
        return z, y

    def test_likelihood_constant_and_missing(self) -> None:
        z, y = self.example()
        for w in share.SCALES:
            g, f = share.terms(z, y, w)
            same, _ = share.terms(z + 0.7, y, w)
            torch.testing.assert_close(
                g / f.clamp_min(1), same / f.clamp_min(1), atol=2.0e-5, rtol=2.0e-5
            )
            self.assertTrue(torch.all(g[1] == 0))
            a, b = share.terms(torch.zeros_like(z), y, w)
            self.assertFalse(a.any())
            torch.testing.assert_close(b, f)
            self.assertGreater(g[0, 1], 0)
        z.requires_grad_()
        loss = share.objective(z, y, torch.tensor([13, 55]))
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(z.grad[1].any())
        self.assertFalse(z.grad[:, :, 0:2].any())

    def test_independent_score_matches_torch(self) -> None:
        z, y = self.example()
        obs = np.full((2, 128, 128), -10.0, "f")
        obs[:, :8] = np.nan
        obs[0, 32:60:2, 20:84] = 32
        g, f = share.terms(z, y, 32)
        u = share_score.information(z[:, 1:2].numpy(), obs)
        np.testing.assert_allclose(u[:, 0], f[:, 1].numpy())
        np.testing.assert_allclose(u[:, 1], g[:, 1].numpy(), rtol=1.0e-5, atol=1.0e-5)
        self.assertLess(share_score.information(-z[:, 1:2].numpy(), obs)[0, 1], 0.0)

    def test_model_has_no_radar_dependency(self) -> None:
        x = torch.randn(4, network.TOTAL, 32, 32)
        x[:, features.WX.index("valid")] = 1
        with torch.no_grad():
            for kind in share.SOURCES:
                m = share.Share(kind, 8).eval()
                y = m(x)
                x[:, network.SKY :] += 20
                torch.testing.assert_close(m(x), y)
                self.assertLessEqual(y.abs().max(), 2.5)
                a = x.clone()
                a[:, network.WX :] += 1
                if kind == "weather":
                    torch.testing.assert_close(m(a), y)

    def test_spatial_prediction_boundary_and_validation(self) -> None:
        ens = {name: [share.Share(name, 8).eval()] for name in share.SOURCES}
        x = np.random.default_rng(3).normal(size=(3, 32, 32, network.SKY)).astype("f")
        x[..., features.WX.index("valid")] = 1
        h = np.array([12, 13, 60])
        z = share_forecast.predict(x, h, ens, "cpu")
        share_forecast.check(z, h)
        self.assertFalse(z[0].any())
        self.assertTrue(z[1:].any())
        z[0] = 1.0
        with self.assertRaises(ValueError):
            share_forecast.check(z, h)
        with self.assertRaises(ValueError):
            share_forecast.Sealed(None, "trial", "reserve", "")

    def test_equal_count_score_and_no_forecast_area(self) -> None:
        y = np.zeros((3, 128, 128), "f")
        z = np.zeros((3, 2, 32, 32), "f")
        y[0, :16, :16] = 30
        b = np.zeros_like(y)
        b[0, 70:75, 70:75] = 20
        z[0, 0, :4, :4] = 0.8
        y[2] = np.nan
        scores = share_score.area(z, y, b, 124)
        np.testing.assert_array_equal(scores[0, :, 2], [25, 25, 25])
        self.assertEqual(scores[0, 1, 3], 25)
        self.assertEqual(scores[0, 0, 3], 0)
        self.assertFalse(scores[2].any())


class TransferTest(unittest.TestCase):
    def test_constant_and_zero_power(self) -> None:
        p = np.full((128, 128), 1.2, "f")
        w = np.ones_like(p)
        np.testing.assert_allclose(transfer.anomaly(p, w, True), 0, atol=2.0e-6)
        self.assertFalse(transfer.anomaly(p, w * 0, True).any())
        np.testing.assert_allclose(transfer.anomaly(p, w, False), p)

    def test_directions_and_protected_areas(self) -> None:
        n = 6
        x = np.full((n, 128, 128), 20, "f")
        x[:, :, 61:63] = 35
        x[:, :, 63:65] = 40
        x[:, :, 65:67] = 4.9
        mask = np.ones_like(x, bool)
        mask[:, 10, 10] = False
        z = np.zeros((n, 2, 32, 32, 3), "f")
        z[:, :, :, :16, 1] = 0.5
        z[:, :, :, 16:, 1] = -0.5
        h = np.array([13, 15, 16, 41, 60, 61])
        m = transfer.apply(x, z, h, mask, "local")
        np.testing.assert_array_equal(x[[0, 1, 5]], m[[0, 1, 5]])
        np.testing.assert_array_equal(x[~mask], m[~mask])
        np.testing.assert_array_equal(x[:, :, 61:67], m[:, :, 61:67])
        self.assertGreater(m[3, 32, 53], 20)
        self.assertLess(m[3, 32, 73], 20)
        rev = transfer.apply(x, z, h, mask, "rotated")
        self.assertLess(rev[3, 32, 53], 20)
        self.assertGreater(rev[3, 32, 73], 20)
        np.testing.assert_array_equal(m >= 5, x >= 5)
        np.testing.assert_array_equal(m >= 35, x >= 35)


class EchoStructureTest(unittest.TestCase):
    def test_condition_on_the_other_pixels_only(self) -> None:
        from scripts.fart_unified import structure

        y = np.zeros((128, 128), "f")
        y[64, 64] = 25
        y[64, 65] = 27
        groups, info = structure.terms(y, y, y)
        np.testing.assert_array_equal(groups, 0)
        np.testing.assert_allclose(info[0, 0, :3], [2, 2 / 8, 2 / (128**2 - 1)])
        y[64, 65] = np.nan
        _, empty = structure.terms(y, y, y)
        self.assertFalse(empty[0].any())
        self.assertEqual(empty[1, 0, 0], 1)
        self.assertEqual(empty[1, 0, 1], 0)

    def test_symmetric_exchange_closure_and_boundary(self) -> None:
        from scripts.fart_unified import exchange as e

        rng = np.random.default_rng(204)
        for shape in ((7, 11), (40, 40), (118, 129)):
            rate = rng.uniform(e.MIN, e.MAX, shape)
            mask = rng.uniform(size=shape) > 0.25
            score = rng.uniform(size=shape)
            for strength in (-1.0, 0.4, 1.0):
                other = e.exchange(rate, score, mask, strength, 6)
                self.assertAlmostEqual(other.sum(), rate.sum(), places=7)
                np.testing.assert_array_equal(other[~mask], rate[~mask])
                self.assertTrue(np.all((other >= e.MIN) & (other <= e.MAX)))
        with self.assertRaises(ValueError):
            e.exchange(rate, score, mask, 1.01, 6)

    def test_exchange_moves_proxies_not_coverage(self) -> None:
        from scripts.fart_unified import exchange as e

        fld = np.full((4, 128, 128), 12.0, "f")
        fld[:, 40:85, 40:85] = 26.0
        fld[:, 62:67, 62:67] = 45
        fld[:, :10] = 0
        valid = np.ones_like(fld, bool)
        h = np.array([15, 16, 40, 61])
        r = e.apply(fld, valid, h, list(e.METHODS))
        for field in r.values():
            np.testing.assert_array_equal(field >= 5, fld >= 5)
            np.testing.assert_array_equal(field >= 35, fld >= 35)
            np.testing.assert_array_equal(field[fld >= 35], fld[fld >= 35])
            np.testing.assert_array_equal(field[[0, 3]], fld[[0, 3]])
            np.testing.assert_allclose(
                e.rate(field).sum((1, 2)), e.rate(fld).sum((1, 2)), rtol=1.0e-6
            )
        self.assertLess(r["outward"][2, 60, 41], 26)
        self.assertGreater(r["outward"][2, 60, 37], 12)
        self.assertGreater(r["reverse"][2, 60, 41], 26)
