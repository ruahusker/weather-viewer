"""Test paired forecast paths, radar-label isolation and conditional probabilities."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from scripts.fart_unified import path_model as model
from scripts.fart_unified import transition_data as data
from scripts.fart_unified import transition_fit as fit
from scripts.fart_unified import transition_forecast as prod
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_maps as maps
from scripts.fart_unified import transition_model as net


def sample() -> data.Data:
    h = np.array([4, 9, 10, 12, 13, 18, 36, 60], "i4")
    rng = np.random.default_rng(431)
    n = len(h)
    frame = Mock(spec=src.Frame)
    frame.inputs.return_value = rng.random((n, 32, 32, src.CHANNELS)).astype("f2")
    y = rng.integers(1, 3, (n, 128, 128), dtype="u1")
    y[:, :6] = 0

    def history() -> tuple:
        return tuple(
            rng.integers(0, 256, (n, 2, 128, 128), dtype="u1") for _ in range(2)
        )

    past = history()
    x = model.inputs(frame, past)
    c = model.counts(y, past, history())
    return data.Data(
        *(torch.from_numpy(a) for a in (x, net.weights(h), y, c)),
        h,
        np.full(n, 2020),
        h + 460000,
    )


class PairedPaths(unittest.TestCase):
    def test_encoding(self) -> None:
        z = np.zeros((1, 2, 128, 128), "u1")
        z[0, 0, 0, :8] = [0, 80, 79, 80, 255, 80, 254, 255]
        z[0, 1, 0, :8] = [0, 79, 80, 81, 80, 255, 0, 255]
        self.assertEqual(model.states(z)[0, 0, :8].tolist(), [0, 1, 2, 3, 4, 4, 1, 4])
        with self.assertRaises(ValueError):
            model.states(z.astype("i2"))

    def test_joint_counts_missing_data(self) -> None:
        z = np.zeros((1, 2, 128, 128), "u1")
        y = np.zeros((1, 128, 128), "u1")
        y[0, 0, :4] = [1, 2, 2, 1]
        y[0, 1, 0] = 2
        z[0, 0, 0, :4] = [0, 80, 79, 80]
        z[0, 1, 0, :4] = [0, 79, 80, 81]
        z[0, 1, 1, 0] = 255
        obs = z.copy()
        obs[0, 1, 0, 0] = 255
        obs[0, 0, 0, 1] = 0
        c = model.counts(y, (z, z), (obs, z))
        self.assertEqual(c.shape, (1, 32, 32, 80))
        bins = c[0, 0, 0].reshape(2, 4, 5, 2)
        self.assertEqual(int(c.sum()), 8)
        self.assertEqual(int(bins[0, 0, 4, 0]), 1)
        self.assertEqual(int(bins[0, 1, 0, 1]), 1)
        self.assertEqual(int(bins[1, 1, 1, 1]), 1)
        self.assertEqual(int(bins[0, 2, 2, 1]), 1)
        self.assertEqual(int(bins[0, 3, 3, 0]), 1)
        direct, n, b = model.known(torch.from_numpy(c).permute(0, 3, 1, 2).float())
        self.assertEqual(direct[0, :, 0, 0].tolist(), [1, 0, 1, 1, 1, 1, 1, 0] * 2)
        self.assertEqual(int(n.sum()), 7)
        self.assertEqual(int(b.sum()), 4)
        self.assertEqual(int(model.counts(y * 0, (z, z), (obs, z)).sum()), 0)
        with self.assertRaises(ValueError):
            model.counts(y + 2, (z, z), (obs, z))

    def test_features_do_not_include_truth(self) -> None:
        z = np.zeros((1, 2, 128, 128), "u1")
        z[0, 0, 0, :4] = [0, 80, 79, 80]
        z[0, 1, 0, :4] = [0, 79, 80, 81]
        z[0, 1, 1, 0] = 255
        m = Mock(spec=src.Frame)
        m.inputs.return_value = np.zeros((1, 32, 32, src.CHANNELS), "f2")
        a = model.inputs(m, (z, np.full_like(z, 255)))
        self.assertEqual(a.shape, (1, 32, 32, model.INPUT))
        self.assertEqual(a.dtype, np.float16)
        self.assertEqual(
            a[0, 0, 0, -8:].tolist(), [12 / 16, 1 / 16, 1 / 16, 1 / 16, 0, 0, 0, 0]
        )
        self.assertEqual(float(a[0, 0, 0, -8:].sum()), 15 / 16)
        self.assertEqual(float(a[0, 1, 0, -8:].sum()), 1)

    def test_forecast_conditions_do_not_leak_radar_history(self) -> None:
        d = sample()
        x, h, y, c = d.take(np.arange(3), "cpu")
        m = fit.network("path").eval()
        with torch.no_grad():
            m.output.weight.normal_(std=0.01)
        z = m(x, h)
        a = c.reshape(3, 8, 5, 2, 32, 32).roll(1, 2).reshape_as(c)
        self.assertTrue(
            torch.equal(
                model.loss(z, x, y, c, "path", 1), model.loss(z, x, y, a, "path", 1)
            )
        )
        self.assertFalse(
            torch.equal(
                model.loss(z, x, y, c, "latent", 1), model.loss(z, x, y, a, "latent", 1)
            )
        )
        self.assertTrue(torch.equal(model.stats(z, x, y, c), model.stats(z, x, y, a)))
        saved = model.expected(z, x)
        other = z.clone()
        other[:, net.PREDICT :] = 100
        self.assertTrue(torch.equal(saved, model.expected(other, x)))

    def test_native_and_pooled_predictions_agree_for_constant_fields(self) -> None:
        rng = np.random.default_rng(13)
        past = tuple(
            rng.integers(0, 256, (2, 2, 128, 128), dtype="u1") for _ in range(2)
        )
        m = Mock(spec=src.Frame)
        m.inputs.return_value = np.zeros((2, 32, 32, src.CHANNELS), "f2")
        x = torch.from_numpy(model.inputs(m, past)).permute(0, 3, 1, 2).float()
        z = torch.randn(2, net.PREDICT, 1, 1).expand(-1, -1, 32, 32)
        valid = np.ones((2, 32, 32), "f")
        a, p = prod.native(z.numpy(), valid, past, "latent")
        pooled = p.reshape(2, 32, 4, 32, 4).mean((2, 4))
        np.testing.assert_allclose(pooled, model.expected(z, x).numpy(), atol=2e-7)
        unknown = tuple(np.full_like(u, 255) for u in past)
        _, missing = prod.native(z.numpy(), valid, unknown, "path")
        np.testing.assert_array_equal(a, missing)

    def test_weighted_paths(self) -> None:
        raw = torch.zeros(1, 1 + 2 * model.AUX, 32, 32)
        raw[:, 1:5] = torch.tensor([0.1, 0.2, 0.4, 0.3]).log()[None, :, None, None]
        v = torch.tensor([-2.0, 1.0, 0.0, 0.5])
        raw[:, 1 + model.AUX : 5 + model.AUX] = (4 * torch.atanh(v / 4))[
            None, :, None, None
        ]
        z = model.mixture(raw, torch.zeros(1, 1, 32, 32))
        self.assertAlmostEqual(
            float(z[0, 1, 0, 0].sigmoid()),
            float((v.sigmoid() * torch.tensor([0.1, 0.2, 0.4, 0.3])).sum()),
            places=6,
        )
        self.assertEqual(float(z[0, 2, 0, 0]), 0)

    def test_empty_and_missing(self) -> None:
        z = torch.randn(1, net.PREDICT + 2 * model.AUX, 32, 32, requires_grad=True)
        x = torch.zeros(1, model.INPUT, 32, 32)
        c = torch.zeros(1, model.COUNTS, 32, 32)
        y = torch.zeros(1, 128, 128)
        result = model.loss(z, x, y, c, "latent", 8)
        result.backward()
        self.assertTrue(torch.isfinite(result))
        self.assertEqual(float(z.grad.abs().max()), 0)
        with self.assertRaises(ValueError):
            model.known(c[:, :16])

    def test_training(self) -> None:
        d = sample()
        idx = np.arange(len(d.h))
        x, h, _, _ = d.take(idx, "cpu")
        for arm in model.ARMS:
            torch.manual_seed(781)
            m = fit.network(arm).eval()
            z = m(x, h)
            torch.testing.assert_close(
                model.expected(z, x), x[:, 1].clamp(0.0002, 0.9998)
            )
            opt = torch.optim.AdamW(m.parameters())
            a = fit.assessment(m, d, idx, "cpu")
            val = fit.step(m, d, idx, opt, 1, np.random.default_rng(13), "cpu")
            b = fit.assessment(m, d, idx, "cpu")
            self.assertTrue(np.isfinite(val))
            self.assertNotEqual(a["loss"], b["loss"])
            self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))
            self.assertEqual(len(b["late"]["conditional"]), 4)
        with self.assertRaises(ValueError):
            model.Path("both")
        with self.assertRaises(ValueError):
            fit.policy("transition-path", "c" * 64, None)

    def test_separate_receipts(self) -> None:
        self.assertEqual(
            maps.arguments(["path", "latent-off", "latent-reverse"]),
            (["latent", "path"], False),
        )
        for a in (["latent", "both"], ["path", "observed"], ["path", "path"]):
            with self.assertRaises(ValueError):
                maps.arguments(a)
