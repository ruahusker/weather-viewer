"""Leakage, physical masking and optimization tests for conditional forecasts."""

import unittest

import numpy as np
import torch

from scripts.fart_unified import region_fit, transition_part, transport
from scripts.fart_unified import transition_data as data
from scripts.fart_unified import transition_fit as fit
from scripts.fart_unified import transition_forecast as prod
from scripts.fart_unified import transition_inputs as src
from scripts.fart_unified import transition_model as net


def example(measured: bool = False) -> data.Data:
    h = np.array([4, 5, 10, 11, 13, 19, 36, 60], dtype="i4")
    n = len(h)
    rng = np.random.default_rng(635)
    x = rng.random((n, 32, 32, src.CHANNELS)).astype("f2")
    y = rng.integers(1, 3, (n, 128, 128), dtype="u1")
    # Exercise missing bins while retaining enough 90%-covered FSS windows.
    y[:, :6] = 0
    history = tuple(
        rng.integers(0, 256, (n, 2, 128, 128), dtype="u1") for i in range(2)
    )
    for j, z in enumerate(history):
        a = src.CONTEXT + j * src.PREVIOUS
        x[..., a : a + src.PREVIOUS] = transport.summary(z)
    c = net.forecast_counts(y, history)
    if measured:
        c = np.concatenate((c, net.radar_counts(y, history, history[0])), -1)
    return data.Data(
        *(torch.from_numpy(a) for a in (x, net.weights(h), y, c)),
        h,
        np.full(n, 2020),
        h + 460000,
    )


class Calendar(unittest.TestCase):
    def test_partition_guard(self) -> None:
        mid = region_fit.CHANGE
        h = np.full(5, 36, dtype="i4")
        years = np.array([2023, 2024, 2024, 2024, 2024])
        end = mid + np.array([-5400, -1, 28, 107, 108])
        chunks = data.partition(h, end, years)
        self.assertEqual([a.tolist() for a in chunks], [[0], [1], [4]])
        years[-1] = 2025
        with self.assertRaises(ValueError):
            data.partition(h, end, years)

    def test_section(self) -> None:
        self.assertEqual(transition_part.section(list(range(8)), 4, 8), [7, 6, 5, 4])
        with self.assertRaises(ValueError):
            transition_part.section([0, 1], -2, 1)

    def test_continuous_clock(self) -> None:
        a = net.weights(np.arange(4, 61))
        np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(a @ np.array(net.LEADS), np.arange(4, 61), atol=1e-5)
        self.assertEqual((a[32] > 0).sum(), 1)
        with self.assertRaises(ValueError):
            net.weights(np.array([3, 10, 60]))

    def test_hour_transition(self) -> None:
        cfg = {
            k: {"coefficients": [1.0, 0.5 * i]}
            for i, (k, _, _) in enumerate(net.RANGES)
        }
        table = prod.coefficients(cfg, np.arange(4, 61))
        self.assertTrue((table[:, 0] == 1).all())
        self.assertLess(float(np.diff(table[:, 1]).max()), 0.15)
        self.assertGreater(float(table[32, 1]), float(table[31, 1]))

    def test_hit_targets(self) -> None:
        observed = np.full((1, 2, 128, 128), 255, "u1")
        measured = np.zeros((1, 128, 128), "u1")
        measured[0, 0, :4] = [2, 2, 1, 2]
        observed[0, 0, 0, :4] = [80, 70, 90, 255]
        observed[0, 1, 0, :4] = [90, 80, 80, 80]
        prior = np.full_like(observed, 255)
        prior[0, 0, 0, :4] = 80
        prior[0, 1, 0, :4] = [255, 79, 150, 84]
        z = net.radar_counts(measured, (observed, observed), prior)
        self.assertEqual(z[0, 0, 0, :8].tolist(), [1, 1, 2, 1, 0, 0, 4, 3])
        self.assertEqual(z[0, 0, 0, -4:].tolist(), [2, 1, 2, 1])
        self.assertEqual(
            int(
                net.radar_counts(
                    measured, (observed, observed), np.full_like(prior, 255)
                )[..., -4:].sum()
            ),
            0,
        )


class Model(unittest.TestCase):
    def test_ignorance_is_marginal(self) -> None:
        x = torch.zeros((1, src.CHANNELS, 32, 32))
        z = torch.zeros((1, net.PREDICT, 32, 32))
        z[:, 1::2] = -2
        z[:, 2::2] = 2
        for arm in net.ARMS:
            self.assertTrue((net.expected(z, x, arm) == 0.5).all())
        x[:, src.CONTEXT] = 1
        new = net.expected(z, x, "static")
        self.assertLess(float(new.mean()), 0.5)
        x[:, src.CONTEXT + 2] = 1
        self.assertGreater(float(net.expected(z, x, "static").mean()), 0.5)
        self.assertTrue((net.expected(z, x, "advect") == 0.5).all())
        a = torch.rand((2, net.TOTAL, 32, 32))
        b = a.clone()
        b[:, net.PREDICT :] = 20
        x = x.expand(2, -1, -1, -1)
        self.assertTrue(
            torch.equal(net.expected(a, x, "observed"), net.expected(b, x, "observed"))
        )

    def test_targetless_loss(self) -> None:
        x = torch.zeros(1, src.CHANNELS, 32, 32)
        y = torch.zeros(1, 128, 128)
        z = torch.ones(1, net.TOTAL, 32, 32, requires_grad=True)
        c = torch.zeros(1, 2 * (net.TOTAL - 1), 32, 32)
        v = net.loss(z, x, y, c, "observed", 8)
        v.backward()
        self.assertTrue(torch.isfinite(v))
        self.assertEqual(float(z.grad.abs().max()), 0)

    def test_controls_and_identity(self) -> None:
        d = example()
        x, h, _, _ = d.take(np.arange(3), "cpu")
        for name in net.ARMS:
            m = net.Transition(name).eval()
            z = m(x, h)
            self.assertEqual(z.shape, (3, net.TOTAL, 32, 32))
            torch.testing.assert_close(
                net.expected(z, x, name), x[:, 1].clamp(0.0002, 0.9998)
            )
            with torch.no_grad():
                m.output.weight.fill_(0.011)
            a = m(x, h)
            for i in range(2):
                b = x.clone()
                b[
                    :,
                    src.CONTEXT + i * src.PREVIOUS : src.CONTEXT
                    + (i + 1) * src.PREVIOUS,
                ] += 1
                self.assertEqual(torch.equal(a, m(b, h)), i not in net.ARMS[name])
            self.assertEqual(torch.equal(a, m(x, h.roll(1, 0))), name == "shared")

    def test_optimization(self) -> None:
        for arm in ("weather", "advect", "both", "observed"):
            d = example(arm == "observed")
            ids = np.arange(len(d.h))
            m = net.Transition(arm)
            opt = torch.optim.AdamW(m.parameters())
            init = fit.assessment(m, d, ids, "cpu")
            self.assertTrue(np.isfinite(init["loss"]))
            v = fit.step(m, d, ids, opt, 1, np.random.default_rng(3), "cpu")
            check = fit.assessment(m, d, ids, "cpu")
            self.assertTrue(np.isfinite(v) and np.isfinite(check["late"]["brier"]))
            self.assertNotEqual(init["loss"], check["loss"])
            self.assertTrue(bool((m.output.weight[0] != 0).any()))
            self.assertEqual(
                bool((m.output.weight[net.PREDICT :] != 0).any()), arm == "observed"
            )


class Product(unittest.TestCase):
    def test_prediction_uses_individual_prior_states(self) -> None:
        z = np.zeros((1, net.PREDICT, 32, 32), "f")
        z[:, 1] = -2
        z[:, 2] = 2
        valid = np.ones((1, 32, 32), "f")
        a = np.full((1, 2, 128, 128), 255, "u1")
        b = a.copy()
        a[0, 0, 1, :3] = [79, 80, 255]
        main, p = prod.native(z, valid, (a, b), "static")
        self.assertTrue(np.all(main == 0.5))
        self.assertLess(p[0, 1, 0], 0.5)
        self.assertGreater(p[0, 1, 1], 0.5)
        self.assertEqual(p[0, 1, 2], 0.5)
        np.testing.assert_array_equal(prod.native(z, valid, (a, b), "advect")[1], main)

    def test_fallback_no_change(self) -> None:
        rng = np.random.default_rng(349)
        base = rng.uniform(-33, 50, (3, 128, 128)).astype("f")
        mask = base != -1
        mask[..., 1, :] = False
        h = np.array([13, 15, 46])
        z = rng.random(base.shape, dtype="f")
        p = {k: (z, z, z) for k in ("initial", "both")}
        for name in ("joint", "place", "condition"):
            r = prod.correction(p, "both", name, mask)
            np.testing.assert_array_equal(base, prod.translate(base, r, mask, h))
        a = prod.translate(base, np.ones_like(base), mask, h)
        fixed = (~mask) | (base < 5) | (base >= 35) | (h[:, None, None] <= 15)
        np.testing.assert_array_equal(a[fixed], base[fixed])
        self.assertTrue(np.any(a[~fixed] > base[~fixed]))
        np.testing.assert_array_equal(a >= 35, base >= 35)
        np.testing.assert_array_equal(a >= 5, base >= 5)
