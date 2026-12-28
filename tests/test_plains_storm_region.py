"""Regional probability losses, terrain and calibrated assignment tests."""

import unittest

import numpy as np
import torch

from scripts.fart_unified import features
from scripts.fart_unified import orography as land
from scripts.fart_unified import region_fit as fit
from scripts.fart_unified import region_model as net
from scripts.fart_unified import regional as r


class RegionalLossTest(unittest.TestCase):
    def test_unknown_target(self) -> None:
        a = np.full((1, 128, 128), np.nan)
        a[0, 0, :3] = [-30, 19.9, 20]
        y = net.targets(a)
        self.assertEqual(y[0, 0, :4].tolist(), [1, 1, 2, 0])
        _, _, n, h = net.compact(torch.from_numpy(y))
        self.assertEqual([float(n.sum()), float(h.sum())], [3.0, 1.0])
        out = (torch.zeros(1, 32, 32), torch.zeros(1, 4, 4))
        for arm in net.VARIANTS:
            self.assertTrue(
                torch.isfinite(net.objective(out, torch.from_numpy(y), arm, 1))
            )

    def test_exact_neighborhood(self) -> None:
        x = torch.zeros(1, 1, 128, 128)
        x[0, 0, 0, 0] = 1
        x[0, 0, 2, 2] = 2
        x[0, 0, -1, -1] = 5
        for w in (11, 33):
            b = net.patches(x, w) * w**2
            self.assertAlmostEqual(float(b[0, 0, 0, 0]), 3, places=5)
            self.assertAlmostEqual(float(b[0, 0, -1, -1]), 5, places=5)
            self.assertEqual(float(b[0, 0, -1, 0]), 0)
            a = torch.rand_like(x)
            pad = torch.nn.functional.pad(a, (w // 2,) * 4)
            b = net.patches(a, w)
            for i, j in [(2, 2), (11, 26), (20, 5), (30, 23)]:
                y, x0 = 4 * i + 2, 4 * j + 2
                self.assertAlmostEqual(
                    float(b[0, 0, i, j]),
                    float(pad[:, :, y : y + w, x0 : x0 + w].mean()),
                    places=6,
                )

    def test_no_reward_for_unmeasured(self) -> None:
        a = torch.ones(1, 128, 128)
        z = torch.ones(1, 32, 32)
        self.assertEqual(float(net.window_loss(z, a, a, 11)), 0.0)
        a[:, :55] = 0
        b = z.clone()
        b[:, :11] = 0
        self.assertTrue(torch.equal(net.sums(z, a, a, 33), net.sums(b, a, a, 33)))
        self.assertEqual(float(net.sums(z, a * 0, a * 0, 11).sum()), 0.0)

    def test_within_region_only(self) -> None:
        hits = torch.zeros(1, 32, 32)
        n = torch.zeros_like(hits)
        n[0, 0, 7:9] = 1
        hits[0, 0, 7] = 1
        self.assertEqual(float(net.pair_loss(hits, n, hits, 1)), 0.0)
        n[0, 0, 6] = 1
        self.assertLess(
            float(net.pair_loss(hits, n, hits, 1)),
            float(net.pair_loss(-hits, n, hits, 1)),
        )

    def test_head_independence_and_gradient(self) -> None:
        torch.manual_seed(73)
        x = torch.rand(2, net.TOTAL, 32, 32)
        y = torch.randint(0, 3, (2, 128, 128), dtype=torch.uint8)
        z, r1 = net.priors(x)
        for name in net.VARIANTS:
            m = net.Rank(name).eval()
            a, b = m(x)
            self.assertTrue(torch.equal(a, z) and torch.equal(b, r1))
            loss = net.objective((a, b), y, name, 8)
            loss.backward()
            self.assertTrue((m.out.weight.grad.abs().sum((1, 2, 3)) > 0).all())
            with torch.no_grad():
                m.out.bias[1] += 1
                a, b = m(x)
            self.assertTrue(torch.equal(z, a) and (b > r1).all())
            if not m.use_terrain:
                x2 = x.clone()
                x2[:, net.CONTEXT :] = 5
                self.assertTrue(torch.equal(b, m(x2)[1]))

    def test_scaling(self) -> None:
        z = np.linspace(-3, 1, 200)
        h = (100.0 / (1 + np.exp(-(z * 1.25 - 0.4)))).round()
        pars = fit.scaling(z, np.full_like(z, 100), h)
        self.assertLess(pars["after"][1], pars["before"][1])
        np.testing.assert_allclose(pars["coefficients"], [1.25, -0.4], atol=0.02)
        with self.assertRaises(ValueError):
            fit.scaling(z, np.zeros_like(h), h)


class TerrainTest(unittest.TestCase):
    def test_linear_gradient(self) -> None:
        i, j = np.indices((7, 7))
        z = j * 12.0 - i * 24.0
        z[:, 0] = np.nan
        p = np.zeros((5, 5, 4))
        p[..., 0] = 3600 * land.KNOT * 4 / 12000
        p[..., 3] = -p[..., 0]
        a = land.slopes(z, p)
        np.testing.assert_allclose(a[..., 0], 0.001)
        np.testing.assert_allclose(a[..., 1], 0.002)
        self.assertEqual(land.derivative(np.full((7, 7), np.nan), 0).sum(), 0.0)

    def test_wind_units_and_underground(self) -> None:
        x = np.zeros((3, len(features.WX)), "f")
        g = np.zeros((3, 2), "f")
        g[:, 0] = 0.003
        x[:, 5] = 10 / features.SCALE[5]
        x[:, 22] = (-15 - features.SHIFT[22]) / features.SCALE[22]
        x[:2, features.WX.index("valid")] = 1
        x[1, features.WX.index("above850")] = 1
        x[0, features.WX.index("local_cos")] = -1
        f = land.forcing(x, g).astype("f")
        self.assertAlmostEqual(float(f[0, 1]), np.arcsinh(land.MPH), places=3)
        self.assertEqual(f[0, 1], f[0, 2])
        self.assertAlmostEqual(float(f[1, 2]), np.arcsinh(-1.5 * land.KNOT), places=3)
        self.assertEqual(f[0, 3], -f[0, 5])
        self.assertEqual(f[1, 3], 0)
        self.assertTrue((f[2] == 0).all())


class RegionalAllocationTest(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(2871)
        self.x = rng.uniform(-10, 40, (4, 128, 128)).astype("f")
        self.mask = rng.random(self.x.shape) > 0.1
        self.h = np.array([13, 15, 16, 50])
        self.p = rng.random(self.x.shape)
        self.q = rng.random((4, 4, 4))

    def test_assignment(self) -> None:
        np.testing.assert_array_equal(r.raster(r.regions(self.x)), self.x)
        frozen = (
            (~self.mask) | (self.h[:, None, None] <= 15) | (self.x >= 35) | (self.x < 5)
        )
        for name, (amt, _) in r.ALLOWED.items():
            z = r.allocate(self.x, self.mask, self.h, self.p, self.q, name)
            np.testing.assert_array_equal(z[frozen], self.x[frozen])
            np.testing.assert_array_equal(z >= 5, self.x >= 5)
            want = r.quota(r.regions(self.x), r.regions(self.mask), self.h, self.q, amt)
            np.testing.assert_array_equal(
                r.regions((z >= 20) & self.mask).sum(-1), want
            )
            bound = np.floor(r.EXTRA * self.mask.sum((1, 2)))
            self.assertTrue(
                (((z >= 20).sum((1, 2)) - (self.x >= 20).sum((1, 2))) <= bound).all()
            )
            if name == "equal":
                np.testing.assert_array_equal(
                    np.sort(r.regions(z)), np.sort(r.regions(self.x))
                )

    def test_edge_cases(self) -> None:
        for a in [
            np.array([5.0], "f"),
            np.full(11, 19.9999, "f"),
            np.full(3, 20, "f"),
            np.array([34.0, 27.0, 12.0, 5.0], "f"),
        ]:
            for k in range(len(a) + 1):
                z = r.intensities(a, k)
                self.assertEqual(int((z >= 20).sum()), k)
                self.assertTrue(np.all((z >= 5) & (z < 35)))
                self.assertTrue((z[:-1] >= z[1:]).all())
        for val in (12.0, 25.0, -10.0):
            self.x.fill(val)
            self.p.fill(0.2)
            self.q.fill(0.7)
            z = r.allocate(self.x, self.mask, self.h, self.p, self.q, "joint")
            self.assertTrue(np.isfinite(z).all())
        self.p[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            r.allocate(self.x, self.mask, self.h, self.p, self.q, "joint")

    def test_seams(self) -> None:
        z = self.x[:1] * 0
        z[:, :, :32] = 30
        valid = np.ones_like(z, bool)
        e = r.edge_counts(z, valid)[0]
        self.assertEqual(e.tolist(), [128 * 6, 128, 128 * 12, 0])
        valid[:, :, 32] = False
        self.assertEqual(r.edge_counts(z, valid)[0, 1], 0)
