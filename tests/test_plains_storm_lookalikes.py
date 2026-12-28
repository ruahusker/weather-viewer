"""Independent checks of matched storm training and evaluation."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.fart_unified import arrays, contest, features
from scripts.fart_unified import lookalikes as lk


def fixture() -> arrays.Corpus:
    n = 10
    x = np.zeros((n, 32, 32, len(features.WX)), dtype="f2")
    x[..., features.WX.index("valid")] = 1
    x[..., features.WX.index("dew")] = np.arange(n, dtype="f")[:, None, None]
    y = np.zeros((n, 32, 32, 4), dtype="u1")
    y[..., 0] = 16
    y[:, 0:8, 0:8] = [10, 0, 6, 0]
    lead = np.repeat([1, 13, 24, 55, 7], 2)
    t = np.arange(n) * 60
    years = np.array([2020] * 8 + [2024] * 2)
    return arrays.Corpus(x, y, t, lead, years, np.array([f"R{i}" for i in range(n)]))


class PairTest(unittest.TestCase):
    def test_batch_tile_order(self) -> None:
        a = np.zeros((2, 32, 32), "f")
        a[1, 8:16, 0:8] = 1
        a[0, 24:32, 24:32] = 2
        z = lk.tiles(a)
        self.assertEqual(z.shape, (2, 16))
        self.assertEqual(z[0, 15], 128)
        self.assertEqual(z[1, 4], 64)
        self.assertEqual(z.sum(), 192)
        with self.assertRaises(ValueError):
            lk.tiles(a[:, 1:])

    def test_matching_is_training_only(self) -> None:
        data = fixture()
        a = lk.Index.fit(data)
        data.target[-2:] = 255
        data.x[-2:] = np.nan
        b = lk.Index.fit(data)
        np.testing.assert_array_equal(a.descriptors, b.descriptors)
        np.testing.assert_array_equal(a.positive, b.positive)
        np.testing.assert_array_equal(a.negative, b.negative)
        rng = np.random.default_rng(12)
        for ids in ([0, 0], [2, 9], [-1, 1]):
            with self.assertRaises(ValueError):
                a.pairs(np.array(ids), rng)
        data.year[1] = 2024
        with self.assertRaises(ValueError):
            lk.Index.fit(data)

    def test_same_examples_control_and_distance(self) -> None:
        data = fixture()
        a = lk.Index.fit(data)
        ids = np.array([6, 2, 5, 1, 4, 0, 3, 7])
        out = a.pairs(ids, np.random.default_rng(344))
        np.testing.assert_array_equal(out.wet, out.indices("matched")[0])
        np.testing.assert_array_equal(out.wet, out.indices("shuffled")[0])
        np.testing.assert_array_equal(np.sort(out.dry), np.sort(out.shuffled))
        self.assertEqual(len(out.wet), 8)
        self.assertEqual(out.distance[:, 0].sum(), 0)
        self.assertGreater(out.distance[:, 1].sum(), 0)
        bands = np.repeat(a.band[ids], lk.COUNT)
        for choices in (out.dry, out.shuffled):
            np.testing.assert_array_equal(bands[choices], bands[out.wet])
            self.assertTrue(a.negative[ids].ravel()[choices].all())
        with self.assertRaises(ValueError):
            out.indices("illegal")

    def test_missing_regions_do_not_become_quiet(self) -> None:
        data = fixture()
        data.target[:, 0:8, 8:16] = 0
        data.x[:, 0:8, 16:24, features.WX.index("valid")] = 0
        z, w, d = lk.labels(data.x, data.target)
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(w[:, 0].all())
        self.assertFalse((w | d)[:, 1:3].any())
        self.assertTrue(d[:, 3].all())
        data.target[:, 0:8, 0:8] = [11, 0, 0, 10]
        with self.assertRaises(ValueError):
            lk.labels(data.x, data.target)

    def test_order_loss_and_gradients(self) -> None:
        p = torch.zeros(1, 7, 32, 32)
        p[:, 2] = 0.05
        p[:, 2, :8, :8] = 0.6
        p.requires_grad_()
        y = torch.ones(1, 4, 32, 32)
        y[:, :, 1, 1] = 0
        cases = np.array([[0], [1]])
        loss = lk.loss(p, y, cases)
        bad = lk.loss(p, y, cases[::-1].copy())
        self.assertLess(loss.item(), bad.item())
        loss.backward()
        self.assertEqual(float(p.grad[0, 2, 1, 1]), 0)
        self.assertLess(float(p.grad[0, 2, 2, 2]), 0)
        self.assertGreater(float(p.grad[0, 2, 2, 9]), 0)
        self.assertEqual(float(lk.loss(p.detach(), y, np.zeros((2, 0), np.int64))), 0)


class ValidationTest(unittest.TestCase):
    def test_contrasts_require_identical_hour(self) -> None:
        d = fixture()
        z, w, dry = lk.labels(d.x, d.target)
        p = contest.choices(d.site, d.lead, z, w, dry)
        for name, ids in p.items():
            a, b, h = ids.T
            self.assertEqual(len(a), 10)
            np.testing.assert_array_equal(d.lead[a // 16], h)
            np.testing.assert_array_equal(d.lead[b // 16], h)
            self.assertTrue(
                np.all((d.site[a // 16] == d.site[b // 16]) == (name == "within"))
            )
        with self.assertRaises(ValueError):
            contest.choices(d.site, d.lead, z, w, dry | w)

    def test_ties_order_and_aggregation(self) -> None:
        data = fixture()
        p = np.zeros((10, 32, 32, 3), dtype="f")
        p[:, :8, :8, 0] = 0.7
        p[:, :8, 8:16, 2] = 0.7
        rows = np.array([[16 * i, 16 * i + 1, data.lead[i]] for i in range(10)])
        hits = contest.order(p, data.target, rows)
        np.testing.assert_equal(hits, np.broadcast_to([1.0, 0.5, 0.0], (10, 3)))
        scores = contest.by_band(rows[:, 2], np.arange(len(rows)) // 2, hits)
        self.assertEqual(scores["36-60"]["fraction"][0], [1.0, 0.5, 0.0])
        self.assertEqual(scores["36-60"]["change"][0], [0.0, -0.5, -1.0])


class AllocationTest(unittest.TestCase):
    def test_inverse_ramp_and_critical_score(self) -> None:
        from scripts.fart_storm.render import smooth
        from scripts.fart_unified import allocation as a

        y = np.linspace(0, 1, 101)
        np.testing.assert_allclose(smooth(a.minimum(y)), y, atol=1.0e-8)
        old = np.zeros(3)
        new = np.array([20.0, 22.0, 32.0])
        q = np.array([0.52, 0.6, 0.7])
        price = a.competition(q, old, new, 2, 0.2)
        power = smooth((q - price) / a.WIDTH + 0.5) * a.power(new)
        np.testing.assert_array_equal(power >= 100, [False, True, True])
        with self.assertRaises(ValueError):
            a.competition(q, old + 20, new, 2, 0.2)

    def test_competition_uses_only_the_same_hour(self) -> None:
        from scripts.fart_unified import allocation as a

        b = np.zeros((3, 32, 32), "f")
        m = b + 24
        b[:, 1, 1] = 45
        m[:, 1, 1] = 45
        b[:, 1, 2] = 23
        m[:, 1, 2] = 16
        p = np.random.default_rng(7).uniform(0.3, 0.7, b.shape).astype("f")
        h = np.array([37, 37, 40])
        mask = np.ones_like(b, bool)
        results, stats = a.resolve(b, m, p, p, mask, h, "regional")
        self.assertTrue(all(k[-1] <= k[3] for k in stats))
        self.assertEqual(stats[0][3], 6)
        self.assertEqual(stats[1][3], 3)
        self.assertTrue((results[:, 1, 1] == 45).all())
        self.assertTrue((results[:, 1, 2] == 16).all())
        p[2] = 0
        out, _ = a.resolve(b, m, p, p, mask, h, "regional")
        np.testing.assert_array_equal(results[:2], out[:2])
        self.assertLess(out[2].sum(), results[2].sum())
        p[:] = 0.8
        out, _ = a.resolve(b, m, p, p, mask, h, "point")
        self.assertFalse(((out >= 20) & (b < 20)).any())

    def test_masked_regional_area(self) -> None:
        from scripts.fart_unified import allocation as a

        p = np.full((3, 128, 128), 0.37, "f")
        m = np.ones_like(p, bool)
        m[:, :, :60] = False
        p[~m] = 0.97
        wide = a.regional(p, m)
        np.testing.assert_allclose(wide[m], 0.37, atol=1.0e-6)
        self.assertFalse(wide[~m].any())
        with self.assertRaises(ValueError):
            a.regional(p, m.astype("i"))
