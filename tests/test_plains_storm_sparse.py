"""Conservative support trimming must preserve the signed 3 km draw."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.fart_unified import sparse_batches as packed
from scripts.fart_unified import sparse_replay as replay


class SparseTest(unittest.TestCase):
    def test_eleven_step_diagonal(self) -> None:
        points = np.zeros((30, 30), bool)
        points[0, 0] = True
        v = np.full(points.shape, -32, dtype="f")
        v[np.diag_indices(12)] = 10
        inside = replay.neighborhood(points)
        self.assertTrue(inside[11, 11])
        self.assertFalse(inside[12, 12])
        self.assertFalse(inside[-1, -1])
        self.assertEqual(replay.draw.clean(np.where(inside, v, -32))[0, 0], 10)
        v[11, 11] = -32
        self.assertEqual(replay.draw.clean(v)[0, 0], -32)
        v[10, 10] = 22
        self.assertEqual(replay.draw.clean(v)[0, 0], 10)

    def test_both_ramps_and_protection(self) -> None:
        v = np.ones((64, 64), bool)
        q = np.full(v.shape, 0.135, "f")
        p = np.full(v.shape, 0.17, "f")
        b = np.full(v.shape, -32, "f")
        b[23, 23] = 35
        self.assertFalse(replay.needed(b, v, q, p, 16).any())
        active = replay.needed(b, v, q, p, 36)
        self.assertEqual(active.sum(), active.size - 1)
        self.assertFalse(active[23, 23])
        self.assertFalse(replay.needed(b, v, q - 0.001, p, 36).any())
        self.assertFalse(replay.needed(b, v, q, p - 0.001, 36).any())
        with self.assertRaises(ValueError):
            replay.needed(b, v, q, p, 15)

    def test_full_precision_through_blend_and_fade(self) -> None:
        rng = np.random.default_rng(428)
        shape = (120, 160)
        w = rng.normal(size=(30, 40, max(replay.draw.tendency.COLUMNS) + 1)).astype(
            "f2"
        )
        v = rng.random(shape) > 0.05
        b = rng.choice(
            [-32, 5, 8, 19, 20, 34, 35, 43],
            size=shape,
            p=[0.81, 0.01, 0.06, 0.05, 0.03, 0.02, 0.01, 0.01],
        ).astype("f")
        a = rng.choice([-32, 8, 20, 34, 39], size=shape).astype("f")
        b[~v] = -32
        q = rng.random(shape, dtype="f") * 0.30
        p = rng.random(shape, dtype="f") * 0.35
        p[:, :70] = 0
        for h in (16, 20, 31, 36, 43, 60):
            mask = replay.needed(b, v, q, p, h)
            self.assertTrue(mask.any())
            original = replay.draw.fixed(b, a, q, p, w, v, h)
            trimmed = replay.draw.fixed(b, np.where(mask, a, -32), q, p, w, v, h)
            np.testing.assert_array_equal(original, trimmed)
            self.assertTrue(np.any((b > 5) & (original < b)))

    def test_skip_tiles_without_changing_noise_or_features(self) -> None:
        class Fixed(torch.nn.Module):
            def sample(self, cond, scalar, z0, support):
                x = cond[:, 0:1] + 0.08 * z0
                return replay.draw.gen.apply_dry_guardrail(x, cond, support)

        rng = np.random.default_rng(88)
        shape = (210, 342)
        x = rng.uniform(0.1, 0.38, (replay.draw.gen.COND_CH, *shape)).astype("f")
        z = rng.standard_normal(shape).astype("f")
        weight = np.ones(shape, "f")
        active = np.zeros(shape, bool)
        active[72:120, 60:110] = True
        model = Fixed().eval()

        def run(field: np.ndarray) -> tuple:
            return replay.draw.sample(model, x, np.zeros(3, "f"), z, field, 96, 8)

        a, n, _ = run(weight)
        b, m, _ = run(np.where(replay.neighborhood(active), weight, 0))
        self.assertLess(m, n)
        np.testing.assert_array_equal(
            replay.draw.clean(a)[active], replay.draw.clean(b)[active]
        )

    def test_batch_sizes_and_index_order(self) -> None:
        rng = np.random.default_rng(7)
        for n in range(80):
            for batch in (1, 3, 8, 16):
                flags = rng.random(n) < 0.5
                chunks = packed.groups(flags.tolist(), batch)
                order = []
                self.assertLessEqual(sum(size for _, size in chunks), n)
                for ids, size in chunks:
                    self.assertTrue(0 < len(ids) <= size)
                    for i in ids:
                        self.assertEqual(size, min(batch, n - i // batch * batch))
                    order.extend(ids)
                self.assertEqual(order, np.flatnonzero(flags).tolist())
        with self.assertRaises(ValueError):
            packed.groups([True], 0)

    def test_partial_batch_preserves_results(self) -> None:
        class SizeDependent(torch.nn.Module):
            def sample(self, x, sc, z0, support):
                return x[:, :1] * 0.1 + z0 * 0.05 + 0.15 + 0.01 * len(x)

        rng = np.random.default_rng(4)
        shape = (260, 670)
        noise = rng.random(shape, dtype="f")
        weight = np.ones_like(noise)
        q = rng.random((replay.draw.gen.COND_CH, *shape), dtype="f")
        select = np.zeros(shape, bool)
        select[-40:, -38:] = True
        select[5:28, :28] = True
        select[100:123, :20] = True
        blocks, n = packed.plan(weight, replay.neighborhood(select), 96, 8)
        model = SizeDependent().eval()
        net = packed.Subset(model, blocks, n)

        def sample(obj, step):
            return replay.draw.sample(obj, q, np.ones(3, "f"), noise, weight, 96, step)[
                0
            ]

        a = sample(model, 8)
        b = sample(net, n)
        self.assertLess(net.used, n)
        np.testing.assert_array_equal(a[select], b[select])
        with self.assertRaises(ValueError):
            sample(net, n)

    def test_empty_and_wrong_input(self) -> None:
        a = np.zeros((128, 129), "f")
        self.assertEqual(packed.plan(a, a > 0, 96, 8), ([], 0))
        with self.assertRaises(ValueError):
            packed.plan(a, a, 96, 8)
        with self.assertRaises(ValueError):
            packed.plan(a, np.zeros((2, 2), bool), 96, 8)
        with self.assertRaises(ValueError):
            packed.Subset(torch.nn.Identity(), [], 0)
