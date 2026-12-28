"""Direct dry-envelope, same-hour pairing and generation tests."""

import unittest
from datetime import UTC, datetime

import numpy as np
import torch

from scripts.fart_unified import formation as f
from scripts.fart_unified import formation_fit as fit
from scripts.fart_unified import formation_score as fs
from scripts.fart_unified import independent, patch_store, patches


class Controls(unittest.TestCase):
    def test_repeated_masks(self) -> None:
        a = np.zeros((3, 128, 128), "f")
        a[0, 1, 2] = 20
        b = np.roll(a, 4, 0)
        bits = np.packbits(a >= 20, axis=-1)
        np.testing.assert_array_equal(
            independent.verify(bits, a, b), np.packbits(b >= 20, axis=-1)
        )
        with self.assertRaises(ValueError):
            independent.verify(bits, b, b)

    def test_no_overlapping_indices(self) -> None:
        work = [3, 7, 6]
        self.assertEqual(patch_store.positions(work, [3, 1]), [6, 3])
        for k in [[], [1, 1], [0], [4]]:
            with self.assertRaises(ValueError):
                patch_store.positions(work, k)

    def test_folds(self) -> None:
        months = np.arange(12) + 1

        def issue(m: int, year: int = 2024) -> int:
            return int(datetime(year, int(m), 3, tzinfo=UTC).timestamp() / 3600)

        folds = np.repeat([fit.split(issue(m)) for m in months], 336)
        cases = fit.Examples(None, None, None, folds, None)
        for k in range(4):
            tr, valid = cases.parts(k)
            self.assertFalse(set(tr // 336) & set(valid // 336))
            self.assertEqual(len(set(valid // 336)), 3)
        with self.assertRaises(ValueError):
            fit.split(issue(7, 2025))
        with self.assertRaises(ValueError):
            cases.parts(5)


class FormationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.h = np.array([16, 17, 18])
        self.s = np.array(["DMX"] * 3)
        self.dry = np.ones((3, 128, 128), bool)
        self.valid = self.dry.copy()
        self.p = np.ones((3, 32, 32, 6), "f") * np.array(
            [0.22, 0.12, 0.04, 0.2, 0.09, 0.07], "f"
        )
        self.wx = np.zeros((3, 32, 32, 115), "f2")

    def test_no_future_in_trends(self) -> None:
        a = np.zeros((1, 5, 3, 32, 32, patches.WIDTH), "f2")
        a[..., -1] = 1
        b = f.change(a)
        a[:, 3:, 2, 2, 3, 0] = 2
        c = f.change(a)
        np.testing.assert_array_equal(b[0], c[0])
        self.assertEqual(c[1, 2, 2, 3, patches.WIDTH], 2)
        core = f.base(self.wx, self.p, self.dry, self.valid)
        np.testing.assert_array_equal(
            f.join(core, b, "point"), f.join(core, c, "point")
        )
        self.assertFalse(f.join(core, b, "weather")[..., f.BASE :].any())
        tail = f.join(core, c, "tail")
        rotated = f.join(core, c, "rotated")
        np.testing.assert_array_equal(rotated[..., : f.BASE], tail[..., : f.BASE])
        np.testing.assert_array_equal(
            rotated[..., f.BASE :], tail[:, ::-1, ::-1, f.BASE :]
        )

    def test_missing_never_treated_as_clear(self) -> None:
        y = np.zeros_like(self.dry, dtype="f")
        y[0] = np.nan
        y[1, 0, 0] = 21
        y[2, :4, :4] = 30
        self.dry[2, 0, 3] = False
        self.valid[2, 0, 2] = False
        a = f.supervision(y, self.dry, self.valid, self.h, self.s)
        self.assertFalse(a[0].any())
        np.testing.assert_array_equal(a[1, 0, 0], [16, 1, 0, 0, 16, 1])
        np.testing.assert_array_equal(a[2, 0, 0], [14, 14, 13, 13, 15, 15])
        with self.assertRaises(ValueError):
            f.supervision(y, self.dry, self.valid, self.h + np.array([1, 0, 0]), self.s)

    def test_transition_boundary(self) -> None:
        y = np.zeros((6, 128, 128), "f")
        y[3] = 32
        ok = np.ones_like(y, bool)
        n = f.supervision(y, ok, ok, np.arange(16, 22), np.repeat(self.s, 2))
        self.assertFalse(n[3, ..., 2:4].any())
        self.assertTrue(np.all(n[3, ..., :2] == 16))

    def test_only_dry_support_and_monotone(self) -> None:
        wet = np.ones(self.p.shape[:-1], "f")
        self.dry[0] = False
        self.valid[1] = False
        v = f.modify(self.p, wet, self.dry, self.valid)
        np.testing.assert_array_equal(v[:2], self.p[:2])
        np.testing.assert_array_equal(v[2, ..., 1], self.p[2, ..., 0])
        np.testing.assert_array_equal(self.p[..., 2], v[..., 2])
        np.testing.assert_array_equal(
            self.p, f.modify(self.p, self.p[..., 1], self.dry, self.valid)
        )

    def test_tensor_and_loss(self) -> None:
        y = np.zeros_like(self.valid, dtype="f")
        y[1] = 20
        z = f.supervision(y, self.dry, self.valid, self.h, self.s)
        x = f.base(self.wx, self.p, self.dry, self.valid)
        x = f.join(x, np.zeros((3, 3, 32, 32, f.AUX), "f2"), "weather")
        net = f.Support()
        prior = net(torch.from_numpy(x).float().permute(0, 3, 1, 2))
        np.testing.assert_allclose(prior.detach().sigmoid().numpy(), 0.12, atol=0.0001)
        target = torch.from_numpy(z).float().permute(0, 3, 1, 2)
        loss = f.loss(prior, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertGreater(net.body[-1].weight.grad.abs().sum().item(), 0)
        p = prior.detach().sigmoid().permute(0, 2, 3, 1).numpy()
        r = fs.terms(np.repeat(p[:, None], len(fs.SOURCES), axis=1), z)
        np.testing.assert_allclose(
            r[:, 0], f.totals(prior.detach(), target).numpy(), rtol=1e-5
        )
        self.assertAlmostEqual(r[1, 0, 0, 3] / r[1, 0, 0, 0], 0.88**2, places=4)
