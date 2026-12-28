"""Calendar, terrain alignment, conditional ranking and masked verification."""

import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.fart_unified import lift_data as data
from scripts.fart_unified import lift_net as net
from scripts.fart_unified import lift_verify as verify


class TestNativeOrography(unittest.TestCase):
    def test_slope_direction_units_and_missing_coast(self) -> None:
        row, col = np.indices((8, 9))
        elevation = (60 * col - 12 * row).astype("f")
        elevation[1, 0] = np.nan
        slope = data.gradient(elevation)
        self.assertEqual(slope.shape, (6, 7, 2))
        np.testing.assert_allclose(slope[..., 0], 0.01)
        np.testing.assert_allclose(slope[..., 1], -0.002)
        with self.assertRaises(ValueError):
            data.gradient(np.zeros((2, 6)))

    def test_upwind_sign_and_rotated_ground(self) -> None:
        a = np.array([[[0.01, 0.1], [-0.01, 0.1], [0.0, 0.1]]], "f")
        wind = np.zeros((3, 1, 3, 2), "f")
        wind[..., 0] = 8.0
        time = np.zeros_like(wind)
        time[..., 1] = 1.0
        mask = np.ones((1, 3), bool)
        f = data.projection(wind, a, mask, time, False)
        g = data.projection(wind, a, mask, time, True)
        np.testing.assert_allclose(f[0, 0, :, 1], np.arcsinh([1, -1, 0]), atol=1.0e-6)
        np.testing.assert_array_equal(f[..., 2], np.zeros_like(f[..., 2]))
        np.testing.assert_array_equal(f[..., 3], f[..., 1])
        np.testing.assert_array_equal(f[:, :, ::-1], g)
        mask[0, 0] = False
        g = data.projection(wind, a, mask, time, True)
        self.assertFalse(g[:, 0, 0].any())
        np.testing.assert_array_equal(g[:, 0, 2], f[:, 0, 2])

    def test_native_and_point_channels_are_separate(self) -> None:
        x = np.broadcast_to(np.arange(data.TOTAL, dtype="f"), (2, 32, 32, data.TOTAL))
        a = net.inputs(x, "clock")
        self.assertFalse(a[..., data.CLOCK :].any())
        b = net.inputs(x, "point")
        c = net.inputs(x, "tail")
        j = data.CLOCK + data.WIND
        self.assertFalse(c[..., -data.TERRAIN :].any())
        np.testing.assert_array_equal(b[..., j], x[..., j])
        np.testing.assert_array_equal(c[..., j], x[..., j + data.FORCING])
        d = net.inputs(x, "lift")
        for arm in ("likelihood", "local"):
            np.testing.assert_array_equal(d, net.inputs(x, arm))
        r = net.inputs(x, "rotated")
        np.testing.assert_array_equal(d[..., : -data.TERRAIN], r[..., : -data.TERRAIN])
        np.testing.assert_array_equal(r[..., -data.TERRAIN :], x[..., -data.TERRAIN :])
        self.assertFalse((d[..., -1] == r[..., -1]).any())

    def test_each_launch_in_one_validation_group(self) -> None:
        months = np.arange("2024-01", "2025-01", dtype="datetime64[M]")
        t = np.repeat(months.astype("datetime64[h]").astype("i8"), data.N)
        seen = []
        for fold in range(3):
            tr, v = net.split(t, fold)
            self.assertEqual(len(tr), 8 * data.N)
            self.assertFalse(np.intersect1d(t[tr], t[v]).size)
            seen.extend(v)
        np.testing.assert_array_equal(np.sort(seen), np.arange(len(t)))
        t[-1] += 8760
        with self.assertRaises(ValueError):
            net.split(t, 1)
        with self.assertRaises(ValueError):
            data.folder(Path("."), "reserve")

    def test_no_dry_to_wet_target_crossing_scene_start(self) -> None:
        h = np.tile([18, 19, 20], data.N // 3)
        s = np.full(data.N, "YYY")
        t = int(np.datetime64("2024-09-27T00", "h").astype(int))
        c = np.zeros((data.N, 32, 32, 6), "u1")
        c[..., 0] = c[..., 4] = 16
        data.validate("extra", t, s, h, c, True)
        c[::3, ..., 2] = 1
        with self.assertRaises(ValueError):
            data.validate("extra", t, s, h, c, True)
        with self.assertRaises(ValueError):
            data.validate("fit", t, s, h, c, True)


class TestRanking(unittest.TestCase):
    def test_observed_pixels_only_and_reproducible(self) -> None:
        y = np.zeros((2, 32, 32, 6), "u1")
        y[0, 0, 2, :2] = [15, 15]
        y[0, 0, 7, :2] = [13, 0]
        y[0, 0, 18, 2:4] = [1, 0]
        ids, v = net.pairs(y, np.random.default_rng(6))
        self.assertEqual(v.sum(), 1)
        self.assertTrue((ids[0, 0, 0] == 2).all())
        self.assertTrue((ids[0, 0, 1] == 7).all())
        np.testing.assert_array_equal(ids, net.pairs(y, np.random.default_rng(6))[0])
        y[0, 0, 2, 0] = 2
        with self.assertRaises(ValueError):
            net.pairs(y, np.random.default_rng(2))

    def test_ranking_rewards_correct_order_and_handles_missing_tasks(self) -> None:
        y = np.zeros((1, 32, 32, 6), "u1")
        y[0, 0, 0, :2] = [16, 16]
        y[0, 0, 1, :2] = [16, 0]
        p, m = net.pairs(y, np.random.default_rng(9))

        def loss(z: torch.Tensor) -> torch.Tensor:
            v = net.counts(
                z,
                torch.from_numpy(y).permute(0, 3, 1, 2).float(),
                torch.from_numpy(p),
                torch.from_numpy(m),
            )
            return net.objective(v, "lift") - net.objective(v, "likelihood")

        z = torch.zeros((1, 3, 32, 32))
        z[0, 0, 0, :2] = torch.tensor([1.0, -1.0])
        self.assertGreater(loss(-z).item(), loss(z).item())
        z.requires_grad_()
        loss(z).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertFalse(z.grad[0, 1:].any())
        self.assertFalse(z.grad[0, 0, 1:].any())

    def test_identical_sizes_and_initial_predictions(self) -> None:
        sizes = []
        for arm in net.ARMS:
            model = net.Detector(arm)
            sizes.append(sum(v.numel() for v in model.parameters()))
            self.assertEqual(model.blocks[-1].dilation[0], 1 if arm == "local" else 4)
            torch.testing.assert_close(model.head.bias.detach(), torch.tensor(net.BIAS))
        self.assertEqual(len(set(sizes)), 1)

    def test_known_counts_auc_and_cross_site_control(self) -> None:
        p = np.full((2, 32, 32, 2), 0.5, "f")
        y = np.zeros((2, 32, 32, 2), "u1")
        y[0, 0, 0] = [4, 4]
        y[1, 0, 0] = [5, 0]
        p[0, 0, 0] = [1, 0]
        p[1, 0, 0] = [0, 1]
        q, bins = verify.terms(p, y, np.array([37, 37]))
        np.testing.assert_array_equal(q[:, 3], [0, 9])
        np.testing.assert_array_equal(q[:, 5], [0, 0])
        np.testing.assert_array_equal(q[:, 6], [20, 0])
        np.testing.assert_array_equal(q[:, 7], [20, 20])
        np.testing.assert_array_equal(bins.sum(1), q[:, :3])
        unpaired, _ = verify.terms(p, y, np.array([37, 38]))
        self.assertFalse(unpaired[:, 7].any())
        p[:] = 0.5
        ties, _ = verify.terms(p, y, np.array([37, 37]))
        np.testing.assert_array_equal(ties[:, 6], [10, 10])
