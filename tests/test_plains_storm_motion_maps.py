"""Checks for local, intensity-conserving exchanges at fixed forecast history."""

import unittest
from unittest import mock

import numpy as np
import torch

from scripts.fart_unified import motion_maps as maps


class Histories(unittest.TestCase):
    def test_earlier_calls_only(self) -> None:
        x = np.array(
            [[[0, 79, 80, 80, 255]], [[79, 80, 79, 80, 255]], [[80, 0, 0, 80, 255]]],
            "u1",
        )
        m = x[0] != 255
        codes = maps.groups(x, m)
        np.testing.assert_array_equal(codes, [[0, 1, 2, 3, -1]])
        x[2, m] = 36
        np.testing.assert_array_equal(maps.groups(x, m), codes)
        x[1, 0, 0] = 255
        with self.assertRaises(ValueError):
            maps.groups(x, m)

    def test_conditional_rates_match_motion_net(self) -> None:
        rng = np.random.default_rng(1843)
        old = rng.choice([0, 25, 79, 80, 89, 150], (3, 21, 17)).astype("u1")
        codes = maps.groups(old, np.ones_like(old[0], bool))
        p = torch.from_numpy(rng.uniform(size=(4, 8, 21, 17)).astype("f"))
        p /= p.sum(1, keepdim=True)
        expected = maps.motion_net.conditional(
            p, torch.from_numpy(old)[None].expand(4, -1, -1, -1)
        ).numpy()
        z = maps.motion_net.probabilities(p).numpy()
        got = maps.rates(z, codes)
        for j, k in enumerate(maps.motion_score.METHODS):
            np.testing.assert_allclose(got[k], expected[j], atol=2e-7)
        np.testing.assert_array_equal(got["marginal"], z[1, 0])
        z[3, 2, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            maps.rates(z, codes)

    def test_only_equal_history_can_move(self) -> None:
        a = np.array([[20.1, 19.9, 19.8, 35.2, 0, 21.4, 10]], "f")
        code = np.array([[3, 2, 3, 3, 3, 1, 1]], "i1")
        z = np.zeros((4, 6, *a.shape), "f")
        z[:, 1:3, 0, 1:5] = 1
        z[:, 0, 0, 1] = 1
        out, counts = maps.revise(a, code, z)
        for k in maps.motion_score.METHODS:
            np.testing.assert_array_equal(out[k], a[:, [2, 1, 0, 3, 4, 5, 6]])
        np.testing.assert_array_equal(out["marginal"], a)
        np.testing.assert_array_equal(counts[:, :, 2].sum(1), [1, 1, 1, 1, 0])

    def test_limits_and_invariant_rainfall_histogram(self) -> None:
        rng = np.random.default_rng(914)
        a = rng.integers(0, 46, (70, 80)).astype("f")
        code = rng.integers(-1, 4, a.shape, dtype=np.int8)
        z = rng.random((4, 6, *a.shape), dtype=np.float32)
        revised, count = maps.revise(a, code, z)
        self.assertTrue((count[:, :, 2].sum(1) > 0).all())
        self.assertTrue(
            np.all(count[:, :, 4] <= maps.nearby_flow.RADIUS**2 * count[:, :, 2])
        )
        for value in revised.values():
            np.testing.assert_array_equal(a >= 5, value >= 5)
            np.testing.assert_array_equal(a[a >= 35], value[a >= 35])
            np.testing.assert_array_equal(a[code < 0], value[code < 0])
            for label in range(4):
                np.testing.assert_array_equal(
                    np.sort(a[code == label]), np.sort(value[code == label])
                )

    def test_full_issue_bypasses_early_hours(self) -> None:
        a = np.zeros((3, 128, 128), "f")
        a[:, 0, :2] = [21, 19]
        h = np.array([35, 36, 37])
        ok = np.ones_like(a, bool)
        row = maps.choices.Pair(
            475598, np.array(["TWX"] * 3), h, a, a.copy(), ok, np.zeros((3, 0), "f")
        )
        pri = np.zeros((3, 2, 128, 128), "u1")
        v = np.zeros((2, 32, 32, 2), "f")
        mask = np.ones(v.shape[:-1], bool)
        z = np.zeros((2, 4, 6, 128, 128), "f")
        z[:, :, :, 0, 1] = 1
        with mock.patch.object(
            maps.motion_score, "forecast", return_value=z
        ) as predictor:
            output, _ = maps.fields(row, pri, (np.array([1, 2]), v, mask), {})
            self.assertEqual(predictor.call_args.args[1].shape, (2, 3, 128, 128))
            for x in output.values():
                np.testing.assert_array_equal(
                    x[:, 0, :2], [[21, 19], [19, 21], [19, 21]]
                )
            with self.assertRaises(ValueError):
                maps.fields(row, pri, (np.array([0, 1]), v, mask), {})
