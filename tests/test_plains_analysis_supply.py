"""Units, terrain and pairing for the FART rain-supply study."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from pipeline.plains.kinematics import KNOT, Geometry
from scripts.fart_analysis import column_replay as col
from scripts.fart_analysis import expanded, rain_fields, supply, supply_net
from scripts.fart_moisture import spatial_air as air


class Water(unittest.TestCase):
    def test_adjustment(self) -> None:
        ground = np.array([[825, 18, 5, 4, -3, 1650], [1000, 18, 5, 4, 3, 15]], "f")
        p = np.zeros((2, 8, 5), "f")
        p[..., 0] = 7
        p[..., 1] = 1
        p[..., 4] = [780, 1500, 3100, 5400, 7450, 9000, 10500, 12000]
        rh = np.full((2, 6), 4.0, "f")
        uv = np.ones((2, 6, 2), "f")
        x = col.correct(ground, p, rh, uv)
        np.testing.assert_array_equal(p[0, :2], x[0, :2])
        np.testing.assert_array_equal(p[:, 6:], x[:, 6:])
        np.testing.assert_allclose(x[1, :6, 2:4], 1 / KNOT)
        self.assertAlmostEqual(
            col.env.rh(7, x[1, 0, 1]) - col.env.rh(7, 1), 4.0, places=4
        )
        self.assertTrue(np.all(col.correct(ground, p, rh * 10, uv)[..., 1] <= 7))
        np.testing.assert_array_equal(col.correct(ground, p, 0 * rh, 0 * uv), p)

    def test_parcel(self) -> None:
        t = np.array(air.THERMAL, "f")
        q = supply.vap(t, supply.P)
        np.testing.assert_allclose(supply.lifted(t, q, np.zeros(5, "f")), 0, atol=1e-7)
        self.assertTrue(np.all(supply.lifted(t, q, np.full(5, 40, "f")) > 0))
        np.testing.assert_allclose(supply.lifted(t, q * 0.15, np.full(5, 40, "f")), 0)
        r, c = np.indices((51, 51))
        g = Geometry.from_centers(c * 0.15 - 99, 44 - r * 0.15, np.ones_like(r, bool))
        raw = np.zeros((1, 51, 51, air.PROFILE_COUNT), "f")
        raw[..., 0] = 1
        raw[..., 13::12] = 1
        raw[..., 13] = 0
        v = supply.physics(raw, g)
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[..., :5], 0, atol=1e-4)
        raw[..., 14:25] = 4.5
        np.testing.assert_array_equal(v, supply.physics(raw, g))
        self.assertEqual(
            supply_net.inputs(raw, v[:, supply.INSET, supply.INSET]).shape,
            (1, 37, 37, supply_net.WIDTH),
        )

    def test_matched_control(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(43)
        a = supply_net.Water("water").eval()
        b = supply_net.Water("control").eval()
        b.load_state_dict(a.state_dict())
        x = torch.rand((1, supply_net.WIDTH, 37, 37))
        local = torch.rand((1, len(air.LOCAL), 25, 25))
        travel = torch.rand((1, air.DRIFT_COUNT, 25, 25))
        y = b(x, local, travel)
        self.assertEqual(tuple(y.shape), (1, 8, 25, 25))
        self.assertFalse(torch.allclose(y, a(x, local, travel)))
        x[:, len(supply.BASE) :] = 0
        torch.testing.assert_close(y, a(x, local, travel))
        torch.testing.assert_close(y, b(x, local, travel))
        torch.testing.assert_close(
            a(x[:, :, :20, :20], local[:, :, :8, :8], travel[:, :, :8, :8]),
            y[:, :, :8, :8],
        )

    def test_expansion(self) -> None:
        jobs = expanded.plan()
        self.assertEqual(len(jobs), 3888)
        self.assertEqual(len(expanded.scans(jobs)), 3888)
        self.assertEqual(len({q[:2] for q in expanded.scans(jobs)}), 3888)
        self.assertTrue(all(13 <= h <= 58 and n == 3 for _, _, h, n in jobs))
        self.assertEqual(sum(map(len, col.groups(jobs).values())), len(jobs))

    def test_wet_diagnostic_is_bounded(self) -> None:
        w = np.zeros((10, 10, 14), "f")
        p = np.ones((10, 10, 4), "f") * 0.45
        mask = np.indices(w.shape[:2])[0] > 0
        result, prior = rain_fields.potential(w, p, mask)
        self.assertTrue(np.all(prior[~mask] == -32))
        self.assertTrue(np.all(prior[mask] > 5))
        self.assertFalse(w.any())
        np.testing.assert_array_equal(w[..., 2:], result[..., 2:])
