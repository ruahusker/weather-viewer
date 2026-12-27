"""Conservation, face orientation, resolution and release times for FART trials."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.kinematics import Geometry
from pipeline.plains.records import Window
from scripts.fart_analysis import (
    balance,
    band_data,
    band_issue,
    band_net,
    national_cost,
    resolution,
)
from scripts.fart_moisture import environment as env
from scripts.fart_moisture.diagnostics import SUBSET


class Pressure(unittest.TestCase):
    def test_faces_close_over_constant_and_random_fields(self) -> None:
        rng = np.random.default_rng(182)
        for km in (6, 9, 15, 30):
            for shape in ((20, 30), (19, 17), (24, 27)):
                model = balance.Projection.create(shape, km * 1000)
                for r in (
                    np.ones(shape, "f") * 7,
                    rng.normal(size=shape).astype("f") * 8,
                ):
                    s, x, y = model.solve(r)
                    np.testing.assert_allclose(
                        r - s + balance.tendency(x, y), 0, atol=0.00005
                    )
                    self.assertLess(np.linalg.norm(s), np.linalg.norm(r))
                    self.assertLess(np.max(abs(s)), 2.0)

    def test_level_tops(self) -> None:
        ps = np.array([980, 870, 620], "f")
        ok = ps[:, None] > balance.PRESSURE
        w = balance.thick(ps, ok)
        np.testing.assert_allclose(w.sum(1), ps - 150)
        self.assertFalse(w[~ok].any())
        ok[0, 4] = False
        with self.assertRaises(ValueError):
            balance.thick(ps, ok)

    def test_uniform_air_and_terrain(self) -> None:
        i, j = np.indices((17, 23))
        valid = (i > 2) & (i < 15) & (j > 1)
        geometry = Geometry.from_centers(-102 + 0.15 * j, 39 - 0.14 * i, valid)
        solver = balance.Analysis(geometry, 15000)
        n = valid.sum()
        s = np.tile(np.array([820, 4, 1, 0, 0, 1760], "f"), (n, 1))
        u = np.zeros((n, 8, 5), "f")
        u[..., 4] = [750, 1500, 3000, 5600, 7350, 9000, 10400, 11900]
        u[..., 0] = [7, 4, 0, -17, -30, -44, -48, -53]
        u[..., 1] = u[..., 0] - 5
        z, r = solver.diagnose(s, u, np.zeros(n, "f"))
        self.assertFalse(z[~valid].any())
        for key in (
            "supply",
            "delivered",
            "lift",
            "wind_change",
            "pressure_tendency",
            "moisture_convergence",
        ):
            np.testing.assert_array_equal(z[..., balance.LABELS.index(key)], 0.0)
        self.assertEqual(r["residual_after"], 0)
        u[:, :2, :4] = 49
        np.testing.assert_array_equal(z, solver.diagnose(s, u, np.zeros(n, "f"))[0])
        u[:, 2, 2] = (11 - j[valid]) * 3
        case, stats = solver.diagnose(s, u, np.zeros(n, "f"))
        self.assertLess(stats["residual_after"], 1.0e-3)
        self.assertGreater(stats["residual_before"], 1)
        self.assertTrue(np.all(case[..., 0] >= case[..., 1]))

    def test_motion_and_drying(self) -> None:
        shape = (8, 10)
        base = np.zeros(shape, "f")
        base[3, 3] = 1
        z = np.zeros((*shape, len(balance.LABELS)), "f")
        z[..., 8] = 2
        domain = np.ones(shape, bool)
        first = national_cost.advance(base, z, domain)
        self.assertAlmostEqual(first[3, 5], 0.55)
        self.assertEqual(first[3, 3], 0.0)
        z[..., 5] = 20
        self.assertLess(national_cost.advance(base, z, domain)[3, 5], 0.15)
        domain[3, 5] = False
        self.assertFalse(national_cost.advance(base, z, domain).any())

    def test_alignment(self) -> None:
        for step in (2, 3, 5):
            p, q = np.indices((110, 110), dtype="f")
            v = np.zeros((*p.shape, len(balance.LABELS)), "f")
            v[..., 0] = q * step + step // 2
            v[..., 1] = p * step + step // 2
            at = (102, 112)
            sub, hi = resolution.extract(v, step, at, np.ones_like(p))
            r, c = env.axes(at, 128, 1)
            np.testing.assert_allclose(sub[..., 0], c[SUBSET], atol=0.13)
            np.testing.assert_allclose(sub[..., 1], r[SUBSET], atol=0.13)
            self.assertEqual(hi.shape, (64, 64, 4))
        self.assertEqual(resolution.needed([13, 15, 60]), [4, 5, 6, 19, 20])


class Band(unittest.TestCase):
    def test_clocks_and_split(self) -> None:
        hours = np.arange(1000, 1500)
        low, high = band_data.clocks(hours)
        np.testing.assert_array_equal(low[:, 0], hours)
        self.assertTrue(np.all(high + 2 <= hours[:, None]))
        self.assertTrue(np.all(high % 12 == 0))
        t = np.arange(1, 898, 3)
        i, j = band_net.calendar(t, 0, 901)
        np.testing.assert_array_equal(j * 12, band_data.clocks(t[i])[1])
        self.assertLess((t[i] + 60).max(), 901)
        with self.assertRaises(ValueError):
            band_net.calendar(t, 0, 870)
        with self.assertRaises(ValueError):
            band_net.Dataset(Path("."), (2024, 2026))

    def test_issuance_input_matches_training_layout(self) -> None:
        g = band_data.Project()
        x = np.zeros((2, 7, len(g.z), 16), "f")
        u = np.zeros((2, 3, len(g.balloon), 8, 5), "f")
        u[..., 4] = 4000
        t = np.array([474460, 474470])
        w = Window(t, x, u)
        first = band_issue.features(w, g)
        self.assertEqual(first.shape, (2, *band_data.SHAPE, band_net.NINPUT))
        x[:, 1] = 77.0
        x[:, 5:] = 50.0
        u[:, 2] = 1.0e5
        np.testing.assert_array_equal(band_issue.features(w, g), first)
        x[:, 0, :, 0] = 67
        self.assertFalse(np.array_equal(first, band_issue.features(w, g)))

    def test_missing_and_unqualified_are_excluded(self) -> None:
        g = band_data.Project()
        x = np.full((2, 3, len(g.z), 16), np.nan, "f")
        ok = np.zeros(x.shape[:3], bool)
        x[0, 0, 0, 8] = 0.10
        x[1, 0, 0, 8] = 0.10
        ok[1, 0, 0] = True
        x[1, 2, 1, 12] = 0
        h, n = g.labels(x, ok)
        self.assertEqual(n[0].sum(), 0)
        self.assertEqual(n[1, ..., 0].sum(), 1)
        self.assertEqual(h[1, ..., 0].sum(), 0)
        self.assertEqual(h[1, ..., 1:3].sum(), 2)

    def test_shape_and_temporal_interpolation(self) -> None:
        torch.set_num_threads(1)
        with torch.inference_mode():
            p = band_net.forecast(
                [band_net.Forecast().eval()],
                np.zeros((1, *band_data.SHAPE, band_net.NINPUT), "f"),
                "cpu",
            )
        self.assertEqual(p.shape, (1, 20, 40, 48, 6))
        self.assertTrue(np.isfinite(p).all() and np.all((p > 0) & (p < 1)))
        x = np.broadcast_to(band_data.CENTERS[:, None, None, None], p[0].shape)
        for h in range(13, 61):
            np.testing.assert_allclose(band_issue.hour(x, h), min(59, h), atol=1.0e-5)
