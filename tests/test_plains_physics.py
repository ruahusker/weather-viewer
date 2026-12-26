"""Unit tests for observation-only physics priors, adapters, and training losses."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from pipeline.plains.observations import LEVELS
from pipeline.plains.physics_priors import (
    HYPSO_CONST,
    PhysicsPriorAdapter,
    build_radiosonde_pairs,
    hydrostatic_hypsometric_loss,
    surface_consistency_loss,
    thermal_wind_loss,
)


class TestPlainsPhysics(unittest.TestCase):
    def test_hydrostatic_hypsometric_loss_near_zero_on_isa(self) -> None:
        # Construct an exact isothermal dry hydrostatic column (T=280 K, Td=-80 C -> q~0)
        t_k = 280.0
        t_c = t_k - 273.15
        z = np.zeros(len(LEVELS), dtype=np.float32)
        for i in range(1, len(LEVELS)):
            z[i] = z[i - 1] + HYPSO_CONST * t_k * math.log(LEVELS[i - 1] / LEVELS[i])
        ua = torch.zeros((2, 3, len(LEVELS), 5), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            ua_init = torch.zeros_like(ua)
            ua_init[..., 0] = t_c
            ua_init[..., 1] = -80.0
            ua_init[..., 4] = torch.from_numpy(z)
        ua = ua_init.clone().requires_grad_(True)
        loss = hydrostatic_hypsometric_loss(ua)
        self.assertTrue(torch.isfinite(loss))
        self.assertLess(float(loss.item()), 1e-3)
        loss.backward()
        self.assertTrue(torch.isfinite(ua.grad).all())

        # Perturbing 500 hPa height by +150 m must sharply increase the loss
        ua_bad = ua_init.clone()
        ua_bad[..., 3, 4] += 150.0
        loss_bad = hydrostatic_hypsometric_loss(ua_bad)
        self.assertGreater(float(loss_bad.item()), 0.5)

    def test_thermal_wind_loss_finite_and_differentiable(self) -> None:
        radios = np.array(
            [
                [-97.0, 40.0, 300.0],
                [-93.0, 40.0, 250.0],
                [-97.0, 44.0, 320.0],
                [-93.0, 44.0, 280.0],
            ],
            dtype=np.float32,
        )
        pairs_np = build_radiosonde_pairs(radios, max_km=900.0, k=3)
        self.assertGreater(len(pairs_np["i"]), 0)
        pairs = {k: torch.from_numpy(v) for k, v in pairs_np.items()}
        f = torch.randn((2, 2, 4, len(LEVELS), 5), requires_grad=True)
        y = f.detach().clone()
        # Exact match should give 0 loss
        loss_zero = thermal_wind_loss(f, y, pairs)
        self.assertTrue(torch.isfinite(loss_zero))
        self.assertLess(float(loss_zero.item()), 1e-5)
        loss_zero.backward()
        self.assertTrue(torch.isfinite(f.grad).all())
        # Missing observations should not produce NaNs
        y_nan = y.clone()
        y_nan[0, 0, 1] = float("nan")
        loss_nan = thermal_wind_loss(f.detach().requires_grad_(True), y_nan, pairs)
        self.assertTrue(torch.isfinite(loss_nan))

    def test_surface_consistency_loss(self) -> None:
        ok = torch.tensor([[[[60.0, 50.0, 3.0, 4.0, 5.0]]]])
        self.assertLess(float(surface_consistency_loss(ok).item()), 1e-4)
        bad = torch.tensor([[[[50.0, 60.0, 3.0, 4.0, 12.0]]]], requires_grad=True)
        loss = surface_consistency_loss(bad)
        self.assertGreater(float(loss.item()), 1.0)
        loss.backward()
        self.assertTrue(torch.isfinite(bad.grad).all())

    def test_physics_prior_adapter_zero_init_and_nan_safe(self) -> None:
        rng = np.random.default_rng(42)
        lons = rng.uniform(-102.0, -92.0, size=36)
        lats = rng.uniform(35.0, 45.0, size=36)
        elevs = rng.uniform(100.0, 500.0, size=36)
        coords = np.column_stack((lons, lats, elevs)).astype(np.float32)
        adapter = PhysicsPriorAdapter(coords, out_dim=128, hidden=32, k_grad=12, k_adv=16)

        surf = torch.randn((2, 7, 36, 16))
        surf[..., 0] = 60.0 + surf[..., 0] * 5.0
        surf[..., 1] = 48.0 + surf[..., 1] * 4.0
        surf[..., 6] = 15.0 + surf[..., 6] * 3.0
        surf[0, 0, 3, :] = float("nan")  # missing station
        surf[1, 2, :, :] = float("nan")  # missing lag
        leads = torch.tensor([[1, 6, 24], [3, 12, 48]])
        q = torch.tensor([0, 3, 10, 20])
        out = adapter(surf, leads, q)
        self.assertEqual(tuple(out.shape), (2, 3, 4, 128))
        self.assertTrue(torch.isfinite(out).all())
        # Strictly zero at initialization -> exact parity with parent model
        self.assertEqual(float(out.abs().max().item()), 0.0)

    def test_core9_v3_companion_loads_and_blends(self) -> None:
        import json
        import time
        from pathlib import Path

        from pipeline.plains.archive import ROOT, catalog
        from pipeline.plains.conditions import CoreEnsembleCompanion
        from pipeline.plains.records import FORECAST_HOURS, LAGS, UPPER_LAGS, UPPER_STEPS, Window

        folder = ROOT / "releases" / "fart-core9-v3"
        if not folder.is_dir():
            self.skipTest("fart-core9-v3 bundle not present")
        info = json.loads((folder / "manifest.json").read_text())
        report = json.loads((folder / "verification.json").read_text())
        t0 = time.perf_counter()
        comp = CoreEnsembleCompanion(folder, info, report)
        load_s = time.perf_counter() - t0
        self.assertEqual(len(comp.models), 6)

        sites = catalog()
        n_surf = len(sites["surface"])
        n_raob = len(sites["balloons"])
        win = Window(
            hours=np.array([499500], dtype=np.int64),
            surface=np.zeros((1, len(LAGS), n_surf, 16), dtype=np.float32),
            upper=np.zeros((1, len(UPPER_LAGS), n_raob, 8, 5), dtype=np.float32),
        )
        base_s = np.zeros((1, len(FORECAST_HOURS), n_surf, 18), dtype=np.float32)
        base_s[..., 0] = 55.0
        base_s[..., 1] = 42.0
        base_s[..., 4] = 8.0
        base_s[..., 6] = 13.0
        base_s[..., 9] = 2.0
        base_s[..., 10] = 0.2
        base_s[..., 11] = 0.05
        anchors = np.zeros((1, len(UPPER_STEPS), n_raob, 8, 5), dtype=np.float32)
        t1 = time.perf_counter()
        out_s, out_a, meta = comp.blend(win, base_s, anchors, 499500, refresh=False)
        fwd_s = time.perf_counter() - t1
        self.assertEqual(out_s.shape, base_s.shape)
        self.assertEqual(out_a.shape, anchors.shape)
        self.assertTrue(np.isfinite(out_s).all())
        self.assertTrue(np.isfinite(out_a).all())
        self.assertLess(fwd_s, 60.0)
        print(f"core9-v3 load={load_s:.2f}s fwd={fwd_s:.2f}s meta={meta}")

    def test_terrain_v2b_companion_bounds_and_taper(self) -> None:
        from pipeline.plains import companions
        from pipeline.plains.archive import ROOT, catalog
        from pipeline.plains.conditions import TerrainPhysicsV2bCompanion
        from pipeline.plains.records import coordinates, target_ids

        base_dir = ROOT / "releases" / "fart-conus-v2a"
        pkg_dir = ROOT / "releases" / "fart-terrain-v2b"
        if not pkg_dir.is_dir():
            self.skipTest("fart-terrain-v2b bundle not present")
        pin = companions.digest(pkg_dir / "manifest.json")
        info, report = companions.check(pkg_dir, "terrain_v2b", base_dir, pin, 500000)
        ids = target_ids(catalog()["surface"])
        surf_c = coordinates(catalog()["surface"])[ids]
        # Build synthetic points: 10 near ASOS, 10 strictly >= 80 km from nearest ASOS (outside taper)
        from scipy.spatial import cKDTree
        from pipeline.plains.interpolation import xy

        near = surf_c[:10].copy()
        tree = cKDTree(xy(surf_c))
        glon, glat = np.meshgrid(np.linspace(-118.0, -104.0, 35), np.linspace(34.0, 48.0, 35))
        cand = np.column_stack((glon.ravel(), glat.ravel(), np.full(glon.size, 1500.0))).astype(np.float32)
        d_cand = tree.query(xy(cand), k=1)[0]
        far = cand[d_cand >= 80.0][:10]
        self.assertGreaterEqual(len(far), 5, "Need remote test points >= 80 km from ASOS")
        pts = np.concatenate((near, far), axis=0)
        comp = TerrainPhysicsV2bCompanion(pkg_dir, info, report, pts, ids)
        fields = np.zeros((len(pts), 18), dtype=np.float32)
        fields[:, 0] = 45.0
        fields[:, 1] = 44.5  # tight dewpoint depression to verify Td <= T preservation
        fields[:, 4] = 2.0   # calm wind
        fields[:, 7] = 5.0   # clear sky
        orig_t = fields[:, 0].copy()
        out = comp.apply(fields.copy(), 499506)  # ~06Z nocturnal
        diff = out[:, 0] - orig_t
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.all(np.abs(diff) <= 2.5001))
        self.assertTrue(np.all(out[:, 1] <= out[:, 0]))
        # Points >= 80 km from ASOS are strictly outside the 45km/10km Gaussian taper -> exact zero change!
        np.testing.assert_array_equal(diff[10:], 0.0)


if __name__ == "__main__":
    unittest.main()
