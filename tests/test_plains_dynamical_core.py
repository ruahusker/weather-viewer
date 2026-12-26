"""Unit tests for the 2-layer baroclinic QG dynamical core (`dynamical_core.py`)."""

from __future__ import annotations

import os
import time
import unittest

import numpy as np
import torch

os.environ.setdefault("WX_PLAINS_DOMAIN", "conus")
os.environ.setdefault("WX_PLAINS_EXTENDED", "1")

from pipeline.plains.dynamical_core import (  # noqa: E402
    CoreGrid,
    DynamicalCore,
    HPA_TO_Z1000,
    StationAnalyzer,
    Z_REF_1000,
    Z_REF_500,
    _bilinear_grid_coords,
    extract_station_features,
)


class TestDynamicalCore(unittest.TestCase):
    def setUp(self) -> None:
        torch.set_num_threads(1)
        self.grid = CoreGrid()
        self.core = DynamicalCore(grid=self.grid, dt_minutes=20.0).eval()

    def _synthetic_baroclinic_wave(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        lat, lon = self.grid.latlon()
        # Background zonal baroclinic jet + localized upper trough tilted west of surface low
        z_bar_bg = Z_REF_500 - 20.0 * (lat - 42.0)
        wave_env = np.exp(-((lat - 43.0) / 10.0) ** 2 - ((lon + 115.0) / 14.0) ** 2)
        wave_s = np.exp(-((lat - 42.0) / 9.0) ** 2 - ((lon + 109.0) / 12.0) ** 2)
        z_u0 = z_bar_bg - 140.0 * wave_env
        z_l0 = Z_REF_1000 - 120.0 * wave_s  # ~-14 hPa surface low ahead of 500 hPa trough
        t_c0 = 15.0 - 0.8 * (lat - 42.0) + 5.0 * wave_s
        td_c0 = t_c0 - 6.0
        return (
            torch.from_numpy(z_u0[None].astype(np.float32)),
            torch.from_numpy(z_l0[None].astype(np.float32)),
            torch.from_numpy(t_c0[None].astype(np.float32)),
            torch.from_numpy(td_c0[None].astype(np.float32)),
        )

    def test_stability_bounds_and_speed_through_f84(self) -> None:
        z_u0, z_l0, t_c0, td_c0 = self._synthetic_baroclinic_wave()
        leads = [0, 6, 12, 24, 36, 48, 60, 72, 84]
        with torch.inference_mode():
            t0 = time.monotonic()
            out = self.core(z_u0, z_l0, t_c0, td_c0, leads)
            dt_s = time.monotonic() - t0
        for key in ("mslp_hpa", "z500_m", "tv_bar_k", "t_c", "td_c", "u500_ms", "v500_ms", "vort500"):
            x = out[key]
            self.assertEqual(tuple(x.shape), (1, len(leads), self.grid.ny, self.grid.nx))
            self.assertTrue(torch.isfinite(x).all(), f"Non-finite values in {key}")
        self.assertGreaterEqual(float(out["mslp_hpa"].min()), 930.0)
        self.assertLessEqual(float(out["mslp_hpa"].max()), 1060.0)
        self.assertGreaterEqual(float(out["z500_m"].min()), 4500.0)
        self.assertLessEqual(float(out["z500_m"].max()), 6250.0)
        self.assertLess(dt_s, 3.0, f"Dynamical core F00-F84 too slow: {dt_s:.2f}s")
        print(f"\nDynamicalCore F00-F84 (1 CPU thread, 128x80, dt=20m): {dt_s:.3f}s")

    def test_eastward_wave_propagation_beats_persistence(self) -> None:
        # Verify the trough propagates eastward under the baroclinic jet and beats persistence
        # at F12 against a realistically displaced (~6 deg east) trough truth.
        z_u0, z_l0, t_c0, td_c0 = self._synthetic_baroclinic_wave()
        with torch.inference_mode():
            out = self.core(z_u0, z_l0, t_c0, td_c0, [0, 12, 24])
        z0 = out["z500_m"][0, 0].numpy()
        z12 = out["z500_m"][0, 1].numpy()
        z24 = out["z500_m"][0, 2].numpy()
        lat, lon = self.grid.latlon()
        z_bar_bg = Z_REF_500 - 20.0 * (lat - 42.0)
        c0 = int(np.unravel_index(np.argmin(z0 - z_bar_bg), z0.shape)[1])
        c12 = int(np.unravel_index(np.argmin(z12 - z_bar_bg), z12.shape)[1])
        c24 = int(np.unravel_index(np.argmin(z24 - z_bar_bg), z24.shape)[1])
        self.assertGreater(c12, c0, f"Expected eastward trough propagation F00->F12, got col {c0} -> {c12}")
        self.assertGreater(c24, c12, f"Expected eastward trough propagation F12->F24, got col {c12} -> {c24}")
        # Realistic ~6.5 deg east translation over 12h (~14 m/s mid-latitude jet)
        truth12 = z_bar_bg - 140.0 * np.exp(-((lat - 43.0) / 10.0) ** 2 - ((lon + 108.5) / 14.0) ** 2)
        interior = self.grid.sponge_mask(width=12) > 0.99
        mae_pers = float(np.mean(np.abs(z0[interior] - truth12[interior])))
        mae_dyn = float(np.mean(np.abs(z12[interior] - truth12[interior])))
        self.assertLess(mae_dyn, mae_pers, f"Dyn F12 MAE {mae_dyn:.2f} did not beat persistence {mae_pers:.2f}")
        print(f"Eastward wave propagation: col {c0} -> {c12} -> {c24}, F12 Z500 MAE pers={mae_pers:.2f}m dyn={mae_dyn:.2f}m")

    def test_gradients_flow_and_analyzer_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        surf_ll = np.column_stack((rng.uniform(-125, -70, 80), rng.uniform(26, 49, 80)))
        raob_ll = np.column_stack((rng.uniform(-125, -70, 20), rng.uniform(26, 49, 20)))
        analyzer = StationAnalyzer(surf_ll, raob_ll, grid=self.grid)
        surf_mslp = np.full((1, 80), 1013.25, dtype=np.float32) + rng.normal(0, 5, (1, 80)).astype(np.float32)
        surf_t = np.full((1, 80), 55.0, dtype=np.float32)
        surf_td = np.full((1, 80), 42.0, dtype=np.float32)
        raob_z = np.full((1, 20), 5600.0, dtype=np.float32) + rng.normal(0, 40, (1, 20)).astype(np.float32)
        init = analyzer.analyze(surf_mslp, surf_t, surf_td, raob_z)
        zu = torch.from_numpy(init["z_u"])
        zl = torch.from_numpy(init["z_l"])
        tc = torch.from_numpy(init["t_c"])
        td = torch.from_numpy(init["td_c"])

        self.core.train()
        out = self.core(zu, zl, tc, td, [0, 6, 12])
        loss = (out["mslp_hpa"] - 1013.25).square().mean() + (out["z500_m"] - 5600.0).square().mean() * 1e-4
        loss.backward()
        self.assertIsNotNone(self.core._ld_km_raw.grad)
        self.assertTrue(torch.isfinite(self.core._ld_km_raw.grad).all())
        self.assertIsNotNone(self.core._adv_scale_raw.grad)

        cfg = {k: torch.from_numpy(v) for k, v in analyzer.surf_sample.items()}
        feats = extract_station_features(out, cfg)
        self.assertEqual(tuple(feats.shape), (1, 3, 80, 8))
        self.assertTrue(torch.isfinite(feats).all())
        # Verify exact physical mapping at F00: z_l = Z_REF_1000 + HPA_TO_Z1000*(mslp-1013.25)
        mslp_chk = Z_REF_1000 + HPA_TO_Z1000 * (out["mslp_hpa"][0, 0] - 1013.25)
        torch.testing.assert_close(mslp_chk, zl[0].clamp(-700, 600), atol=1e-2, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
