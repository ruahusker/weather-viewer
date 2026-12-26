"""100% observation-only semi-Lagrangian Neural-QG dynamical core (`NeuralQGCore`).

Coarse-grid (~80 km, 96x60) CONUS + eastern Pacific hybrid physical-ML model:
  - Dynamic state S (8 channels):
      0: mslp_anom_hpa      (MSLP - 1013.25)
      1: z500_anom_m        (Z500 - z500_bg(lat))
      2: z850_anom_m        (Z850 - z850_bg(lat))
      3: t_surf_c           (2m temperature anomaly vs 10 C)
      4: td_surf_c          (2m dewpoint anomaly vs 0 C)
      5: u500_ms            (500 hPa zonal wind, m/s)
      6: v500_ms            (500 hPa meridional wind, m/s)
      7: thick_anom_m       ((Z500 - Z1000) - thick_bg(lat))
  - Static + F00 tendency context C (10 channels, fixed over rollout):
      0: lat_norm           1: lon_norm           2: f_norm
      3: obs_density_surf   4: obs_density_raob
      5: d_mslp_3h          6: d_mslp_6h          7: d_t_3h
      8: d_z500_12h         9: d_z850_12h

Each 3-hour step combines:
  1. Exact geostrophic winds & QG diagnostics (vorticity, vorticity advection,
     thermal/thickness advection) computed on physical fields.
  2. Unconditionally stable semi-Lagrangian backward advection via bilinear
     `F.grid_sample` along upper-level and steering winds.
  3. A compact multi-scale residual CNN (dilations 1,2,4,2, ~250k params,
     strictly zero-initialized final conv) producing bounded 3-hour tendencies.
  4. Soft hydrostatic reconciliation between thickness, Z500, and MSLP.

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs are used anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F

GRAV = 9.80665
OMEGA = 7.292115e-5
HPA_TO_Z1000 = 8.43
Z_REF_1000 = 111.0
Z_REF_500 = 5574.0
Z_REF_850 = 1457.0
LON0 = -108.0
LAT0 = 42.0
DX_KM = 80.0
DY_KM = 80.0
NX = 96
NY = 60
DT_HOURS = 3.0
DT_SECONDS = DT_HOURS * 3600.0

STATE_CHANNELS = 8
CTX_CHANNELS = 10
PHYS_DIAG_CHANNELS = 6
TIME_CHANNELS = 4

STATE_SCALE = np.array([10.0, 120.0, 80.0, 12.0, 12.0, 18.0, 18.0, 120.0], dtype=np.float32)
STEP_LIMIT = np.array([12.0, 120.0, 90.0, 10.0, 10.0, 20.0, 20.0, 100.0], dtype=np.float32)


@dataclass(frozen=True)
class NeuralQGGrid:
    """Geometry for the 96x60 (~80 km) CONUS + eastern Pacific grid."""

    nx: int = NX
    ny: int = NY
    dx_m: float = DX_KM * 1000.0
    dy_m: float = DY_KM * 1000.0
    lon0: float = LON0
    lat0: float = LAT0

    def latlon(self) -> tuple[np.ndarray, np.ndarray]:
        xs = (np.arange(self.nx, dtype=np.float64) - 0.5 * (self.nx - 1)) * (self.dx_m / 1000.0)
        ys = (np.arange(self.ny, dtype=np.float64) - 0.5 * (self.ny - 1)) * (self.dy_m / 1000.0)
        xx, yy = np.meshgrid(xs, ys)
        lat = np.clip(self.lat0 + yy / 111.2, 12.0, 76.0)
        lon = self.lon0 + xx / (111.2 * np.maximum(np.cos(np.radians(lat)), 0.22))
        return lat.astype(np.float32), lon.astype(np.float32)

    def project(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lat_c = np.clip(np.asarray(lat, dtype=np.float64), 12.0, 76.0)
        lon_a = np.asarray(lon, dtype=np.float64)
        y_km = (lat_c - self.lat0) * 111.2
        x_km = (lon_a - self.lon0) * (111.2 * np.maximum(np.cos(np.radians(lat_c)), 0.22))
        col = x_km / (self.dx_m / 1000.0) + 0.5 * (self.nx - 1)
        row = y_km / (self.dy_m / 1000.0) + 0.5 * (self.ny - 1)
        return col.astype(np.float32), row.astype(np.float32)


def _barnes(
    col: np.ndarray, row: np.ndarray, ny: int, nx: int, radius: float, k: int
) -> tuple[np.ndarray, np.ndarray]:
    gy, gx = np.mgrid[0:ny, 0:nx]
    gpts = np.column_stack((gx.ravel(), gy.ravel())).astype(np.float64)
    spts = np.column_stack((col, row)).astype(np.float64)
    k_eff = min(k, len(spts))
    dists, idx = cKDTree(spts).query(gpts, k=k_eff)
    if k_eff == 1:
        dists, idx = dists[:, None], idx[:, None]
    w = np.exp(-0.5 * (dists / max(radius, 0.5)) ** 2).astype(np.float32)
    return idx.astype(np.int64), w


def _bilinear(col: np.ndarray, row: np.ndarray, ny: int, nx: int) -> dict[str, np.ndarray]:
    c = np.clip(col, 0.0, float(nx - 1) - 1e-4)
    r = np.clip(row, 0.0, float(ny - 1) - 1e-4)
    x0 = np.floor(c).astype(np.int64)
    y0 = np.floor(r).astype(np.int64)
    wx = (c - x0).astype(np.float32)
    wy = (r - y0).astype(np.float32)
    return {
        "x0": x0, "y0": y0, "x1": x0 + 1, "y1": y0 + 1,
        "w00": (1.0 - wx) * (1.0 - wy),
        "w10": wx * (1.0 - wy),
        "w01": (1.0 - wx) * wy,
        "w11": wx * wy,
    }


def sample_sites(field: Tensor, cfg: dict[str, Tensor]) -> Tensor:
    """Bilinearly sample (..., ny, nx) at precomputed station coords."""
    x0, y0, x1, y1 = cfg["x0"], cfg["y0"], cfg["x1"], cfg["y1"]
    return (
        field[..., y0, x0] * cfg["w00"]
        + field[..., y0, x1] * cfg["w10"]
        + field[..., y1, x0] * cfg["w01"]
        + field[..., y1, x1] * cfg["w11"]
    )


class NeuralQGAnalyzer:
    """Projects strictly F00 + past (-3h/-6h/-12h) ASOS, NDBC buoy & radiosonde obs to (60, 96)."""

    def __init__(
        self,
        surf_lonlat: np.ndarray,
        raob_lonlat: np.ndarray,
        buoy_lonlat: np.ndarray | None = None,
        grid: NeuralQGGrid | None = None,
    ) -> None:
        self.grid = grid or NeuralQGGrid()
        self.n_surf = len(surf_lonlat)
        self.n_raob = len(raob_lonlat)
        self.n_buoy = 0 if buoy_lonlat is None else len(buoy_lonlat)
        all_s = np.concatenate((surf_lonlat, buoy_lonlat), axis=0) if self.n_buoy else surf_lonlat
        sc, sr = self.grid.project(all_s[:, 0], all_s[:, 1])
        rc, rr = self.grid.project(raob_lonlat[:, 0], raob_lonlat[:, 1])
        self.s_idx, self.s_w = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=2.6, k=18)
        self.s_idx_b, self.s_w_b = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=6.5, k=24)
        self.r_idx, self.r_w = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=5.0, k=10)
        self.r_idx_b, self.r_w_b = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=10.5, k=14)

        surf_c, surf_r = self.grid.project(surf_lonlat[:, 0], surf_lonlat[:, 1])
        self.surf_sample = _bilinear(surf_c, surf_r, self.grid.ny, self.grid.nx)
        self.raob_sample = _bilinear(rc, rr, self.grid.ny, self.grid.nx)

        lat, lon = self.grid.latlon()
        self.lat = lat
        self.lon = lon
        self.z500_bg = (Z_REF_500 - 18.0 * (lat - self.grid.lat0)).astype(np.float32)
        self.z850_bg = (Z_REF_850 - 6.0 * (lat - self.grid.lat0)).astype(np.float32)
        self.thick_bg = (self.z500_bg - Z_REF_1000).astype(np.float32)
        self.lat_norm = ((lat - self.grid.lat0) / 15.0).astype(np.float32)
        self.lon_norm = ((lon - self.grid.lon0) / 30.0).astype(np.float32)
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.f_norm = ((f_lat - 1.0e-4) / 3.0e-5).astype(np.float32)
        self.dens_surf = np.clip(self.s_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 6.0, 0.0, 1.0).astype(np.float32)
        self.dens_raob = np.clip(self.r_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 3.0, 0.0, 1.0).astype(np.float32)
        self.surf_sample_all = self.surf_sample

    def make_extra_sample(self, lonlat: np.ndarray) -> dict[str, np.ndarray]:
        c, r = self.grid.project(lonlat[:, 0], lonlat[:, 1])
        return _bilinear(c, r, self.grid.ny, self.grid.nx)

    def _interp(
        self, vals: np.ndarray, idx: np.ndarray, w: np.ndarray, idx_b: np.ndarray, w_b: np.ndarray, default: float
    ) -> np.ndarray:
        v = vals[:, idx]
        ok = np.isfinite(v)
        ww = np.where(ok, w[None], 0.0)
        ws = ww.sum(axis=-1)
        num = (np.where(ok, v, 0.0) * ww).sum(axis=-1)

        vb = vals[:, idx_b]
        okb = np.isfinite(vb)
        wwb = np.where(okb, w_b[None], 0.0)
        wsb = wwb.sum(axis=-1)
        numb = (np.where(okb, vb, 0.0) * wwb).sum(axis=-1)

        broad = np.where(wsb > 1e-4, numb / np.maximum(wsb, 1e-4), default)
        ab = np.clip(wsb / 0.25, 0.0, 1.0)
        bg = ab * broad + (1.0 - ab) * default
        af = np.clip(ws / 0.35, 0.0, 1.0)
        fine = np.where(ws > 1e-4, num / np.maximum(ws, 1e-4), bg)
        return (af * fine + (1.0 - af) * bg).astype(np.float32).reshape(len(vals), self.grid.ny, self.grid.nx)

    def _smooth(self, a: np.ndarray, sigma: float = 0.85) -> np.ndarray:
        return np.stack([gaussian_filter(a[b], sigma=sigma, mode="nearest") for b in range(len(a))], axis=0)

    def build_inputs(
        self,
        surf_mslp: np.ndarray,
        surf_mslp_m3: np.ndarray,
        surf_mslp_m6: np.ndarray,
        surf_t_f: np.ndarray,
        surf_t_m3_f: np.ndarray,
        surf_td_f: np.ndarray,
        raob_z500: np.ndarray,
        raob_z500_m12: np.ndarray,
        raob_z850: np.ndarray,
        raob_z850_m12: np.ndarray,
        raob_u500_kt: np.ndarray,
        raob_v500_kt: np.ndarray,
        buoy_mslp: np.ndarray | None = None,
        buoy_mslp_m3: np.ndarray | None = None,
        buoy_mslp_m6: np.ndarray | None = None,
        buoy_t_c: np.ndarray | None = None,
        buoy_td_c: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (state0 [B, 8, NY, NX], ctx [B, 10, NY, NX]) in physical units (clean anomalies)."""
        bsz = len(surf_mslp)
        kt_to_ms = 0.514444

        def _cat_s(s_arr: np.ndarray, b_arr: np.ndarray | None) -> np.ndarray:
            if self.n_buoy:
                pad = (
                    np.full((bsz, self.n_buoy), np.nan, dtype=np.float32)
                    if b_arr is None
                    else b_arr.astype(np.float32)
                )
                return np.concatenate((s_arr.astype(np.float32), pad), axis=1)
            return s_arr.astype(np.float32)

        def _clean(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
            return np.where((a >= lo) & (a <= hi), a, np.nan).astype(np.float32)

        p0 = _clean(_cat_s(surf_mslp, buoy_mslp), 920.0, 1065.0)
        pm3 = _clean(_cat_s(surf_mslp_m3, buoy_mslp_m3), 920.0, 1065.0)
        pm6 = _clean(_cat_s(surf_mslp_m6, buoy_mslp_m6), 920.0, 1065.0)
        bt_f = None if buoy_t_c is None else buoy_t_c * 1.8 + 32.0
        btd_f = None if buoy_td_c is None else buoy_td_c * 1.8 + 32.0
        t0_c = (_clean(_cat_s(surf_t_f, bt_f), -70.0, 135.0) - 32.0) * (5.0 / 9.0)
        td0_c = (_clean(_cat_s(surf_td_f, btd_f), -80.0, 100.0) - 32.0) * (5.0 / 9.0)
        t_m3_c = (_clean(surf_t_m3_f, -70.0, 135.0) - 32.0) * (5.0 / 9.0)
        t0_s_c = (_clean(surf_t_f, -70.0, 135.0) - 32.0) * (5.0 / 9.0)

        mslp_g = self._smooth(self._interp(p0, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 1013.25))
        dp3 = _clean(p0 - pm3, -25.0, 25.0)
        dp6 = _clean(p0 - pm6, -40.0, 40.0)
        dp3_g = self._smooth(self._interp(dp3, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 0.0))
        dp6_g = self._smooth(self._interp(dp6, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 0.0))
        tc_g = self._smooth(self._interp(t0_c, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 10.0))
        tdc_g = self._smooth(self._interp(td0_c, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 0.0))
        dt3_s = _clean(t0_s_c - t_m3_c, -20.0, 20.0)
        # Tendency uses surface-only indices padded with NaN for buoys if present
        dt3_all = _cat_s(dt3_s, np.full((bsz, self.n_buoy), np.nan, np.float32) if self.n_buoy else None)
        dt3_g = self._smooth(self._interp(dt3_all, self.s_idx, self.s_w, self.s_idx_b, self.s_w_b, 0.0))

        z5 = _clean(raob_z500, 4600.0, 6150.0)
        z5_p = _clean(raob_z500_m12, 4600.0, 6150.0)
        z5_fill = np.where(np.isfinite(z5), z5, z5_p)
        z8 = _clean(raob_z850, 900.0, 1800.0)
        z8_p = _clean(raob_z850_m12, 900.0, 1800.0)
        z8_fill = np.where(np.isfinite(z8), z8, z8_p)
        u5 = _clean(raob_u500_kt * kt_to_ms, -80.0, 80.0)
        v5 = _clean(raob_v500_kt * kt_to_ms, -80.0, 80.0)

        z5_g = self._smooth(self._interp(z5_fill, self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, np.nan))
        z5_g = np.where(np.isfinite(z5_g), z5_g, self.z500_bg[None])
        dz5_g = self._smooth(self._interp(_clean(z5 - z5_p, -400.0, 400.0), self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, 0.0))
        z8_g = self._smooth(self._interp(z8_fill, self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, np.nan))
        z8_g = np.where(np.isfinite(z8_g), z8_g, self.z850_bg[None])
        dz8_g = self._smooth(self._interp(_clean(z8 - z8_p, -250.0, 250.0), self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, 0.0))
        u5_g = self._smooth(self._interp(u5, self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, 12.0))
        v5_g = self._smooth(self._interp(v5, self.r_idx, self.r_w, self.r_idx_b, self.r_w_b, 0.0))

        mslp_anom = mslp_g - 1013.25
        z500_anom = z5_g - self.z500_bg[None]
        z850_anom = z8_g - self.z850_bg[None]
        z1000 = Z_REF_1000 + HPA_TO_Z1000 * mslp_anom
        thick_anom = (z5_g - z1000) - self.thick_bg[None]

        state0 = np.stack(
            (mslp_anom, z500_anom, z850_anom, tc_g - 10.0, tdc_g, u5_g, v5_g, thick_anom), axis=1
        ).astype(np.float32)
        b_cast = lambda a: np.broadcast_to(a[None], (bsz, self.grid.ny, self.grid.nx)).copy()
        ctx = np.stack(
            (
                b_cast(self.lat_norm),
                b_cast(self.lon_norm),
                b_cast(self.f_norm),
                b_cast(self.dens_surf),
                b_cast(self.dens_raob),
                np.clip(dp3_g / 5.0, -5.0, 5.0),
                np.clip(dp6_g / 8.0, -5.0, 5.0),
                np.clip(dt3_g / 5.0, -5.0, 5.0),
                np.clip(dz5_g / 60.0, -5.0, 5.0),
                np.clip(dz8_g / 40.0, -5.0, 5.0),
            ),
            axis=1,
        ).astype(np.float32)
        return state0, ctx


class _ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, padding_mode="replicate")
        self.norm2 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation, padding_mode="replicate")

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class NeuralQGCore(nn.Module):
    """Differentiable semi-Lagrangian physics-guided 3-hour dynamical core."""

    def __init__(self, grid: NeuralQGGrid | None = None, hidden: int = 64) -> None:
        super().__init__()
        self.grid = grid or NeuralQGGrid()
        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32))[None, None])
        self.register_buffer("scale", torch.from_numpy(STATE_SCALE)[None, :, None, None])
        self.register_buffer("limit", torch.from_numpy(STEP_LIMIT)[None, :, None, None])

        # Normalized base coordinates [-1, 1] for F.grid_sample (x=col, y=row)
        gx = torch.linspace(-1.0, 1.0, self.grid.nx)
        gy = torch.linspace(-1.0, 1.0, self.grid.ny)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        base_grid = torch.stack((xx, yy), dim=-1)  # (NY, NX, 2)
        self.register_buffer("base_grid", base_grid[None])

        # Learnable advection efficiency factors (bounded strictly positive)
        self._adv_u_raw = nn.Parameter(torch.tensor(0.0))  # [0, 1.2] -> init 0.6
        self._adv_l_raw = nn.Parameter(torch.tensor(0.0))  # [0, 1.2] -> init 0.6
        self._hydro_raw = nn.Parameter(torch.tensor(-1.0)) # [0, 0.5]

        in_ch = STATE_CHANNELS * 2 + PHYS_DIAG_CHANNELS + CTX_CHANNELS + TIME_CHANNELS
        self.stem = nn.Conv2d(in_ch, hidden, 3, padding=1, padding_mode="replicate")
        self.blocks = nn.Sequential(
            _ResBlock(hidden, dilation=1),
            _ResBlock(hidden, dilation=2),
            _ResBlock(hidden, dilation=4),
            _ResBlock(hidden, dilation=2),
        )
        self.head_norm = nn.GroupNorm(8, hidden)
        self.head = nn.Conv2d(hidden, STATE_CHANNELS, 1)
        # Strictly zero-init final conv -> pure advection at step 0!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _grad(self, f: Tensor) -> tuple[Tensor, Tensor]:
        dx2 = 2.0 * self.grid.dx_m
        dy2 = 2.0 * self.grid.dy_m
        dfdx = torch.empty_like(f)
        dfdy = torch.empty_like(f)
        dfdx[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / dx2
        dfdx[..., 0] = (f[..., 1] - f[..., 0]) / self.grid.dx_m
        dfdx[..., -1] = (f[..., -1] - f[..., -2]) / self.grid.dx_m
        dfdy[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / dy2
        dfdy[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / self.grid.dy_m
        dfdy[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / self.grid.dy_m
        return dfdx, dfdy

    def _advect(self, field: Tensor, u_ms: Tensor, v_ms: Tensor) -> Tensor:
        """Backward semi-Lagrangian advection in normalized [-1, 1] grid coordinates."""
        # Convert displacement (m) to normalized coords (width spans nx-1 cells -> 2.0 units)
        dx_norm = (u_ms * DT_SECONDS) / ((self.grid.nx - 1) * self.grid.dx_m) * 2.0
        dy_norm = (v_ms * DT_SECONDS) / ((self.grid.ny - 1) * self.grid.dy_m) * 2.0
        back = torch.stack(
            (
                self.base_grid[..., 0] - dx_norm.squeeze(1),
                self.base_grid[..., 1] - dy_norm.squeeze(1),
            ),
            dim=-1,
        ).clamp(-1.0, 1.0)
        return F.grid_sample(field, back, mode="bilinear", padding_mode="border", align_corners=True)

    def step(self, state: Tensor, ctx: Tensor, valid_hour: Tensor) -> Tensor:
        """Advance physical state (B, 8, NY, NX) by +3 hours."""
        mslp_a = state[:, 0:1]
        z500_a = state[:, 1:2]
        u500_o = state[:, 5:6]
        v500_o = state[:, 6:7]
        thick_a = state[:, 7:8]

        # 1. Geostrophic winds and QG diagnostics
        dz5_dx, dz5_dy = self._grad(z500_a)
        dp_dx, dp_dy = self._grad(mslp_a)
        inv_f = GRAV / self.f_field
        u_g5 = (-inv_f * dz5_dy).clamp(-65.0, 65.0)
        v_g5 = (inv_f * dz5_dx).clamp(-65.0, 65.0)
        u_gs = (-inv_f * HPA_TO_Z1000 * dp_dy).clamp(-45.0, 45.0)
        v_gs = (inv_f * HPA_TO_Z1000 * dp_dx).clamp(-45.0, 45.0)

        # Blend analyzed 500 hPa wind with geostrophic wind for smooth steering
        u_500 = 0.5 * u500_o + 0.5 * u_g5
        v_500 = 0.5 * v500_o + 0.5 * v_g5
        u_steer = 0.55 * u_500 + 0.45 * u_gs
        v_steer = 0.55 * v_500 + 0.45 * v_gs

        du_dx, du_dy = self._grad(u_500)
        dv_dx, dv_dy = self._grad(v_500)
        vort = (dv_dx - du_dy).clamp(-5e-4, 5e-4)
        dvor_dx, dvor_dy = self._grad(vort)
        vort_adv = (-(u_500 * dvor_dx + v_500 * dvor_dy)).clamp(-5e-9, 5e-9) * 1.0e9
        dth_dx, dth_dy = self._grad(thick_a)
        th_adv = (-(u_steer * dth_dx + v_steer * dth_dy)).clamp(-1e-2, 1e-2) * 1.0e3

        diag = torch.cat(
            (u_g5 / 20.0, v_g5 / 20.0, u_gs / 15.0, v_gs / 15.0, vort_adv / 2.0, th_adv / 2.0), dim=1
        )

        # 2. Semi-Lagrangian advection (upper vs lower layers)
        c_u = 1.2 * torch.sigmoid(self._adv_u_raw)
        c_l = 1.2 * torch.sigmoid(self._adv_l_raw)
        s_upper_adv = self._advect(state[:, [1, 5, 6]], c_u * u_500, c_u * v_500)
        s_lower_adv = self._advect(state[:, [0, 2, 3, 4, 7]], c_l * u_steer, c_l * v_steer)
        state_adv = torch.cat(
            (s_lower_adv[:, 0:1], s_upper_adv[:, 0:1], s_lower_adv[:, 1:4], s_upper_adv[:, 1:3], s_lower_adv[:, 4:5]),
            dim=1,
        )

        # 3. Time clock channels (diurnal + seasonal forcing for T/Td/P!)
        hr = (valid_hour.float() % 24.0) * (2.0 * math.pi / 24.0)
        doy = (valid_hour.float() / 24.0) * (2.0 * math.pi / 365.2425)
        t_vec = torch.stack((torch.sin(hr), torch.cos(hr), torch.sin(doy), torch.cos(doy)), dim=1)
        t_map = t_vec[:, :, None, None].expand(-1, -1, self.grid.ny, self.grid.nx)

        # 4. Multi-scale residual CNN tendency
        x = torch.cat((state_adv / self.scale, state / self.scale, diag, ctx, t_map), dim=1)
        h = self.blocks(F.silu(self.stem(x)))
        delta = torch.tanh(self.head(F.silu(self.head_norm(h)))) * self.limit
        nxt = state_adv + delta

        # 5. Soft hydrostatic reconciliation between thickness, Z500, and MSLP
        w_h = 0.5 * torch.sigmoid(self._hydro_raw)
        thick_hypso = nxt[:, 1:2] - HPA_TO_Z1000 * nxt[:, 0:1]
        thick_new = (1.0 - w_h) * nxt[:, 7:8] + w_h * thick_hypso
        return torch.cat((nxt[:, :7], thick_new), dim=1)

    def forward(
        self,
        state0: Tensor,
        ctx: Tensor,
        issue_hour: Tensor,
        leads: Sequence[int] | np.ndarray,
    ) -> Tensor:
        """Roll forward from F00 in 3-hour steps, returning (B, len(leads), 8, NY, NX)."""
        lead_list = [int(h) for h in leads]
        max_h = max(lead_list)
        if any(h % 3 != 0 or h < 0 for h in lead_list):
            raise ValueError(f"NeuralQGCore leads must be non-negative multiples of 3: {lead_list}")
        snaps: dict[int, Tensor] = {0: state0}
        curr = state0
        for h in range(3, max_h + 1, 3):
            curr = self.step(curr, ctx, issue_hour + h)
            snaps[h] = curr
        return torch.stack([snaps[h] for h in lead_list], dim=1)
