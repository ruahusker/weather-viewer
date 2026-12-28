"""100% observation-only 3D mesoscale autoregressive atmospheric core (`NeuralAtmosCore`).

Coarse-mesoscale (~42 km, 192x120) CONUS + Eastern Pacific + Gulf + Arctic
semi-Lagrangian physics-guided rollout model stepping forward every 3 hours:
  - 19 prognostic state channels (`ATMOS_STATE_CH = 19`) in clean physical anomalies:
      0: mslp_anom_hpa     (MSLP - 1013.25)
      1: t2m_anom_c        (T2m_C - 10.0)
      2: td2m_anom_c       (Td2m_C - 0.0)
      3: u10_ms            (10m zonal wind, m/s)
      4: v10_ms            (10m meridional wind, m/s)
      5: wet_state         (log1p(precip_3h_in * 10.0))
      6: z850_anom_m       (Z850 - z850_bg(lat))
      7: t850_anom_c       (T850_C - 5.0)
      8: td850_anom_c      (Td850_C + 5.0)
      9: u850_ms           (850 hPa zonal wind, m/s)
     10: v850_ms           (850 hPa meridional wind, m/s)
     11: z700_anom_m       (Z700 - z700_bg(lat))
     12: t700_anom_c       (T700_C + 5.0)
     13: td700_anom_c      (Td700_C + 15.0)
     14: u700_ms           (700 hPa zonal wind, m/s)
     15: v700_ms           (700 hPa meridional wind, m/s)
     16: z500_anom_m       (Z500 - z500_bg(lat))
     17: u500_ms           (500 hPa zonal wind, m/s)
     18: v500_ms           (500 hPa meridional wind, m/s)
  - 13 static + F00 tendency context channels (`ATMOS_CTX_CH = 13`):
      0: lat_norm, 1: lon_norm, 2: f_norm, 3: elev_norm, 4: grad_elev_x,
      5: grad_elev_y, 6: dens_surf, 7: dens_raob, 8: d_mslp_3h, 9: d_mslp_6h,
     10: d_t_3h, 11: d_z500_12h, 12: d_z850_12h
  - 12 explicit differentiable physical diagnostic channels inside `step()`:
      geostrophic winds (u_g5, v_g5, u_gs, v_gs), 500 hPa vorticity advection,
      850 hPa thermal advection, 850 hPa Petterssen frontogenesis,
      850 hPa moisture flux convergence, 10m convergence, orographic lift,
      850-700 hPa lapse proxy, and 700 hPa dewpoint depression.
  - Dedicated 1x1 auxiliary heads emitted at every rollout step:
      wet_logit (surface 3h precip >= 0.01 in) and sat700_logit (RH700 >= 85%, 90%).

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs are used anywhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F

GRAV = 9.80665
OMEGA = 7.292115e-5
HPA_TO_Z1000 = 8.43
Z_REF_850 = 1457.0
Z_REF_700 = 3012.0
Z_REF_500 = 5574.0
KT_TO_MS = 0.514444
MPH_TO_MS = 0.44704

# Constant temperature/dewpoint anomaly offsets so Td <= T <=> td_a <= t_a + 10.0.
T2M_OFF = 10.0
TD2M_OFF = 0.0
T850_OFF = 5.0
TD850_OFF = -5.0
T700_OFF = -5.0
TD700_OFF = -15.0

NX = 192
NY = 120
DX_KM = 42.0
DY_KM = 42.0
LON0 = -110.0
LAT0 = 44.0
DT_HOURS = 3.0
DT_SECONDS = DT_HOURS * 3600.0

ATMOS_STATE_CH = 19
ATMOS_CTX_CH = 13
ATMOS_DIAG_CH = 12

STATE_NAMES = (
    "mslp_anom_hpa", "t2m_anom_c", "td2m_anom_c", "u10_ms", "v10_ms", "wet_state",
    "z850_anom_m", "t850_anom_c", "td850_anom_c", "u850_ms", "v850_ms",
    "z700_anom_m", "t700_anom_c", "td700_anom_c", "u700_ms", "v700_ms",
    "z500_anom_m", "u500_ms", "v500_ms",
)

STATE_SCALE = np.array([
    10.0, 12.0, 12.0, 8.0, 8.0, 1.5,
    80.0, 10.0, 12.0, 12.0, 12.0,
    100.0, 10.0, 14.0, 15.0, 15.0,
    120.0, 18.0, 18.0,
], dtype=np.float32)

STEP_LIMIT = np.array([
    12.0, 12.0, 12.0, 14.0, 14.0, 2.5,
    90.0, 10.0, 14.0, 16.0, 16.0,
    105.0, 10.0, 16.0, 18.0, 18.0,
    125.0, 22.0, 22.0,
], dtype=np.float32)


@dataclass(frozen=True)
class NeuralAtmosGrid:
    """Geometry for the 192x120 (~42 km) CONUS + Pacific + Gulf + Arctic grid."""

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

    def background_heights(self, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dlat = np.asarray(lat, dtype=np.float32) - np.float32(self.lat0)
        z850 = (Z_REF_850 - 6.0 * dlat).astype(np.float32)
        z700 = (Z_REF_700 - 11.0 * dlat).astype(np.float32)
        z500 = (Z_REF_500 - 18.0 * dlat).astype(np.float32)
        return z850, z700, z500


def magnus_rh(t_c: Tensor | np.ndarray, td_c: Tensor | np.ndarray):
    """Relative humidity fraction [0, 1] from air and dewpoint temperature (C)."""
    if isinstance(t_c, Tensor):
        tc = t_c.clamp(-80.0, 60.0)
        tdc = torch.minimum(td_c.clamp(-90.0, 60.0), tc)
        num = (17.625 * tdc) / (243.04 + tdc)
        den = (17.625 * tc) / (243.04 + tc)
        return torch.exp((num - den).clamp(-20.0, 0.0))
    tc = np.clip(np.asarray(t_c, dtype=np.float32), -80.0, 60.0)
    tdc = np.minimum(np.clip(np.asarray(td_c, dtype=np.float32), -90.0, 60.0), tc)
    num = (17.625 * tdc) / (243.04 + tdc)
    den = (17.625 * tc) / (243.04 + tc)
    return np.exp(np.clip(num - den, -20.0, 0.0)).astype(np.float32)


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
    """Bilinearly sample (..., NY, NX) at precomputed station coordinates."""
    x0, y0, x1, y1 = cfg["x0"], cfg["y0"], cfg["x1"], cfg["y1"]
    return (
        field[..., y0, x0] * cfg["w00"]
        + field[..., y0, x1] * cfg["w10"]
        + field[..., y1, x0] * cfg["w01"]
        + field[..., y1, x1] * cfg["w11"]
    )


def _load_topography(grid: NeuralAtmosGrid, topo_path: Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample static elevation (normalized / 2000m) and slopes from GeoTIFF via PIL + pyproj."""
    lat, lon = grid.latlon()
    zero = np.zeros((grid.ny, grid.nx), dtype=np.float32)
    if topo_path is None or not topo_path.is_file():
        return zero, zero.copy(), zero.copy()
    try:
        from PIL import Image
        from pyproj import Transformer

        with Image.open(topo_path) as im:
            tie = im.tag_v2.get(33922)
            scale = im.tag_v2.get(33550)
            if not tie or not scale:
                return zero, zero.copy(), zero.copy()
            x_origin, y_origin = float(tie[3]), float(tie[4])
            dx, dy = float(scale[0]), float(scale[1])
            arr = np.asarray(im, dtype=np.float32)
        h, w = arr.shape
        tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
        xx, yy = tf.transform(lon.astype(np.float64), lat.astype(np.float64))
        col = np.rint((xx - x_origin) / dx).astype(np.int64)
        row = np.rint((y_origin - yy) / dy).astype(np.int64)
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        elev = np.zeros((grid.ny, grid.nx), dtype=np.float32)
        raw = arr[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)]
        ok = inside & np.isfinite(raw) & (raw > -200.0) & (raw < 6000.0)
        elev[ok] = np.clip(raw[ok], 0.0, 4500.0)
        elev_norm = elev / 2000.0
        gx = np.gradient(elev_norm, grid.dx_m / 100_000.0, axis=1).astype(np.float32)
        gy = np.gradient(elev_norm, grid.dy_m / 100_000.0, axis=0).astype(np.float32)
        return (
            np.clip(elev_norm, 0.0, 2.5),
            np.clip(gx, -3.0, 3.0),
            np.clip(gy, -3.0, 3.0),
        )
    except Exception:
        return zero, zero.copy(), zero.copy()


def _gaussian_kernel_1d(sigma: float = 0.85, ksize: int = 5) -> np.ndarray:
    c = np.arange(ksize, dtype=np.float32) - 0.5 * (ksize - 1)
    k = np.exp(-0.5 * (c / max(sigma, 1e-3)) ** 2)
    return (k / k.sum()).astype(np.float32)


class NeuralAtmosAnalyzer:
    """Fast vectorized Barnes analyzer (NumPy and Torch/MPS) with zero disk cache."""

    def __init__(
        self,
        surf_lonlat: np.ndarray,
        raob_lonlat: np.ndarray,
        buoy_lonlat: np.ndarray | None = None,
        grid: NeuralAtmosGrid | None = None,
        topo_path: Path | None = None,
    ) -> None:
        self.grid = grid or NeuralAtmosGrid()
        self.n_surf = len(surf_lonlat)
        self.n_raob = len(raob_lonlat)
        self.n_buoy = 0 if buoy_lonlat is None else len(buoy_lonlat)

        all_s = np.concatenate((surf_lonlat, buoy_lonlat), axis=0) if self.n_buoy else surf_lonlat
        sc, sr = self.grid.project(all_s[:, 0], all_s[:, 1])
        rc, rr = self.grid.project(raob_lonlat[:, 0], raob_lonlat[:, 1])

        # Radii scaled to 42 km grid (~2x finer than NeuralQG's 80 km grid)
        self.s_idx, self.s_w = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=4.2, k=16)
        self.s_idx_b, self.s_w_b = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=11.0, k=20)
        self.r_idx, self.r_w = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=8.5, k=10)
        self.r_idx_b, self.r_w_b = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=19.0, k=14)

        surf_c, surf_r = self.grid.project(surf_lonlat[:, 0], surf_lonlat[:, 1])
        self.surf_sample = _bilinear(surf_c, surf_r, self.grid.ny, self.grid.nx)
        self.raob_sample = _bilinear(rc, rr, self.grid.ny, self.grid.nx)

        lat, lon = self.grid.latlon()
        self.lat = lat
        self.lon = lon
        self.z850_bg, self.z700_bg, self.z500_bg = self.grid.background_heights(lat)
        self.lat_norm = ((lat - self.grid.lat0) / 15.0).astype(np.float32)
        self.lon_norm = ((lon - self.grid.lon0) / 30.0).astype(np.float32)
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.f_norm = ((f_lat - 1.0e-4) / 3.0e-5).astype(np.float32)
        self.elev_norm, self.grad_elev_x, self.grad_elev_y = _load_topography(self.grid, topo_path)
        self.dens_surf = np.clip(self.s_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 6.0, 0.0, 1.0).astype(np.float32)
        self.dens_raob = np.clip(self.r_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 3.0, 0.0, 1.0).astype(np.float32)
        self._gk1d = _gaussian_kernel_1d(sigma=0.90, ksize=5)
        self._torch_cache: dict[str, dict[str, Tensor]] = {}

    def make_extra_sample(self, lonlat: np.ndarray) -> dict[str, np.ndarray]:
        c, r = self.grid.project(lonlat[:, 0], lonlat[:, 1])
        return _bilinear(c, r, self.grid.ny, self.grid.nx)

    def _device_tables(self, device: torch.device) -> dict[str, Tensor]:
        key = str(device)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        k1 = torch.from_numpy(self._gk1d).to(device=device, dtype=torch.float32)
        static_ctx = np.stack((
            self.lat_norm, self.lon_norm, self.f_norm,
            self.elev_norm, self.grad_elev_x, self.grad_elev_y,
            self.dens_surf, self.dens_raob,
        ), axis=0)
        tables = {
            "s_idx": torch.from_numpy(self.s_idx).to(device=device, dtype=torch.long),
            "s_w": torch.from_numpy(self.s_w).to(device=device, dtype=torch.float32),
            "s_idx_b": torch.from_numpy(self.s_idx_b).to(device=device, dtype=torch.long),
            "s_w_b": torch.from_numpy(self.s_w_b).to(device=device, dtype=torch.float32),
            "r_idx": torch.from_numpy(self.r_idx).to(device=device, dtype=torch.long),
            "r_w": torch.from_numpy(self.r_w).to(device=device, dtype=torch.float32),
            "r_idx_b": torch.from_numpy(self.r_idx_b).to(device=device, dtype=torch.long),
            "r_w_b": torch.from_numpy(self.r_w_b).to(device=device, dtype=torch.float32),
            "static_ctx": torch.from_numpy(static_ctx).to(device=device, dtype=torch.float32),
            "z850_bg": torch.from_numpy(self.z850_bg).to(device=device, dtype=torch.float32),
            "z700_bg": torch.from_numpy(self.z700_bg).to(device=device, dtype=torch.float32),
            "z500_bg": torch.from_numpy(self.z500_bg).to(device=device, dtype=torch.float32),
            "kh": k1.view(1, 1, 1, -1),
            "kv": k1.view(1, 1, -1, 1),
        }
        self._torch_cache[key] = tables
        return tables

    def _interp_smooth_torch(
        self,
        vals: Tensor,
        idx: Tensor,
        w: Tensor,
        idx_b: Tensor,
        w_b: Tensor,
        default: float | Tensor,
        kh: Tensor,
        kv: Tensor,
    ) -> Tensor:
        """Vectorized two-scale Barnes interpolation + separable Gaussian smoothing."""
        bsz = vals.shape[0]
        ny, nx = self.grid.ny, self.grid.nx
        # Fine scale
        v = vals[:, idx]  # (B, NY*NX, K)
        ok = torch.isfinite(v)
        ww = torch.where(ok, w.unsqueeze(0), torch.zeros((), device=vals.device, dtype=vals.dtype))
        ws = ww.sum(dim=-1)
        num = (torch.where(ok, v, torch.zeros((), device=vals.device, dtype=vals.dtype)) * ww).sum(dim=-1)
        # Broad scale
        vb = vals[:, idx_b]
        okb = torch.isfinite(vb)
        wwb = torch.where(okb, w_b.unsqueeze(0), torch.zeros((), device=vals.device, dtype=vals.dtype))
        wsb = wwb.sum(dim=-1)
        numb = (torch.where(okb, vb, torch.zeros((), device=vals.device, dtype=vals.dtype)) * wwb).sum(dim=-1)

        if isinstance(default, Tensor):
            def_flat = default.reshape(1, ny * nx)
        else:
            def_flat = torch.full((1, ny * nx), float(default), device=vals.device, dtype=vals.dtype)

        broad = torch.where(wsb > 1e-4, numb / wsb.clamp_min(1e-4), def_flat)
        ab = (wsb / 0.25).clamp(0.0, 1.0)
        bg = ab * broad + (1.0 - ab) * def_flat
        af = (ws / 0.35).clamp(0.0, 1.0)
        fine = torch.where(ws > 1e-4, num / ws.clamp_min(1e-4), bg)
        field = (af * fine + (1.0 - af) * bg).reshape(bsz, 1, ny, nx)

        pad = kh.shape[-1] // 2
        field = F.conv2d(F.pad(field, (pad, pad, 0, 0), mode="replicate"), kh)
        field = F.conv2d(F.pad(field, (0, 0, pad, pad), mode="replicate"), kv)
        return field.squeeze(1)

    @torch.no_grad()
    def build_inputs_torch(
        self,
        *,
        surf_mslp: Tensor,
        surf_mslp_m3: Tensor,
        surf_mslp_m6: Tensor,
        surf_t_f: Tensor,
        surf_t_m3_f: Tensor,
        surf_td_f: Tensor,
        surf_u_ms: Tensor,
        surf_v_ms: Tensor,
        surf_wet3h: Tensor,
        raob_z850: Tensor,
        raob_z850_m12: Tensor,
        raob_t850_c: Tensor,
        raob_td850_c: Tensor,
        raob_u850_kt: Tensor,
        raob_v850_kt: Tensor,
        raob_z700: Tensor,
        raob_z700_m12: Tensor,
        raob_t700_c: Tensor,
        raob_td700_c: Tensor,
        raob_u700_kt: Tensor,
        raob_v700_kt: Tensor,
        raob_z500: Tensor,
        raob_z500_m12: Tensor,
        raob_u500_kt: Tensor,
        raob_v500_kt: Tensor,
        buoy_mslp: Tensor | None = None,
        buoy_mslp_m3: Tensor | None = None,
        buoy_mslp_m6: Tensor | None = None,
        buoy_t_c: Tensor | None = None,
        buoy_td_c: Tensor | None = None,
        buoy_u_ms: Tensor | None = None,
        buoy_v_ms: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Build (state0 [B, 19, NY, NX], ctx [B, 13, NY, NX]) directly on CPU or MPS."""
        dev = surf_mslp.device
        tb = self._device_tables(dev)
        bsz = surf_mslp.shape[0]
        nan_v = float("nan")
        s_idx, s_w, s_idx_b, s_w_b = tb["s_idx"], tb["s_w"], tb["s_idx_b"], tb["s_w_b"]
        r_idx, r_w, r_idx_b, r_w_b = tb["r_idx"], tb["r_w"], tb["r_idx_b"], tb["r_w_b"]
        kh, kv = tb["kh"], tb["kv"]

        def _clean(a: Tensor, lo: float, hi: float) -> Tensor:
            return torch.where((a >= lo) & (a <= hi), a, torch.full_like(a, nan_v))

        def _cat_s(s_arr: Tensor, b_arr: Tensor | None) -> Tensor:
            if self.n_buoy:
                pad = (
                    torch.full((bsz, self.n_buoy), nan_v, device=dev, dtype=torch.float32)
                    if b_arr is None
                    else b_arr.to(device=dev, dtype=torch.float32)
                )
                return torch.cat((s_arr.to(device=dev, dtype=torch.float32), pad), dim=1)
            return s_arr.to(device=dev, dtype=torch.float32)

        def _si(v: Tensor, default: float) -> Tensor:
            return self._interp_smooth_torch(v, s_idx, s_w, s_idx_b, s_w_b, default, kh, kv)

        def _ri(v: Tensor, default: float | Tensor) -> Tensor:
            return self._interp_smooth_torch(v, r_idx, r_w, r_idx_b, r_w_b, default, kh, kv)

        p0 = _clean(_cat_s(surf_mslp, buoy_mslp), 920.0, 1065.0)
        pm3 = _clean(_cat_s(surf_mslp_m3, buoy_mslp_m3), 920.0, 1065.0)
        pm6 = _clean(_cat_s(surf_mslp_m6, buoy_mslp_m6), 920.0, 1065.0)
        bt_f = None if buoy_t_c is None else buoy_t_c * 1.8 + 32.0
        btd_f = None if buoy_td_c is None else buoy_td_c * 1.8 + 32.0
        t0_c = (_clean(_cat_s(surf_t_f, bt_f), -70.0, 135.0) - 32.0) * (5.0 / 9.0)
        td0_c = (_clean(_cat_s(surf_td_f, btd_f), -80.0, 100.0) - 32.0) * (5.0 / 9.0)
        t0_s_c = (_clean(surf_t_f, -70.0, 135.0) - 32.0) * (5.0 / 9.0)
        tm3_s_c = (_clean(surf_t_m3_f, -70.0, 135.0) - 32.0) * (5.0 / 9.0)
        u10 = _clean(_cat_s(surf_u_ms, buoy_u_ms), -55.0, 55.0)
        v10 = _clean(_cat_s(surf_v_ms, buoy_v_ms), -55.0, 55.0)
        wet0 = _clean(_cat_s(surf_wet3h, None), 0.0, 6.0)

        mslp_g = _si(p0, 1013.25) - 1013.25
        dp3_g = _si(_clean(p0 - pm3, -25.0, 25.0), 0.0)
        dp6_g = _si(_clean(p0 - pm6, -40.0, 40.0), 0.0)
        t2_g = _si(t0_c, T2M_OFF) - T2M_OFF
        td2_g = torch.minimum(_si(td0_c, TD2M_OFF) - TD2M_OFF, t2_g + (T2M_OFF - TD2M_OFF))
        dt3_g = _si(_cat_s(_clean(t0_s_c - tm3_s_c, -20.0, 20.0), None), 0.0)
        u10_g = _si(u10, 0.0)
        v10_g = _si(v10, 0.0)
        wet_g = _si(wet0, 0.0).clamp(0.0, 4.5)

        def _fill_prev(cur: Tensor, prv: Tensor, lo: float, hi: float) -> Tensor:
            c = _clean(cur, lo, hi)
            p = _clean(prv, lo, hi)
            return torch.where(torch.isfinite(c), c, p)

        z8 = _fill_prev(raob_z850, raob_z850_m12, 900.0, 1850.0)
        z7 = _fill_prev(raob_z700, raob_z700_m12, 2400.0, 3450.0)
        z5 = _fill_prev(raob_z500, raob_z500_m12, 4600.0, 6150.0)
        dz8_g = _ri(_clean(raob_z850 - raob_z850_m12, -250.0, 250.0), 0.0)
        dz5_g = _ri(_clean(raob_z500 - raob_z500_m12, -400.0, 400.0), 0.0)

        z8_g = _ri(z8, tb["z850_bg"]) - tb["z850_bg"].unsqueeze(0)
        t8_g = _ri(_clean(raob_t850_c, -45.0, 45.0), T850_OFF) - T850_OFF
        td8_g = torch.minimum(_ri(_clean(raob_td850_c, -65.0, 35.0), TD850_OFF) - TD850_OFF, t8_g + (T850_OFF - TD850_OFF))
        u8_g = _ri(_clean(raob_u850_kt * KT_TO_MS, -70.0, 70.0), 4.0)
        v8_g = _ri(_clean(raob_v850_kt * KT_TO_MS, -70.0, 70.0), 0.0)

        z7_g = _ri(z7, tb["z700_bg"]) - tb["z700_bg"].unsqueeze(0)
        t7_g = _ri(_clean(raob_t700_c, -50.0, 35.0), T700_OFF) - T700_OFF
        td7_g = torch.minimum(_ri(_clean(raob_td700_c, -75.0, 25.0), TD700_OFF) - TD700_OFF, t7_g + (T700_OFF - TD700_OFF))
        u7_g = _ri(_clean(raob_u700_kt * KT_TO_MS, -80.0, 80.0), 8.0)
        v7_g = _ri(_clean(raob_v700_kt * KT_TO_MS, -80.0, 80.0), 0.0)

        z5_g = _ri(z5, tb["z500_bg"]) - tb["z500_bg"].unsqueeze(0)
        u5_g = _ri(_clean(raob_u500_kt * KT_TO_MS, -90.0, 90.0), 12.0)
        v5_g = _ri(_clean(raob_v500_kt * KT_TO_MS, -90.0, 90.0), 0.0)

        state0 = torch.stack((
            mslp_g, t2_g, td2_g, u10_g, v10_g, wet_g,
            z8_g, t8_g, td8_g, u8_g, v8_g,
            z7_g, t7_g, td7_g, u7_g, v7_g,
            z5_g, u5_g, v5_g,
        ), dim=1)
        st = tb["static_ctx"].unsqueeze(0).expand(bsz, -1, -1, -1)
        dyn_ctx = torch.stack((
            (dp3_g / 5.0).clamp(-5.0, 5.0),
            (dp6_g / 8.0).clamp(-5.0, 5.0),
            (dt3_g / 5.0).clamp(-5.0, 5.0),
            (dz5_g / 60.0).clamp(-5.0, 5.0),
            (dz8_g / 40.0).clamp(-5.0, 5.0),
        ), dim=1)
        ctx = torch.cat((st, dyn_ctx), dim=1)
        return state0, ctx

    def build_inputs(self, **kwargs: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """NumPy convenience wrapper matching `build_inputs_torch` bit-for-bit on CPU."""
        t_kwargs = {
            k: None if v is None else torch.from_numpy(np.asarray(v, dtype=np.float32))
            for k, v in kwargs.items()
        }
        s0, ctx = self.build_inputs_torch(**t_kwargs)
        return s0.numpy(), ctx.numpy()


class _DSFiLMResBlock(nn.Module):
    """Depthwise-separable residual 3x3 conv block with FiLM clock/lead modulation."""

    def __init__(self, ch: int, cond_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n1 = nn.GroupNorm(8, ch)
        self.dw1 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, padding_mode="replicate", bias=False)
        self.pw1 = nn.Conv2d(ch, ch, 1, bias=False)
        self.n2 = nn.GroupNorm(8, ch)
        self.dw2 = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, padding_mode="replicate", bias=False)
        self.pw2 = nn.Conv2d(ch, ch, 1, bias=False)
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h = self.pw1(self.dw1(F.silu(self.n1(x))))
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g[:, :, None, None]) + b[:, :, None, None]
        h = self.drop(h)
        h = self.pw2(self.dw2(F.silu(self.n2(h))))
        return x + h


class NeuralAtmosCore(nn.Module):
    """Differentiable 3-layer semi-Lagrangian physics-guided 3D atmospheric model."""

    def __init__(
        self,
        grid: NeuralAtmosGrid | None = None,
        widths: tuple[int, int, int] = (48, 80, 128),
        cond_dim: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.grid = grid or NeuralAtmosGrid()
        self.widths = widths
        c1, c2, c3 = widths

        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32))[None, None])
        self.register_buffer("scale", torch.from_numpy(STATE_SCALE)[None, :, None, None])
        self.register_buffer("limit", torch.from_numpy(STEP_LIMIT)[None, :, None, None])

        gx = torch.linspace(-1.0, 1.0, self.grid.nx)
        gy = torch.linspace(-1.0, 1.0, self.grid.ny)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("base_grid", torch.stack((xx, yy), dim=-1)[None])

        # Bounded layer advection efficiencies (init ~0.65) and soft hydrostatic coupling
        self._adv_500_raw = nn.Parameter(torch.tensor(0.2))
        self._adv_700_raw = nn.Parameter(torch.tensor(0.2))
        self._adv_low_raw = nn.Parameter(torch.tensor(0.1))
        self._hydro_raw = nn.Parameter(torch.tensor(-1.1))

        self.cond_mlp = nn.Sequential(
            nn.Linear(5, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        in_ch = ATMOS_STATE_CH * 2 + ATMOS_DIAG_CH + ATMOS_CTX_CH
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, padding_mode="replicate")
        self.e1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode="replicate")
        self.e2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, padding_mode="replicate")
        self.mid1 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)
        self.mid2 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)

        self.u2_proj = nn.Conv2d(c3 + c2, c2, 1)
        self.u2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.u1_proj = nn.Conv2d(c2 + c1, c1, 1)
        self.u1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, ATMOS_STATE_CH, 1)
        # Strictly zero-init final tendency head -> pure 3-layer advection at step 0!
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        # Auxiliary diagnostic heads (zero extra rollout cost)
        self.wet_logit_head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.wet_logit_head.weight)
        nn.init.constant_(self.wet_logit_head.bias, -2.2)

        self.sat700_logit_head = nn.Conv2d(c1, 2, 1)
        nn.init.zeros_(self.sat700_logit_head.weight)
        with torch.no_grad():
            self.sat700_logit_head.bias.copy_(torch.tensor([-1.7, -2.2]))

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
        dx_norm = (u_ms * DT_SECONDS) / ((self.grid.nx - 1) * self.grid.dx_m) * 2.0
        dy_norm = (v_ms * DT_SECONDS) / ((self.grid.ny - 1) * self.grid.dy_m) * 2.0
        back = torch.stack((
            self.base_grid[..., 0] - dx_norm.squeeze(1),
            self.base_grid[..., 1] - dy_norm.squeeze(1),
        ), dim=-1).clamp(-1.0, 1.0)
        return F.grid_sample(field, back, mode="bilinear", padding_mode="border", align_corners=True)

    def _physics_diagnostics(self, state: Tensor, ctx: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mslp_a = state[:, 0:1]
        u10, v10 = state[:, 3:4], state[:, 4:5]
        t8_a, td8_a, u8, v8 = state[:, 7:8], state[:, 8:9], state[:, 9:10], state[:, 10:11]
        t7_a, td7_a, u7, v7 = state[:, 12:13], state[:, 13:14], state[:, 14:15], state[:, 15:16]
        z5_a, u5, v5 = state[:, 16:17], state[:, 17:18], state[:, 18:19]

        # Geostrophic winds (smooth tanh bounds prevent 20-step BPTT blow-up)
        dz5_dx, dz5_dy = self._grad(z5_a)
        dp_dx, dp_dy = self._grad(mslp_a)
        inv_f = GRAV / self.f_field
        u_g5 = 65.0 * torch.tanh((-inv_f * dz5_dy) / 65.0)
        v_g5 = 65.0 * torch.tanh((inv_f * dz5_dx) / 65.0)
        u_gs = 45.0 * torch.tanh((-inv_f * HPA_TO_Z1000 * dp_dy) / 45.0)
        v_gs = 45.0 * torch.tanh((inv_f * HPA_TO_Z1000 * dp_dx) / 45.0)

        u_500 = 0.5 * u5 + 0.5 * u_g5
        v_500 = 0.5 * v5 + 0.5 * v_g5
        u_700 = 0.7 * u7 + 0.3 * u_g5
        v_700 = 0.7 * v7 + 0.3 * v_g5
        u_low = 0.55 * u8 + 0.45 * u_gs
        v_low = 0.55 * v8 + 0.45 * v_gs

        # Higher-order finite-difference forcing diagnostics fed as smooth [-1, 1]
        # physics features (detached so 2nd-order stencils cannot explode 20-step BPTT)
        with torch.no_grad():
            u5d, v5d = u_500.detach(), v_500.detach()
            u7d, v7d = u_700.detach(), v_700.detach()
            u8d, v8d = u8.detach(), v8.detach()
            t8d, td8d = t8_a.detach(), td8_a.detach()
            t7d, td7d = t7_a.detach(), td7_a.detach()
            u10d, v10d = u10.detach(), v10.detach()

            # 500 hPa relative vorticity advection
            du5_dx, du5_dy = self._grad(u5d)
            dv5_dx, dv5_dy = self._grad(v5d)
            vort5 = 5e-4 * torch.tanh((dv5_dx - du5_dy) / 5e-4)
            dvor_dx, dvor_dy = self._grad(vort5)
            vort_adv = torch.tanh((-(u5d * dvor_dx + v5d * dvor_dy)) / 2e-9)

            # 850 hPa thermal advection & Petterssen frontogenesis (1K/100km reg)
            dt8_dx, dt8_dy = self._grad(t8d)
            t_adv_850 = torch.tanh((-(u7d * dt8_dx + v7d * dt8_dy)) / 2e-3)
            du8_dx, du8_dy = self._grad(u8d)
            dv8_dx, dv8_dy = self._grad(v8d)
            grad_t_mag = torch.sqrt(dt8_dx * dt8_dx + dt8_dy * dt8_dy + 1e-10)
            fronto_num = -(
                dt8_dx * dt8_dx * du8_dx
                + dt8_dy * dt8_dy * dv8_dy
                + dt8_dx * dt8_dy * (du8_dy + dv8_dx)
            )
            fronto_850 = torch.tanh((fronto_num / grad_t_mag) / 2e-9)

            # 850 hPa moisture flux convergence: -div(q_850 * V_850)
            td8_c = (td8d + TD850_OFF).clamp(-65.0, 35.0)
            es = 6.112 * torch.exp((17.67 * td8_c) / (td8_c + 243.5))
            q850 = (0.622 * es / (850.0 - 0.378 * es)).clamp(0.0, 0.03)
            dqu_dx, _ = self._grad(q850 * u8d)
            _, dqv_dy = self._grad(q850 * v8d)
            mfc_850 = torch.tanh((-(dqu_dx + dqv_dy)) / 1e-6)

            # 10m wind convergence & orographic lift
            du10_dx, _ = self._grad(u10d)
            _, dv10_dy = self._grad(v10d)
            div_10 = torch.tanh((-(du10_dx + dv10_dy)) / 1.5e-4)
            orog_lift = torch.tanh((u10d * ctx[:, 4:5] + v10d * ctx[:, 5:6]) / 5.0)

            # Vertical stability proxy & 700 hPa dewpoint depression
            lapse_850_700 = ((t8d + T850_OFF) - (t7d + T700_OFF)).clamp(-10.0, 25.0) / 10.0
            dd_700 = (((t7d + T700_OFF) - (td7d + TD700_OFF)).clamp(0.0, 45.0)) / 15.0

            diag = torch.cat((
                u_g5.detach() / 20.0, v_g5.detach() / 20.0, u_gs.detach() / 15.0, v_gs.detach() / 15.0,
                vort_adv, t_adv_850, fronto_850, mfc_850,
                div_10, orog_lift, lapse_850_700, dd_700,
            ), dim=1)
        return diag, u_500, v_500, u_700, v_700, u_low, v_low

    def step(
        self,
        state: Tensor,
        ctx: Tensor,
        valid_hour: Tensor,
        lead_hours: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Advance state (B, 19, NY, NX) by +3 hours, returning (next_state, wet_logit, sat700_logit)."""
        diag, u_500, v_500, u_700, v_700, u_low, v_low = self._physics_diagnostics(state, ctx)

        # 3-layer semi-Lagrangian backward advection (detach steering wind so
        # 20-step BPTT cannot chain spatial height-gradient Jacobians; learnable
        # advection efficiency scalars c5/c7/cl remain fully differentiable).
        c5 = 1.2 * torch.sigmoid(self._adv_500_raw)
        c7 = 1.2 * torch.sigmoid(self._adv_700_raw)
        cl = 1.2 * torch.sigmoid(self._adv_low_raw)
        adv_low = self._advect(state[:, :11], cl * u_low.detach(), cl * v_low.detach())
        adv_700 = self._advect(state[:, 11:16], c7 * u_700.detach(), c7 * v_700.detach())
        adv_500 = self._advect(state[:, 16:19], c5 * u_500.detach(), c5 * v_500.detach())
        state_adv = torch.cat((adv_low, adv_700, adv_500), dim=1)

        # Clock + lead FiLM conditioning
        hr = (valid_hour.float() % 24.0) * (2.0 * math.pi / 24.0)
        doy = (valid_hour.float() / 24.0) * (2.0 * math.pi / 365.2425)
        lead_f = torch.full_like(hr, float(lead_hours) / 60.0)
        cond = self.cond_mlp(torch.stack((torch.sin(hr), torch.cos(hr), torch.sin(doy), torch.cos(doy), lead_f), dim=1))

        x = torch.cat((state_adv / self.scale, state / self.scale, diag, ctx), dim=1)
        h1 = self.e1(F.silu(self.stem(x)), cond)
        h2 = self.e2(self.d1(h1), cond)
        hm = self.mid2(self.mid1(self.d2(h2), cond), cond)

        u2 = F.interpolate(hm, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.u2(self.u2_proj(torch.cat((u2, h2), dim=1)), cond)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.u1(self.u1_proj(torch.cat((u1, h1), dim=1)), cond)

        feat = F.silu(self.head_norm(u1))
        delta = torch.tanh(self.head(feat)) * self.limit
        nxt = state_adv + delta

        # Soft thermodynamic Td <= T constraints (smoothly preserves gradients)
        td2 = torch.minimum(nxt[:, 2:3], nxt[:, 1:2] + (T2M_OFF - TD2M_OFF))
        td8 = torch.minimum(nxt[:, 8:9], nxt[:, 7:8] + (T850_OFF - TD850_OFF))
        td7 = torch.minimum(nxt[:, 13:14], nxt[:, 12:13] + (T700_OFF - TD700_OFF))
        wet = nxt[:, 5:6].clamp(0.0, 4.5)

        # Soft hydrostatic reconciliation on Z500 anomaly vs MSLP + lower heights
        w_h = 0.25 * torch.sigmoid(self._hydro_raw)
        z_est_500 = (nxt[:, 11:12] + (nxt[:, 11:12] - nxt[:, 6:7]) * 1.45)
        z5_new = (1.0 - w_h) * nxt[:, 16:17] + w_h * (0.5 * z_est_500 + 0.5 * (HPA_TO_Z1000 * nxt[:, 0:1] + nxt[:, 16:17]))

        nxt = torch.cat((
            nxt[:, 0:2], td2, nxt[:, 3:5], wet,
            nxt[:, 6:8], td8, nxt[:, 9:13], td7, nxt[:, 14:16], z5_new, nxt[:, 17:19],
        ), dim=1)

        wet_logit = self.wet_logit_head(feat)
        sat700_logit = self.sat700_logit_head(feat)
        return nxt, wet_logit, sat700_logit

    def forward(
        self,
        state0: Tensor,
        ctx: Tensor,
        issue_hour: Tensor,
        leads: Sequence[int] | np.ndarray,
        return_aux: bool = False,
    ):
        lead_list = [int(h) for h in leads]
        max_h = max(lead_list)
        if any(h % 3 != 0 or h < 0 for h in lead_list):
            raise ValueError(f"NeuralAtmosCore leads must be non-negative multiples of 3: {lead_list}")
        snaps: dict[int, Tensor] = {0: state0}
        wet_snaps: dict[int, Tensor] = {0: torch.zeros_like(state0[:, 0:1])}
        sat_snaps: dict[int, Tensor] = {0: torch.zeros_like(state0[:, 0:2])}
        curr = state0
        for h in range(3, max_h + 1, 3):
            curr, wl, sl = self.step(curr, ctx, issue_hour + h, float(h))
            snaps[h] = curr
            if return_aux:
                wet_snaps[h] = wl
                sat_snaps[h] = sl
        out = torch.stack([snaps[h] for h in lead_list], dim=1)
        if not return_aux:
            return out
        return out, {
            "wet_logit": torch.stack([wet_snaps[h] for h in lead_list], dim=1),
            "sat700_logit": torch.stack([sat_snaps[h] for h in lead_list], dim=1),
        }
