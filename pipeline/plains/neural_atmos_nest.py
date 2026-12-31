"""Wave 3 Track 3A: 10.5 km nested CONUS child core (`NeuralAtmosNestCore`).

Coupled one-way mesoscale refinement inside frozen 21 km `NeuralAtmos-v3`:
  - Child grid: `448 x 256` at `10.5 km` (`dx = dy = 10,500 m`, centered at `(-96.0, 38.5)`),
    spanning CONUS + Pacific/Gulf/Atlantic nearshore (`~26.4N–50.6N, -125.5W to -66.5W`).
  - Prognostic residual state (`NEST_STATE_CH = 16`): exact lower-troposphere channels
    `0:16` of `NeuralAtmosV3Core` (surface 6 + 925 hPa 5 + 850 hPa 5), evolved as a
    boundary-sponged mesoscale residual `s_t = o_t[:16] + delta_t` on top of the
    projected 21 km outer trajectory `o_t`.
  - High-resolution 10.5 km topography (`elev_norm`, `gx`, `gy`, `roughness`, `land_mask`)
    from `topography.tif` + sharper 25 km (`sigma = 2.4` cells) Barnes surface innovation.
  - Zero-initialized final conv on `d_delta` so at step 0 with `delta_0 = 0`, the child
    reproduces `NeuralAtmos-v3` identically before learning 10.5 km mesoscale physics.
  - Dual-rate continuous stepping: `1h` (`F00–F18`) + `3h` (`F18–F60`).
  - `extract_nest_physics(...)` produces 14 mesoscale channels at 10.5 km for downstream
    Wave 3 specialists.

100% observation-only. Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from .neural_atmos import (
    OMEGA,
    T2M_OFF,
    T850_OFF,
    TD2M_OFF,
    TD850_OFF,
    _DSFiLMResBlock,
    _barnes,
    _bilinear,
    _gaussian_kernel_1d,
)
from .neural_atmos_v2 import (
    LAT0_V2,
    NeuralAtmosV2Grid,
    STATE_V2_SCALE,
    STEP_V2_LIMIT,
    T925_OFF,
    TD925_OFF,
    Z_REF_700,
    Z_REF_850,
    Z_REF_925,
)

NEST_VERSION = "neural-atmos-v4-nest-10.5km-conus"

NX_NEST = 448
NY_NEST = 256
DX_KM_NEST = 10.5
DY_KM_NEST = 10.5
LON0_NEST = -96.0
LAT0_NEST = 38.5
SPONGE_CELLS = 12

NEST_STATE_CH = 16  # Surface(6) + 925 hPa(5) + 850 hPa(5)
NEST_STATIC_CH = 14  # topo(5) + lat,lon,f(3) + dens_sfc(1) + dp3,dp6,dt3(3) + delta_sfc_mask(1) + land_edge(1)
NEST_SENSOR_CH = 16  # projected GOES(7) + F00 NEXRAD(2) + ATMS(7)
NEST_DIAG_CH = 18  # mesoscale diags(12) + outer synoptic tendency(6)
NEST_PHYS_CH = 14

NEST_SCALE = STATE_V2_SCALE[:NEST_STATE_CH].copy()
NEST_LIMIT = (0.55 * STEP_V2_LIMIT[:NEST_STATE_CH]).astype(np.float32)
NEST_MAX_DELTA = np.array([
    8.0, 9.0, 9.0, 9.0, 9.0, 2.5,      # sfc (6)
    45.0, 7.0, 9.0, 8.0, 8.0,          # 925 (5)
    55.0, 7.0, 9.0, 9.0, 9.0,          # 850 (5)
], dtype=np.float32)


@dataclass(frozen=True)
class NeuralAtmosNestGrid:
    """Geometry for the 448x256 (10.5 km) nested CONUS + nearshore child grid."""

    nx: int = NX_NEST
    ny: int = NY_NEST
    dx_m: float = DX_KM_NEST * 1000.0
    dy_m: float = DY_KM_NEST * 1000.0
    lon0: float = LON0_NEST
    lat0: float = LAT0_NEST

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
        """Exact match to `NeuralAtmosV2Grid.background_heights` (using `LAT0_V2=44.0`)."""
        dlat = np.asarray(lat, dtype=np.float32) - np.float32(LAT0_V2)
        z925 = (Z_REF_925 - 4.0 * dlat).astype(np.float32)
        z850 = (Z_REF_850 - 6.0 * dlat).astype(np.float32)
        z700 = (Z_REF_700 - 11.0 * dlat).astype(np.float32)
        return z925, z850, z700

    def outer_sample_grid(self, outer_grid: NeuralAtmosV2Grid) -> np.ndarray:
        """Return `(ny, nx, 2)` normalized `[-1, 1]` coordinates for `F.grid_sample(..., align_corners=True)`."""
        lat, lon = self.latlon()
        col, row = outer_grid.project(lon, lat)
        gx = 2.0 * col / float(outer_grid.nx - 1) - 1.0
        gy = 2.0 * row / float(outer_grid.ny - 1) - 1.0
        return np.stack((gx, gy), axis=-1).astype(np.float32)


def make_sponge_mask(ny: int = NY_NEST, nx: int = NX_NEST, width: int = SPONGE_CELLS) -> np.ndarray:
    """Smooth cosine lateral boundary sponge mask `(ny, nx)`: 1.0 on edges, 0.0 inside."""
    yi = np.arange(ny, dtype=np.float32)
    xi = np.arange(nx, dtype=np.float32)
    dy = np.minimum(yi, float(ny - 1) - yi)
    dx = np.minimum(xi, float(nx - 1) - xi)
    d_edge = np.minimum(dy[:, None], dx[None, :])
    t = np.clip(d_edge / max(float(width), 1.0), 0.0, 1.0)
    mask = 0.5 * (1.0 + np.cos(np.pi * t))
    return mask.astype(np.float32)


def load_nest_topography(
    grid: NeuralAtmosNestGrid,
    topo_path: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample 10.5 km terrain from `topography.tif`: `(elev_norm, gx, gy, roughness, land_mask)`."""
    lat, lon = grid.latlon()
    zero = np.zeros((grid.ny, grid.nx), dtype=np.float32)
    if topo_path is None or not topo_path.is_file():
        return zero, zero.copy(), zero.copy(), zero.copy(), zero.copy()
    try:
        from PIL import Image
        from pyproj import Transformer

        with Image.open(topo_path) as im:
            tie = im.tag_v2.get(33922)
            scale = im.tag_v2.get(33550)
            if not tie or not scale:
                return zero, zero.copy(), zero.copy(), zero.copy(), zero.copy()
            x_origin, y_origin = float(tie[3]), float(tie[4])
            dx, dy = float(scale[0]), float(scale[1])
            arr = np.asarray(im, dtype=np.float32)

        h, w = arr.shape
        tf = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
        xx, yy = tf.transform(lon.astype(np.float64), lat.astype(np.float64))
        col_f = (xx - x_origin) / dx
        row_f = (y_origin - yy) / dy
        col = np.rint(col_f).astype(np.int64)
        row = np.rint(row_f).astype(np.int64)
        inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)

        raw = arr[np.clip(row, 0, h - 1), np.clip(col, 0, w - 1)]
        finite_in = inside & np.isfinite(raw) & (raw > -200.0) & (raw < 6000.0)
        elev = np.zeros((grid.ny, grid.nx), dtype=np.float32)
        elev[finite_in] = np.clip(raw[finite_in], 0.0, 4500.0)
        land_mask = (finite_in & (raw > 0.5)).astype(np.float32)

        # Subgrid roughness from a 3x3 stencil spanning ~10.5 km around each cell
        step_c = max(1, int(round(0.35 * grid.dx_m / max(abs(dx), 1.0))))
        step_r = max(1, int(round(0.35 * grid.dy_m / max(abs(dy), 1.0))))
        samples = []
        valid_cnt = np.zeros((grid.ny, grid.nx), dtype=np.float32)
        sum_e = np.zeros((grid.ny, grid.nx), dtype=np.float32)
        sum_e2 = np.zeros((grid.ny, grid.nx), dtype=np.float32)
        for dr in (-step_r, 0, step_r):
            for dc in (-step_c, 0, step_c):
                rr = row + dr
                cc = col + dc
                ok_s = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
                val = arr[np.clip(rr, 0, h - 1), np.clip(cc, 0, w - 1)]
                ok_v = ok_s & np.isfinite(val) & (val > -200.0) & (val < 6000.0)
                vv = np.where(ok_v, np.clip(val, 0.0, 4500.0), 0.0).astype(np.float32)
                m = ok_v.astype(np.float32)
                sum_e += vv
                sum_e2 += vv * vv
                valid_cnt += m
        mean_e = np.where(valid_cnt > 0.0, sum_e / np.maximum(valid_cnt, 1.0), 0.0)
        var_e = np.where(valid_cnt > 1.0, np.maximum(sum_e2 / np.maximum(valid_cnt, 1.0) - mean_e * mean_e, 0.0), 0.0)
        roughness = np.clip(np.sqrt(var_e) / 500.0, 0.0, 2.5).astype(np.float32)

        elev_norm = np.clip(elev / 2000.0, 0.0, 2.5).astype(np.float32)
        gx = np.clip(np.gradient(elev_norm, grid.dx_m / 100_000.0, axis=1), -4.0, 4.0).astype(np.float32)
        gy = np.clip(np.gradient(elev_norm, grid.dy_m / 100_000.0, axis=0), -4.0, 4.0).astype(np.float32)
        return elev_norm, gx, gy, roughness, land_mask
    except Exception:
        return zero, zero.copy(), zero.copy(), zero.copy(), zero.copy()


class NeuralAtmosNestAnalyzer:
    """Fast vectorized 10.5 km mesoscale surface innovation analyzer."""

    def __init__(
        self,
        surf_lonlat: np.ndarray,
        buoy_lonlat: np.ndarray | None = None,
        grid: NeuralAtmosNestGrid | None = None,
        outer_grid: NeuralAtmosV2Grid | None = None,
        topo_path: Path | None = None,
        *,
        sigma_cells: float = 2.4,
    ) -> None:
        self.grid = grid or NeuralAtmosNestGrid()
        self.outer_grid = outer_grid or NeuralAtmosV2Grid()
        self.n_surf = len(surf_lonlat)
        self.n_buoy = 0 if buoy_lonlat is None else len(buoy_lonlat)

        all_s = np.concatenate((surf_lonlat, buoy_lonlat), axis=0) if self.n_buoy else surf_lonlat
        sc, sr = self.grid.project(all_s[:, 0], all_s[:, 1])
        # Sharper 25 km mesoscale radius (2.4 cells at 10.5 km) vs ~63-84 km on outer 21 km grid
        self.s_idx, self.s_w = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=sigma_cells, k=12)
        # Mildly broader backup radius (~63 km) solely for smooth tendencies
        self.s_idx_b, self.s_w_b = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=6.0, k=14)

        lat, lon = self.grid.latlon()
        self.lat = lat
        self.lon = lon
        self.lat_norm = ((lat - self.grid.lat0) / 12.0).astype(np.float32)
        self.lon_norm = ((lon - self.grid.lon0) / 25.0).astype(np.float32)
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.f_norm = ((f_lat - 9.0e-5) / 2.5e-5).astype(np.float32)

        self.elev_norm, self.grad_elev_x, self.grad_elev_y, self.roughness, self.land_mask = load_nest_topography(
            self.grid, topo_path
        )
        # Coastline/lake-edge gradient magnitude highlights sharp land-water contrasts
        lm_gx = np.gradient(self.land_mask, axis=1)
        lm_gy = np.gradient(self.land_mask, axis=0)
        self.land_edge = np.clip(np.hypot(lm_gx, lm_gy) * 2.0, 0.0, 1.0).astype(np.float32)

        self.dens_surf = np.clip(
            self.s_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 2.0, 0.0, 1.0
        ).astype(np.float32)
        self.outer_grid_coords = self.grid.outer_sample_grid(self.outer_grid)
        self.sponge_np = make_sponge_mask(self.grid.ny, self.grid.nx, SPONGE_CELLS)
        self._gk1d = _gaussian_kernel_1d(sigma=0.9, ksize=5)
        self._torch_cache: dict[str, dict[str, Tensor]] = {}

    def make_extra_sample(self, lonlat: np.ndarray) -> dict[str, np.ndarray]:
        c, r = self.grid.project(lonlat[:, 0], lonlat[:, 1])
        return _bilinear(c, r, self.grid.ny, self.grid.nx)

    def interior_mask(self, lonlat: np.ndarray, *, max_sponge: float = 0.5, margin_cells: float = 6.0) -> np.ndarray:
        """Boolean mask of stations well inside the 10.5 km child domain."""
        c, r = self.grid.project(lonlat[:, 0], lonlat[:, 1])
        in_box = (
            (c >= margin_cells)
            & (c <= self.grid.nx - 1 - margin_cells)
            & (r >= margin_cells)
            & (r <= self.grid.ny - 1 - margin_cells)
        )
        ci = np.clip(np.rint(c).astype(np.int64), 0, self.grid.nx - 1)
        ri = np.clip(np.rint(r).astype(np.int64), 0, self.grid.ny - 1)
        return in_box & (self.sponge_np[ri, ci] < max_sponge)

    def _device_tables(self, device: torch.device) -> dict[str, Tensor]:
        key = str(device)
        cached = self._torch_cache.get(key)
        if cached is not None:
            return cached
        k1 = torch.from_numpy(self._gk1d).to(device=device, dtype=torch.float32)
        static9 = np.stack((
            self.elev_norm, self.grad_elev_x, self.grad_elev_y, self.roughness, self.land_mask,
            self.lat_norm, self.lon_norm, self.f_norm, self.dens_surf,
        ), axis=0)
        tables = {
            "s_idx": torch.from_numpy(self.s_idx).to(device=device, dtype=torch.long),
            "s_w": torch.from_numpy(self.s_w).to(device=device, dtype=torch.float32),
            "s_idx_b": torch.from_numpy(self.s_idx_b).to(device=device, dtype=torch.long),
            "s_w_b": torch.from_numpy(self.s_w_b).to(device=device, dtype=torch.float32),
            "static9": torch.from_numpy(static9).to(device=device, dtype=torch.float32),
            "land_edge": torch.from_numpy(self.land_edge[None]).to(device=device, dtype=torch.float32),
            "dens_surf": torch.from_numpy(self.dens_surf[None]).to(device=device, dtype=torch.float32),
            "outer_grid_coords": torch.from_numpy(self.outer_grid_coords).to(device=device, dtype=torch.float32),
            "sponge": torch.from_numpy(self.sponge_np[None, None]).to(device=device, dtype=torch.float32),
            "kh": k1.view(1, 1, 1, -1),
            "kv": k1.view(1, 1, -1, 1),
        }
        self._torch_cache[key] = tables
        return tables

    def _barnes_fine(
        self,
        vals: Tensor,
        idx: Tensor,
        w: Tensor,
        default: Tensor,
        kh: Tensor,
        kv: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Fine-radius Barnes interpolation blending to `default` wherever stations are sparse."""
        bsz = vals.shape[0]
        ny, nx = self.grid.ny, self.grid.nx
        out_f, out_m = [], []
        def_flat = default.reshape(bsz, ny * nx)
        for bi in range(bsz):
            v = vals[bi : bi + 1, idx]
            ok = torch.isfinite(v)
            ww = torch.where(ok, w.unsqueeze(0), torch.zeros((), device=vals.device, dtype=vals.dtype))
            ws = ww.sum(dim=-1)
            num = (torch.where(ok, v, torch.zeros((), device=vals.device, dtype=vals.dtype)) * ww).sum(dim=-1)
            alpha = (ws / 0.35).clamp(0.0, 1.0)
            fine = torch.where(ws > 1e-4, num / ws.clamp_min(1e-4), def_flat[bi : bi + 1])
            blended = alpha * fine + (1.0 - alpha) * def_flat[bi : bi + 1]
            out_f.append(blended.reshape(1, 1, ny, nx))
            out_m.append(alpha.reshape(1, 1, ny, nx))
        field = torch.cat(out_f, dim=0)
        mask = torch.cat(out_m, dim=0)
        pad = kh.shape[-1] // 2
        field = F.conv2d(F.pad(field, (pad, pad, 0, 0), mode="replicate"), kh)
        field = F.conv2d(F.pad(field, (0, 0, pad, pad), mode="replicate"), kv)
        return field.squeeze(1), mask.squeeze(1)

    @torch.no_grad()
    def project_outer(self, field: Tensor, *, mode: str = "bilinear") -> Tensor:
        """Project outer `(B, C, 240, 384)` tensor onto `(B, C, 256, 448)` nest grid."""
        tb = self._device_tables(field.device)
        og = tb["outer_grid_coords"].unsqueeze(0).expand(field.shape[0], -1, -1, -1)
        return F.grid_sample(field, og, mode=mode, padding_mode="border", align_corners=True)

    @torch.no_grad()
    def build_nest_inputs_torch(
        self,
        *,
        outer_state0: Tensor,
        outer_ctx: Tensor,
        surf_mslp: Tensor,
        surf_mslp_m3: Tensor,
        surf_mslp_m6: Tensor,
        surf_t_f: Tensor,
        surf_t_m3_f: Tensor,
        surf_td_f: Tensor,
        surf_u_ms: Tensor,
        surf_v_ms: Tensor,
        surf_wet3h: Tensor,
        buoy_mslp: Tensor | None = None,
        buoy_mslp_m3: Tensor | None = None,
        buoy_mslp_m6: Tensor | None = None,
        buoy_t_c: Tensor | None = None,
        buoy_td_c: Tensor | None = None,
        buoy_u_ms: Tensor | None = None,
        buoy_v_ms: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Build `(delta0 [B, 16, 256, 448], nest_ctx [B, 30, 256, 448])` on CPU or MPS."""
        dev = outer_state0.device
        tb = self._device_tables(dev)
        bsz = outer_state0.shape[0]
        ny, nx = self.grid.ny, self.grid.nx
        nan_v = float("nan")
        s_idx, s_w = tb["s_idx"], tb["s_w"]
        s_idx_b, s_w_b = tb["s_idx_b"], tb["s_w_b"]
        kh, kv = tb["kh"], tb["kv"]
        sponge = tb["sponge"]

        o_s0 = self.project_outer(outer_state0[:, :6], mode="bilinear")
        # Project outer remote-sensing context (16 ch: GOES 7 + F00 NEXRAD 2 + ATMS 7)
        goes_cont = self.project_outer(outer_ctx[:, 14:20], mode="bilinear")
        goes_mask = self.project_outer(outer_ctx[:, 20:21], mode="nearest")
        refl_val = self.project_outer(outer_ctx[:, 21:22], mode="bilinear")
        refl_mask = self.project_outer(outer_ctx[:, 22:23], mode="nearest")
        atms_cont = self.project_outer(outer_ctx[:, 23:29], mode="bilinear")
        atms_mask = self.project_outer(outer_ctx[:, 29:30], mode="nearest")
        sensor_ctx = torch.cat((goes_cont, goes_mask, refl_val, refl_mask, atms_cont, atms_mask), dim=1)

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

        mslp_10, m_sfc = self._barnes_fine(p0 - 1013.25, s_idx, s_w, o_s0[:, 0], kh, kv)
        t2_10, _ = self._barnes_fine(t0_c - T2M_OFF, s_idx, s_w, o_s0[:, 1], kh, kv)
        td2_10, _ = self._barnes_fine(td0_c - TD2M_OFF, s_idx, s_w, o_s0[:, 2], kh, kv)
        td2_10 = torch.minimum(td2_10, t2_10 + (T2M_OFF - TD2M_OFF))
        u10_10, _ = self._barnes_fine(u10, s_idx, s_w, o_s0[:, 3], kh, kv)
        v10_10, _ = self._barnes_fine(v10, s_idx, s_w, o_s0[:, 4], kh, kv)
        wet_10, _ = self._barnes_fine(wet0, s_idx, s_w, o_s0[:, 5], kh, kv)
        wet_10 = wet_10.clamp(0.0, 4.5)

        zero_bg = torch.zeros((bsz, ny, nx), device=dev, dtype=torch.float32)
        dp3_g, _ = self._barnes_fine(_clean(p0 - pm3, -25.0, 25.0), s_idx_b, s_w_b, zero_bg, kh, kv)
        dp6_g, _ = self._barnes_fine(_clean(p0 - pm6, -40.0, 40.0), s_idx_b, s_w_b, zero_bg, kh, kv)
        dt3_g, _ = self._barnes_fine(_cat_s(_clean(t0_s_c - tm3_s_c, -20.0, 20.0), None), s_idx_b, s_w_b, zero_bg, kh, kv)

        # High-resolution F00 surface innovation on top of outer 21 km NeuralAtmos-v3
        sfc_10 = torch.stack((mslp_10, t2_10, td2_10, u10_10, v10_10, wet_10), dim=1)
        d_sfc = (sfc_10 - o_s0) * (1.0 - sponge)
        max_d = torch.as_tensor(NEST_MAX_DELTA[:6], device=dev, dtype=torch.float32).view(1, 6, 1, 1)
        d_sfc = d_sfc.clamp(-max_d, max_d)
        delta0 = torch.cat((d_sfc, torch.zeros((bsz, NEST_STATE_CH - 6, ny, nx), device=dev, dtype=torch.float32)), dim=1)

        static9 = tb["static9"].unsqueeze(0).expand(bsz, -1, -1, -1)
        tend3 = torch.stack((dp3_g / 6.0, dp6_g / 10.0, dt3_g / 6.0), dim=1).clamp(-4.0, 4.0)
        land_e = tb["land_edge"].unsqueeze(0).expand(bsz, -1, -1, -1)
        nest_static = torch.cat((static9, tend3, m_sfc.unsqueeze(1), land_e), dim=1)
        nest_ctx = torch.cat((nest_static, sensor_ctx), dim=1)
        return delta0, nest_ctx


class NeuralAtmosNestCore(nn.Module):
    """Coupled 10.5 km residual DS-FiLM U-Net nested inside frozen 21 km `NeuralAtmos-v3`."""

    def __init__(
        self,
        grid: NeuralAtmosNestGrid | None = None,
        outer_grid: NeuralAtmosV2Grid | None = None,
        widths: tuple[int, int, int, int] = (48, 64, 96, 128),
        cond_dim: int = 64,
        dropout: float = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grid = grid or NeuralAtmosNestGrid()
        self.outer_grid = outer_grid or NeuralAtmosV2Grid()
        self.widths = tuple(int(w) for w in widths)
        self.use_checkpoint = bool(use_checkpoint)
        c1, c2, c3, c4 = self.widths

        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32))[None, None])
        self.register_buffer("scale16", torch.from_numpy(NEST_SCALE)[None, :, None, None])
        self.register_buffer("limit16", torch.from_numpy(NEST_LIMIT)[None, :, None, None])
        self.register_buffer("max_delta", torch.from_numpy(NEST_MAX_DELTA)[None, :, None, None])
        self.register_buffer(
            "outer_grid_coords",
            torch.from_numpy(self.grid.outer_sample_grid(self.outer_grid))[None],
        )
        self.register_buffer(
            "sponge_mask",
            torch.from_numpy(make_sponge_mask(self.grid.ny, self.grid.nx, SPONGE_CELLS))[None, None],
        )

        gx = torch.linspace(-1.0, 1.0, self.grid.nx)
        gy = torch.linspace(-1.0, 1.0, self.grid.ny)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("base_grid", torch.stack((xx, yy), dim=-1)[None])

        self._adv_low_raw = nn.Parameter(torch.tensor(0.0))
        self._adv_925_raw = nn.Parameter(torch.tensor(0.0))
        self._adv_850_raw = nn.Parameter(torch.tensor(0.0))

        self.cond_mlp = nn.Sequential(
            nn.Linear(6, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )

        # Inputs: delta_adv(16) + outer_next[:16](16) + outer_700_500_250(11->compact 6) + diags(18) + nest_ctx(30)
        in_ch = NEST_STATE_CH + NEST_STATE_CH + 6 + NEST_DIAG_CH + (NEST_STATIC_CH + NEST_SENSOR_CH)
        self.stem = nn.Conv2d(in_ch, c1, 3, padding=1, padding_mode="replicate")
        self.e1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, padding_mode="replicate")
        self.e2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, padding_mode="replicate")
        self.e3 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, padding_mode="replicate")
        self.mid1 = _DSFiLMResBlock(c4, cond_dim, dropout=dropout)
        self.mid2 = _DSFiLMResBlock(c4, cond_dim, dropout=dropout)

        self.u3_proj = nn.Conv2d(c4 + c3, c3, 1)
        self.u3 = _DSFiLMResBlock(c3, cond_dim, dropout=dropout)
        self.u2_proj = nn.Conv2d(c3 + c2, c2, 1)
        self.u2 = _DSFiLMResBlock(c2, cond_dim, dropout=dropout)
        self.u1_proj = nn.Conv2d(c2 + c1, c1, 1)
        self.u1 = _DSFiLMResBlock(c1, cond_dim, dropout=dropout)

        self.head_norm = nn.GroupNorm(8, c1)
        self.head = nn.Conv2d(c1, NEST_STATE_CH, 1)
        # Strict zero-init so step 0 with delta0=0 matches NeuralAtmos-v3 projection identically
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

        self.wet_logit_head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.wet_logit_head.weight)
        nn.init.constant_(self.wet_logit_head.bias, -2.2)

        self.sat850_logit_head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.sat850_logit_head.weight)
        nn.init.constant_(self.sat850_logit_head.bias, -1.8)

    def _project_outer(self, outer: Tensor) -> Tensor:
        og = self.outer_grid_coords.expand(outer.shape[0], -1, -1, -1)
        return F.grid_sample(outer, og, mode="bilinear", padding_mode="border", align_corners=True)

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

    def _advect(self, field: Tensor, u_ms: Tensor, v_ms: Tensor, dt_seconds: float) -> Tensor:
        """Pure-tensor differentiable bilinear backward advection (100% native MPS)."""
        bsz, ch, ny, nx = field.shape
        x_back = (self.base_grid[..., 0] + 1.0) * (0.5 * (nx - 1)) - (u_ms.squeeze(1) * dt_seconds) / self.grid.dx_m
        y_back = (self.base_grid[..., 1] + 1.0) * (0.5 * (ny - 1)) - (v_ms.squeeze(1) * dt_seconds) / self.grid.dy_m
        xc = x_back.clamp(0.0, float(nx - 1))
        yc = y_back.clamp(0.0, float(ny - 1))
        x0 = xc.floor().long().clamp(0, nx - 1)
        y0 = yc.floor().long().clamp(0, ny - 1)
        x1 = (x0 + 1).clamp_max(nx - 1)
        y1 = (y0 + 1).clamp_max(ny - 1)
        wx = (xc - x0.float()).unsqueeze(1)
        wy = (yc - y0.float()).unsqueeze(1)
        flat = field.reshape(bsz, ch, ny * nx)
        i00 = (y0 * nx + x0).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i10 = (y0 * nx + x1).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i01 = (y1 * nx + x0).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        i11 = (y1 * nx + x1).reshape(bsz, 1, ny * nx).expand(bsz, ch, -1)
        v00 = torch.gather(flat, 2, i00).reshape(bsz, ch, ny, nx)
        v10 = torch.gather(flat, 2, i10).reshape(bsz, ch, ny, nx)
        v01 = torch.gather(flat, 2, i01).reshape(bsz, ch, ny, nx)
        v11 = torch.gather(flat, 2, i11).reshape(bsz, ch, ny, nx)
        return (
            v00 * ((1.0 - wx) * (1.0 - wy))
            + v10 * (wx * (1.0 - wy))
            + v01 * ((1.0 - wx) * wy)
            + v11 * (wx * wy)
        )

    def _mesoscale_diagnostics(self, s_t: Tensor, o_t: Tensor, o_next: Tensor, nest_ctx: Tensor, dt_scale: float) -> Tensor:
        with torch.no_grad():
            t2d, td2d = s_t[:, 1:2].detach(), s_t[:, 2:3].detach()
            u10d, v10d = s_t[:, 3:4].detach(), s_t[:, 4:5].detach()
            t9d, td9d = s_t[:, 7:8].detach(), s_t[:, 8:9].detach()
            u9d, v9d = s_t[:, 9:10].detach(), s_t[:, 10:11].detach()
            t8d, td8d = s_t[:, 12:13].detach(), s_t[:, 13:14].detach()
            u8d, v8d = s_t[:, 14:15].detach(), s_t[:, 15:16].detach()

            # 10.5 km orographic lift & surface convergence
            gx, gy = nest_ctx[:, 1:2], nest_ctx[:, 2:3]
            orog_lift = torch.tanh((u10d * gx + v10d * gy) / 4.0)
            du10_dx, _ = self._grad(u10d)
            _, dv10_dy = self._grad(v10d)
            conv_10 = torch.tanh((-(du10_dx + dv10_dy)) / 1.5e-4)

            # Front & dryline gradient detectors at 10.5 km
            dt2_dx, dt2_dy = self._grad(t2d)
            dtd2_dx, dtd2_dy = self._grad(td2d)
            grad_t2 = torch.tanh(torch.sqrt(dt2_dx * dt2_dx + dt2_dy * dt2_dy + 1e-12) / 6e-5)
            grad_td2 = torch.tanh(torch.sqrt(dtd2_dx * dtd2_dx + dtd2_dy * dtd2_dy + 1e-12) / 6e-5)

            # 925 hPa thermal advection & moisture flux convergence
            dt9_dx, dt9_dy = self._grad(t9d)
            t_adv_925 = torch.tanh((-(u9d * dt9_dx + v9d * dt9_dy)) / 2e-3)
            td9_c = (td9d + TD925_OFF).clamp(-65.0, 38.0)
            es9 = 6.112 * torch.exp((17.67 * td9_c) / (td9_c + 243.5))
            q9 = (0.622 * es9 / (925.0 - 0.378 * es9)).clamp(0.0, 0.035)
            dqu9_dx, _ = self._grad(q9 * u9d)
            _, dqv9_dy = self._grad(q9 * v9d)
            mfc_925 = torch.tanh((-(dqu9_dx + dqv9_dy)) / 1.2e-6)

            # 850 hPa thermal advection, frontogenesis & MFC
            dt8_dx, dt8_dy = self._grad(t8d)
            t_adv_850 = torch.tanh((-(u8d * dt8_dx + v8d * dt8_dy)) / 2e-3)
            td8_c = (td8d + TD850_OFF).clamp(-65.0, 35.0)
            es8 = 6.112 * torch.exp((17.67 * td8_c) / (td8_c + 243.5))
            q8 = (0.622 * es8 / (850.0 - 0.378 * es8)).clamp(0.0, 0.03)
            dqu8_dx, _ = self._grad(q8 * u8d)
            _, dqv8_dy = self._grad(q8 * v8d)
            mfc_850 = torch.tanh((-(dqu8_dx + dqv8_dy)) / 1.0e-6)
            du8_dx, du8_dy = self._grad(u8d)
            dv8_dx, dv8_dy = self._grad(v8d)
            gt8_m = torch.sqrt(dt8_dx * dt8_dx + dt8_dy * dt8_dy + 1e-10)
            fnum = -(dt8_dx * dt8_dx * du8_dx + dt8_dy * dt8_dy * dv8_dy + dt8_dx * dt8_dy * (du8_dy + dv8_dx))
            fronto_850 = torch.tanh((fnum / gt8_m) / 2e-9)

            # Stability, low-level shear, and surface depression
            lapse_850_sfc = (((t2d + T2M_OFF) - (t8d + T850_OFF)).clamp(-10.0, 30.0)) / 12.0
            shear_850_10 = torch.sqrt((u8d - u10d) ** 2 + (v8d - v10d) ** 2 + 1e-6) / 15.0
            dd_sfc = (((t2d + T2M_OFF) - (td2d + TD2M_OFF)).clamp(0.0, 40.0)) / 15.0

            # Outer synoptic tendency forcing scaled to 3h equivalent
            inv_dt = 1.0 / max(dt_scale, 1e-3)
            dp_out = torch.tanh(((o_next[:, 0:1] - o_t[:, 0:1]) * inv_dt) / 5.0)
            dt2_out = torch.tanh(((o_next[:, 1:2] - o_t[:, 1:2]) * inv_dt) / 5.0)
            dtd2_out = torch.tanh(((o_next[:, 2:3] - o_t[:, 2:3]) * inv_dt) / 5.0)
            dz8_out = torch.tanh(((o_next[:, 11:12] - o_t[:, 11:12]) * inv_dt) / 35.0)
            dz5_out = torch.tanh(((o_next[:, 21:22] - o_t[:, 21:22]) * inv_dt) / 55.0)
            dwet_out = torch.tanh(((o_next[:, 5:6] - o_t[:, 5:6]) * inv_dt) / 1.0)

            return torch.cat((
                orog_lift, conv_10, grad_t2, grad_td2,
                t_adv_925, mfc_925, t_adv_850, mfc_850, fronto_850,
                lapse_850_sfc, shear_850_10, dd_sfc,
                dp_out, dt2_out, dtd2_out, dz8_out, dz5_out, dwet_out,
            ), dim=1)

    def _unet_forward(self, x: Tensor, cond: Tensor) -> Tensor:
        h1 = self.e1(F.silu(self.stem(x)), cond)
        h2 = self.e2(self.d1(h1), cond)
        h3 = self.e3(self.d2(h2), cond)
        hm = self.mid2(self.mid1(self.d3(h3), cond), cond)
        u3 = F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        u3 = self.u3(self.u3_proj(torch.cat((u3, h3), dim=1)), cond)
        u2 = F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        u2 = self.u2(self.u2_proj(torch.cat((u2, h2), dim=1)), cond)
        u1 = F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.u1(self.u1_proj(torch.cat((u1, h1), dim=1)), cond)
        return F.silu(self.head_norm(u1))

    def step(
        self,
        delta: Tensor,
        outer_t: Tensor,
        outer_next: Tensor,
        nest_ctx: Tensor,
        valid_hour: Tensor,
        lead_hours: float,
        dt_hours: float = 3.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dt_s = float(dt_hours) * 3600.0
        dt_scale = float(dt_hours) / 3.0

        # Outer 21 km projections (handles already-projected tensors or raw 240x384)
        o_t = outer_t if outer_t.shape[-2:] == (self.grid.ny, self.grid.nx) else self._project_outer(outer_t)
        o_next = outer_next if outer_next.shape[-2:] == (self.grid.ny, self.grid.nx) else self._project_outer(outer_next)
        s_t = o_t[:, :NEST_STATE_CH] + delta

        c_low = 1.2 * torch.sigmoid(self._adv_low_raw)
        c_925 = 1.2 * torch.sigmoid(self._adv_925_raw)
        c_850 = 1.2 * torch.sigmoid(self._adv_850_raw)
        adv_sfc = self._advect(delta[:, 0:6], c_low * s_t[:, 3:4].detach(), c_low * s_t[:, 4:5].detach(), dt_s)
        adv_925 = self._advect(delta[:, 6:11], c_925 * s_t[:, 9:10].detach(), c_925 * s_t[:, 10:11].detach(), dt_s)
        adv_850 = self._advect(delta[:, 11:16], c_850 * s_t[:, 14:15].detach(), c_850 * s_t[:, 15:16].detach(), dt_s)
        delta_adv = torch.cat((adv_sfc, adv_925, adv_850), dim=1)

        diag = self._mesoscale_diagnostics(s_t, o_t, o_next, nest_ctx, dt_scale)

        # Compact upper-air outer context (z700, t700, td700, z500, jet_spd, z250)
        jet_spd = torch.sqrt(o_next[:, 25:26] ** 2 + o_next[:, 26:27] ** 2 + 1e-6) / 40.0
        upper_ctx = torch.cat((
            o_next[:, 16:17] / 100.0,
            o_next[:, 17:18] / 10.0,
            o_next[:, 18:19] / 14.0,
            o_next[:, 21:22] / 120.0,
            jet_spd,
            o_next[:, 24:25] / 160.0,
        ), dim=1)

        hr = (valid_hour.float() % 24.0) * (2.0 * math.pi / 24.0)
        doy = (valid_hour.float() / 24.0) * (2.0 * math.pi / 365.2425)
        lead_f = torch.full_like(hr, float(lead_hours) / 60.0)
        dt_f = torch.full_like(hr, (float(dt_hours) - 3.0) / 3.0)
        cond = self.cond_mlp(torch.stack((torch.sin(hr), torch.cos(hr), torch.sin(doy), torch.cos(doy), lead_f, dt_f), dim=1))

        x = torch.cat((delta_adv / self.scale16, o_next[:, :NEST_STATE_CH] / self.scale16, upper_ctx, diag, nest_ctx), dim=1)
        if self.use_checkpoint and self.training:
            feat = grad_ckpt(self._unet_forward, x, cond, use_reentrant=False)
        else:
            feat = self._unet_forward(x, cond)

        d_delta = torch.tanh(self.head(feat)) * (self.limit16 * dt_scale)
        delta_next = (1.0 - self.sponge_mask) * (delta_adv + d_delta).clamp(-self.max_delta, self.max_delta)
        s_next = o_next[:, :NEST_STATE_CH] + delta_next

        # Enforce physical dewpoint <= temperature and bounded wet state on final output
        td2 = torch.minimum(s_next[:, 2:3], s_next[:, 1:2] + (T2M_OFF - TD2M_OFF))
        wet = s_next[:, 5:6].clamp(0.0, 4.5)
        td9 = torch.minimum(s_next[:, 8:9], s_next[:, 7:8] + (T925_OFF - TD925_OFF))
        td8 = torch.minimum(s_next[:, 13:14], s_next[:, 12:13] + (T850_OFF - TD850_OFF))
        s_next = torch.cat((
            s_next[:, 0:2], td2, s_next[:, 3:5], wet,
            s_next[:, 6:8], td9, s_next[:, 9:13], td8, s_next[:, 14:16],
        ), dim=1)
        delta_next = (1.0 - self.sponge_mask) * (s_next - o_next[:, :NEST_STATE_CH]).clamp(-self.max_delta, self.max_delta)
        return s_next, delta_next, self.wet_logit_head(feat), self.sat850_logit_head(feat), o_next

    def forward(
        self,
        delta0: Tensor,
        outer_traj: Tensor,
        outer_leads: Sequence[int],
        nest_ctx: Tensor,
        issue_hour: Tensor,
        out_leads: Sequence[int] | np.ndarray,
        *,
        short_1h_until: int = 18,
        return_aux: bool = False,
    ):
        """Dual-rate 10.5 km coupled rollout driven by outer `NeuralAtmos-v3` trajectory."""
        lead_list = [int(h) for h in out_leads]
        outer_map = {int(h): i for i, h in enumerate(outer_leads)}
        max_h = max(lead_list)
        if 0 not in outer_map:
            raise ValueError("outer_leads must contain 0")

        # Project needed outer snapshots once (saves memory & compute)
        proj_cache: dict[int, Tensor] = {0: self._project_outer(outer_traj[:, outer_map[0]])}
        s0 = proj_cache[0][:, :NEST_STATE_CH] + (1.0 - self.sponge_mask) * delta0
        snaps: dict[int, Tensor] = {0: s0}
        delta_snaps: dict[int, Tensor] = {0: (1.0 - self.sponge_mask) * delta0}
        wet_snaps: dict[int, Tensor] = {0: torch.zeros_like(s0[:, 0:1])}
        sat_snaps: dict[int, Tensor] = {0: torch.zeros_like(s0[:, 0:1])}

        cur_delta = (1.0 - self.sponge_mask) * delta0
        h = 0
        while h < max_h:
            dt = 1 if h < short_1h_until else 3
            hn = h + dt
            if h not in outer_map or hn not in outer_map:
                raise ValueError(f"outer_leads missing step ({h} -> {hn}); have {list(outer_leads)}")
            o_t = proj_cache[h]
            o_next = self._project_outer(outer_traj[:, outer_map[hn]])
            proj_cache[hn] = o_next
            s_next, cur_delta, wl, sl, _ = self.step(
                cur_delta, o_t, o_next, nest_ctx, issue_hour + hn, float(hn), dt_hours=float(dt),
            )
            snaps[hn] = s_next
            delta_snaps[hn] = cur_delta
            if return_aux:
                wet_snaps[hn] = wl
                sat_snaps[hn] = sl
            h = hn

        out = torch.stack([snaps[ld] for ld in lead_list], dim=1)
        if not return_aux:
            return out
        return out, {
            "delta": torch.stack([delta_snaps[ld] for ld in lead_list], dim=1),
            "wet_logit": torch.stack([wet_snaps[ld] for ld in lead_list], dim=1),
            "sat850_logit": torch.stack([sat_snaps[ld] for ld in lead_list], dim=1),
        }

    @torch.no_grad()
    def extract_nest_physics(
        self,
        states_16: Tensor,
        outer_27_proj: Tensor,
        nest_static: Tensor,
    ) -> Tensor:
        """Extract 14 mesoscale 10.5 km physics channels `(B, 14, 256, 448)` for specialists.

        Channels:
          0: mslp_a/10, 1: t2_a/12, 2: td2_a/12, 3: wet_state/2,
          4: orog_lift, 5: conv_10, 6: grad_t2, 7: grad_td2,
          8: mfc_925, 9: mfc_850, 10: fronto_850, 11: lapse_850_sfc,
          12: shear_850_10, 13: jet_spd_250
        """
        t2, td2 = states_16[:, 1:2], states_16[:, 2:3]
        u10, v10 = states_16[:, 3:4], states_16[:, 4:5]
        td9, u9, v9 = states_16[:, 8:9], states_16[:, 9:10], states_16[:, 10:11]
        t8, td8, u8, v8 = states_16[:, 12:13], states_16[:, 13:14], states_16[:, 14:15], states_16[:, 15:16]

        gx, gy = nest_static[:, 1:2], nest_static[:, 2:3]
        orog = torch.tanh((u10 * gx + v10 * gy) / 4.0)
        du10_dx, _ = self._grad(u10)
        _, dv10_dy = self._grad(v10)
        conv_10 = torch.tanh((-(du10_dx + dv10_dy)) / 1.5e-4)

        dt2_dx, dt2_dy = self._grad(t2)
        dtd2_dx, dtd2_dy = self._grad(td2)
        grad_t2 = torch.tanh(torch.sqrt(dt2_dx * dt2_dx + dt2_dy * dt2_dy + 1e-12) / 6e-5)
        grad_td2 = torch.tanh(torch.sqrt(dtd2_dx * dtd2_dx + dtd2_dy * dtd2_dy + 1e-12) / 6e-5)

        td9_c = (td9 + TD925_OFF).clamp(-65.0, 38.0)
        es9 = 6.112 * torch.exp((17.67 * td9_c) / (td9_c + 243.5))
        q9 = (0.622 * es9 / (925.0 - 0.378 * es9)).clamp(0.0, 0.035)
        dqu9_dx, _ = self._grad(q9 * u9)
        _, dqv9_dy = self._grad(q9 * v9)
        mfc_925 = torch.tanh((-(dqu9_dx + dqv9_dy)) / 1.2e-6)

        dt8_dx, dt8_dy = self._grad(t8)
        td8_c = (td8 + TD850_OFF).clamp(-65.0, 35.0)
        es8 = 6.112 * torch.exp((17.67 * td8_c) / (td8_c + 243.5))
        q8 = (0.622 * es8 / (850.0 - 0.378 * es8)).clamp(0.0, 0.03)
        dqu8_dx, _ = self._grad(q8 * u8)
        _, dqv8_dy = self._grad(q8 * v8)
        mfc_850 = torch.tanh((-(dqu8_dx + dqv8_dy)) / 1.0e-6)
        du8_dx, du8_dy = self._grad(u8)
        dv8_dx, dv8_dy = self._grad(v8)
        gt8_m = torch.sqrt(dt8_dx * dt8_dx + dt8_dy * dt8_dy + 1e-10)
        fnum = -(dt8_dx * dt8_dx * du8_dx + dt8_dy * dt8_dy * dv8_dy + dt8_dx * dt8_dy * (du8_dy + dv8_dx))
        fronto_850 = torch.tanh((fnum / gt8_m) / 2e-9)

        lapse = (((t2 + T2M_OFF) - (t8 + T850_OFF)).clamp(-10.0, 30.0)) / 12.0
        shear = torch.sqrt((u8 - u10) ** 2 + (v8 - v10) ** 2 + 1e-6) / 15.0
        jet = (
            torch.sqrt(outer_27_proj[:, 25:26] ** 2 + outer_27_proj[:, 26:27] ** 2 + 1e-6) / 40.0
            if outer_27_proj.shape[1] >= 27
            else torch.zeros_like(t2)
        )

        return torch.cat((
            states_16[:, 0:1] / 10.0,
            t2 / 12.0,
            td2 / 12.0,
            states_16[:, 5:6] / 2.0,
            orog, conv_10, grad_t2, grad_td2,
            mfc_925, mfc_850, fronto_850, lapse, shear, jet,
        ), dim=1)


__all__ = [
    "NEST_DIAG_CH",
    "NEST_PHYS_CH",
    "NEST_SENSOR_CH",
    "NEST_STATE_CH",
    "NEST_STATIC_CH",
    "NEST_VERSION",
    "NeuralAtmosNestAnalyzer",
    "NeuralAtmosNestCore",
    "NeuralAtmosNestGrid",
    "SPONGE_CELLS",
    "load_nest_topography",
    "make_sponge_mask",
]
