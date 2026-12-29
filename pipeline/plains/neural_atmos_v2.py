"""100% observation-only 21 km (384x240) multi-sensor 3D atmospheric core (`NeuralAtmosV2Core`).

Exact 2x spatial resolution upgrade over `NeuralAtmos-v1` (42 km -> 21 km):
  - 27 prognostic state channels (`ATMOS_V2_STATE_CH = 27`):
      Surface (6): mslp_a, t2m_a, td2m_a, u10, v10, wet_state
      925 hPa (5): z925_a, t925_a, td925_a, u925, v925   (NEW boundary layer)
      850 hPa (5): z850_a, t850_a, td850_a, u850, v850
      700 hPa (5): z700_a, t700_a, td700_a, u700, v700
      500 hPa (3): z500_a, u500, v500
      250 hPa (3): z250_a, u250, v250                   (NEW jet stream)
  - 30 static + tendency + multi-sensor F00 context channels (`ATMOS_V2_CTX_CH = 30`):
      0..13: static/density/tendency (14, incl. d_z250_12h)
     14..20: GOES-East/West raw measured ABI brightness temps (7):
             C08 (6.2um), C09 (6.9um), C10 (7.3um), C12 (9.6um ozone),
             C13 (10.3um IR), C13-C15 (split-window), sat_mask
             (STRICTLY raw measured CMI ONLY — NO GFS-backed Level-2 TPW/DSI!)
     21..22: NEXRAD F00 composite reflectivity (2): refl_norm, refl_mask
     23..29: NOAA-20/21 ATMS microwave slot (7): bt18..bt22, age_norm, atms_mask
  - 17 explicit physical diagnostics computed under `no_grad` inside `step()`:
      geostrophic winds (4), 500 hPa vort adv (1), 250 hPa jet speed & div (2),
      850 hPa thermal adv / frontogenesis / MFC (3), 925 hPa thermal adv / MFC (2),
      500-925 bulk wind shear (1), 10m div / orog lift / lapse / 700 dd (4).
  - 4-layer semi-Lagrangian backward advection (detached steering winds for
    rock-solid 20-step BPTT; learnable advection efficiency scalars).
  - 4-level DS-FiLM U-Net (384x240 -> 192 -> 96 -> 48 -> 24) with optional
    gradient checkpointing so M1 Pro (16 GB RAM) trains with zero swap.

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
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
    DT_SECONDS,
    GRAV,
    HPA_TO_Z1000,
    KT_TO_MS,
    OMEGA,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    _DSFiLMResBlock,
    _barnes,
    _bilinear,
    _gaussian_kernel_1d,
    _load_topography,
    magnus_rh,
    sample_sites,
)

# 925 & 250 hPa offsets (Td <= T <=> td_a <= t_a + 10.0)
T925_OFF = 8.0
TD925_OFF = -2.0
Z_REF_925 = 762.0
Z_REF_850 = 1457.0
Z_REF_700 = 3012.0
Z_REF_500 = 5574.0
Z_REF_250 = 10363.0

NX_V2 = 384
NY_V2 = 240
DX_KM_V2 = 21.0
DY_KM_V2 = 21.0
LON0_V2 = -110.0
LAT0_V2 = 44.0

ATMOS_V2_STATE_CH = 27
ATMOS_V2_CTX_CH = 30
ATMOS_V2_DIAG_CH = 17

STATE_V2_SCALE = np.array([
    10.0, 12.0, 12.0, 8.0, 8.0, 1.5,         # sfc (6)
    65.0, 10.0, 12.0, 11.0, 11.0,            # 925 (5)
    80.0, 10.0, 12.0, 12.0, 12.0,            # 850 (5)
    100.0, 10.0, 14.0, 15.0, 15.0,           # 700 (5)
    120.0, 18.0, 18.0,                       # 500 (3)
    160.0, 26.0, 26.0,                       # 250 (3)
], dtype=np.float32)

STEP_V2_LIMIT = np.array([
    12.0, 12.0, 12.0, 14.0, 14.0, 2.5,       # sfc
    75.0, 10.0, 14.0, 15.0, 15.0,            # 925
    90.0, 10.0, 14.0, 16.0, 16.0,            # 850
    105.0, 10.0, 16.0, 18.0, 18.0,           # 700
    125.0, 22.0, 22.0,                       # 500
    170.0, 32.0, 32.0,                       # 250
], dtype=np.float32)

# Representative brightness temperature centers/scales (Kelvin) for raw ABI bands
GOES_BT_MEAN = np.array([233.0, 241.0, 249.0, 245.0, 270.0], dtype=np.float32)  # C08, C09, C10, C12, C13
GOES_BT_STD = np.array([12.0, 14.0, 15.0, 13.0, 24.0], dtype=np.float32)
GOES_K_OFFSET = 190.0
GOES_K_STEP = 0.55


def decode_goes_ctx(u8_6: np.ndarray | Tensor) -> np.ndarray | Tensor:
    """Convert raw uint8 (B, 6[C08,C09,C10,C12,C13,C15], NY, NX) into 7 normalized ctx channels.

    Returns (B, 7, NY, NX): [C08, C09, C10, C12, C13, C13-C15, sat_mask].
    Zero-masked cleanly wherever pixel == 0.
    """
    if isinstance(u8_6, Tensor):
        valid = u8_6 != 0
        k = GOES_K_OFFSET + (u8_6.float() - 1.0) * GOES_K_STEP
        mean = torch.as_tensor(GOES_BT_MEAN, device=u8_6.device, dtype=torch.float32).view(1, 5, 1, 1)
        std = torch.as_tensor(GOES_BT_STD, device=u8_6.device, dtype=torch.float32).view(1, 5, 1, 1)
        b5 = ((k[:, :5] - mean) / std).clamp(-4.0, 4.0)
        b5 = torch.where(valid[:, :5], b5, torch.zeros_like(b5))
        sw_ok = valid[:, 4:5] & valid[:, 5:6]
        sw = ((k[:, 4:5] - k[:, 5:6]) / 4.0).clamp(-3.0, 4.0)
        sw = torch.where(sw_ok, sw, torch.zeros_like(sw))
        mask = valid[:, 4:5].float()
        return torch.cat((b5, sw, mask), dim=1)
    valid = u8_6 != 0
    k = GOES_K_OFFSET + (u8_6.astype(np.float32) - 1.0) * GOES_K_STEP
    b5 = np.clip((k[:, :5] - GOES_BT_MEAN[None, :, None, None]) / GOES_BT_STD[None, :, None, None], -4.0, 4.0)
    b5 = np.where(valid[:, :5], b5, 0.0).astype(np.float32)
    sw_ok = valid[:, 4:5] & valid[:, 5:6]
    sw = np.clip((k[:, 4:5] - k[:, 5:6]) / 4.0, -3.0, 4.0)
    sw = np.where(sw_ok, sw, 0.0).astype(np.float32)
    mask = valid[:, 4:5].astype(np.float32)
    return np.concatenate((b5, sw, mask), axis=1)


@dataclass(frozen=True)
class NeuralAtmosV2Grid:
    """Geometry for the 384x240 (~21 km) CONUS + Pacific + Gulf + Arctic grid."""

    nx: int = NX_V2
    ny: int = NY_V2
    dx_m: float = DX_KM_V2 * 1000.0
    dy_m: float = DY_KM_V2 * 1000.0
    lon0: float = LON0_V2
    lat0: float = LAT0_V2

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

    def background_heights(self, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dlat = np.asarray(lat, dtype=np.float32) - np.float32(self.lat0)
        z925 = (Z_REF_925 - 4.0 * dlat).astype(np.float32)
        z850 = (Z_REF_850 - 6.0 * dlat).astype(np.float32)
        z700 = (Z_REF_700 - 11.0 * dlat).astype(np.float32)
        z500 = (Z_REF_500 - 18.0 * dlat).astype(np.float32)
        z250 = (Z_REF_250 - 26.0 * dlat).astype(np.float32)
        return z925, z850, z700, z500, z250


class NeuralAtmosV2Analyzer:
    """Fast vectorized 21 km Barnes analyzer (zero disk cache, MPS/CPU)."""

    def __init__(
        self,
        surf_lonlat: np.ndarray,
        raob_lonlat: np.ndarray,
        buoy_lonlat: np.ndarray | None = None,
        grid: NeuralAtmosV2Grid | None = None,
        topo_path: Path | None = None,
    ) -> None:
        self.grid = grid or NeuralAtmosV2Grid()
        self.n_surf = len(surf_lonlat)
        self.n_raob = len(raob_lonlat)
        self.n_buoy = 0 if buoy_lonlat is None else len(buoy_lonlat)

        all_s = np.concatenate((surf_lonlat, buoy_lonlat), axis=0) if self.n_buoy else surf_lonlat
        sc, sr = self.grid.project(all_s[:, 0], all_s[:, 1])
        rc, rr = self.grid.project(raob_lonlat[:, 0], raob_lonlat[:, 1])

        # Physical radii matched to v1 (~175 km fine / ~460 km broad)
        rad_scale = 21000.0 / float(self.grid.dx_m)
        self.s_idx, self.s_w = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=7.5 * rad_scale, k=16)
        self.s_idx_b, self.s_w_b = _barnes(sc, sr, self.grid.ny, self.grid.nx, radius=21.0 * rad_scale, k=18)
        self.r_idx, self.r_w = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=16.0 * rad_scale, k=10)
        self.r_idx_b, self.r_w_b = _barnes(rc, rr, self.grid.ny, self.grid.nx, radius=36.0 * rad_scale, k=12)

        surf_c, surf_r = self.grid.project(surf_lonlat[:, 0], surf_lonlat[:, 1])
        self.surf_sample = _bilinear(surf_c, surf_r, self.grid.ny, self.grid.nx)
        self.raob_sample = _bilinear(rc, rr, self.grid.ny, self.grid.nx)

        lat, lon = self.grid.latlon()
        self.lat = lat
        self.lon = lon
        self.z925_bg, self.z850_bg, self.z700_bg, self.z500_bg, self.z250_bg = self.grid.background_heights(lat)
        self.lat_norm = ((lat - self.grid.lat0) / 15.0).astype(np.float32)
        self.lon_norm = ((lon - self.grid.lon0) / 30.0).astype(np.float32)
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.f_norm = ((f_lat - 1.0e-4) / 3.0e-5).astype(np.float32)
        self.elev_norm, self.grad_elev_x, self.grad_elev_y = _load_topography(self.grid, topo_path)  # type: ignore[arg-type]
        self.dens_surf = np.clip(self.s_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 6.0, 0.0, 1.0).astype(np.float32)
        self.dens_raob = np.clip(self.r_w.sum(axis=-1).reshape(self.grid.ny, self.grid.nx) / 3.0, 0.0, 1.0).astype(np.float32)
        self._gk1d = _gaussian_kernel_1d(sigma=1.25, ksize=5)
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
            "z925_bg": torch.from_numpy(self.z925_bg).to(device=device, dtype=torch.float32),
            "z850_bg": torch.from_numpy(self.z850_bg).to(device=device, dtype=torch.float32),
            "z700_bg": torch.from_numpy(self.z700_bg).to(device=device, dtype=torch.float32),
            "z500_bg": torch.from_numpy(self.z500_bg).to(device=device, dtype=torch.float32),
            "z250_bg": torch.from_numpy(self.z250_bg).to(device=device, dtype=torch.float32),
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
        bsz = vals.shape[0]
        ny, nx = self.grid.ny, self.grid.nx
        out = []
        # Process per sample to keep peak intermediate tensor tiny on M1 Pro (16 GB)
        if isinstance(default, Tensor):
            def_flat = default.reshape(1, ny * nx)
        else:
            def_flat = torch.full((1, ny * nx), float(default), device=vals.device, dtype=vals.dtype)
        for bi in range(bsz):
            vb_s = vals[bi : bi + 1]
            v = vb_s[:, idx]
            ok = torch.isfinite(v)
            ww = torch.where(ok, w.unsqueeze(0), torch.zeros((), device=vals.device, dtype=vals.dtype))
            ws = ww.sum(dim=-1)
            num = (torch.where(ok, v, torch.zeros((), device=vals.device, dtype=vals.dtype)) * ww).sum(dim=-1)

            vb = vb_s[:, idx_b]
            okb = torch.isfinite(vb)
            wwb = torch.where(okb, w_b.unsqueeze(0), torch.zeros((), device=vals.device, dtype=vals.dtype))
            wsb = wwb.sum(dim=-1)
            numb = (torch.where(okb, vb, torch.zeros((), device=vals.device, dtype=vals.dtype)) * wwb).sum(dim=-1)

            broad = torch.where(wsb > 1e-4, numb / wsb.clamp_min(1e-4), def_flat)
            ab = (wsb / 0.25).clamp(0.0, 1.0)
            bg = ab * broad + (1.0 - ab) * def_flat
            af = (ws / 0.35).clamp(0.0, 1.0)
            fine = torch.where(ws > 1e-4, num / ws.clamp_min(1e-4), bg)
            out.append((af * fine + (1.0 - af) * bg).reshape(1, 1, ny, nx))
        field = torch.cat(out, dim=0)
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
        raob_z925: Tensor,
        raob_t925_c: Tensor,
        raob_td925_c: Tensor,
        raob_u925_kt: Tensor,
        raob_v925_kt: Tensor,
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
        raob_z250: Tensor,
        raob_z250_m12: Tensor,
        raob_u250_kt: Tensor,
        raob_v250_kt: Tensor,
        buoy_mslp: Tensor | None = None,
        buoy_mslp_m3: Tensor | None = None,
        buoy_mslp_m6: Tensor | None = None,
        buoy_t_c: Tensor | None = None,
        buoy_td_c: Tensor | None = None,
        buoy_u_ms: Tensor | None = None,
        buoy_v_ms: Tensor | None = None,
        goes_u8: Tensor | None = None,
        f00_refl_ctx: Tensor | None = None,
        atms_ctx: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Build (state0 [B, 27, 240, 384], ctx [B, 30, 240, 384]) on CPU or MPS."""
        dev = surf_mslp.device
        tb = self._device_tables(dev)
        bsz = surf_mslp.shape[0]
        ny, nx = self.grid.ny, self.grid.nx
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

        def _fill_prev(cur: Tensor, prv: Tensor, lo: float, hi: float) -> Tensor:
            c = _clean(cur, lo, hi)
            p = _clean(prv, lo, hi)
            return torch.where(torch.isfinite(c), c, p)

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

        z9_g = _ri(_clean(raob_z925, 300.0, 1200.0), tb["z925_bg"]) - tb["z925_bg"].unsqueeze(0)
        t9_g = _ri(_clean(raob_t925_c, -45.0, 48.0), T925_OFF) - T925_OFF
        td9_g = torch.minimum(_ri(_clean(raob_td925_c, -65.0, 38.0), TD925_OFF) - TD925_OFF, t9_g + (T925_OFF - TD925_OFF))
        u9_g = _ri(_clean(raob_u925_kt * KT_TO_MS, -65.0, 65.0), 2.5)
        v9_g = _ri(_clean(raob_v925_kt * KT_TO_MS, -65.0, 65.0), 0.0)

        z8 = _fill_prev(raob_z850, raob_z850_m12, 900.0, 1850.0)
        z7 = _fill_prev(raob_z700, raob_z700_m12, 2400.0, 3450.0)
        z5 = _fill_prev(raob_z500, raob_z500_m12, 4600.0, 6150.0)
        z2 = _fill_prev(raob_z250, raob_z250_m12, 9100.0, 11400.0)
        dz8_g = _ri(_clean(raob_z850 - raob_z850_m12, -250.0, 250.0), 0.0)
        dz5_g = _ri(_clean(raob_z500 - raob_z500_m12, -400.0, 400.0), 0.0)
        dz2_g = _ri(_clean(raob_z250 - raob_z250_m12, -500.0, 500.0), 0.0)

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

        z2_g = _ri(z2, tb["z250_bg"]) - tb["z250_bg"].unsqueeze(0)
        u2_g = _ri(_clean(raob_u250_kt * KT_TO_MS, -120.0, 120.0), 22.0)
        v2_g = _ri(_clean(raob_v250_kt * KT_TO_MS, -120.0, 120.0), 0.0)

        state0 = torch.stack((
            mslp_g, t2_g, td2_g, u10_g, v10_g, wet_g,
            z9_g, t9_g, td9_g, u9_g, v9_g,
            z8_g, t8_g, td8_g, u8_g, v8_g,
            z7_g, t7_g, td7_g, u7_g, v7_g,
            z5_g, u5_g, v5_g,
            z2_g, u2_g, v2_g,
        ), dim=1)

        st = tb["static_ctx"].unsqueeze(0).expand(bsz, -1, -1, -1)
        dyn_ctx = torch.stack((
            (dp3_g / 5.0).clamp(-5.0, 5.0),
            (dp6_g / 8.0).clamp(-5.0, 5.0),
            (dt3_g / 5.0).clamp(-5.0, 5.0),
            (dz5_g / 60.0).clamp(-5.0, 5.0),
            (dz8_g / 40.0).clamp(-5.0, 5.0),
            (dz2_g / 80.0).clamp(-5.0, 5.0),
        ), dim=1)

        goes_c = (
            torch.zeros((bsz, 7, ny, nx), device=dev, dtype=torch.float32)
            if goes_u8 is None
            else decode_goes_ctx(goes_u8.to(dev))
        )
        refl_c = (
            torch.zeros((bsz, 2, ny, nx), device=dev, dtype=torch.float32)
            if f00_refl_ctx is None
            else f00_refl_ctx.to(device=dev, dtype=torch.float32)
        )
        atms_c = (
            torch.zeros((bsz, 7, ny, nx), device=dev, dtype=torch.float32)
            if atms_ctx is None
            else atms_ctx.to(device=dev, dtype=torch.float32)
        )
        ctx = torch.cat((st, dyn_ctx, goes_c, refl_c, atms_c), dim=1)
        return state0, ctx


class NeuralAtmosV2Core(nn.Module):
    """Differentiable 21 km 4-layer semi-Lagrangian multi-sensor 3D atmospheric core."""

    def __init__(
        self,
        grid: NeuralAtmosV2Grid | None = None,
        widths: tuple[int, int, int, int] = (48, 80, 128, 160),
        cond_dim: int = 64,
        dropout: float = 0.0,
        use_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grid = grid or NeuralAtmosV2Grid()
        self.widths = tuple(int(w) for w in widths)
        self.use_checkpoint = bool(use_checkpoint)
        c1, c2, c3, c4 = self.widths

        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, 20.0, 65.0)))
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32))[None, None])
        self.register_buffer("scale", torch.from_numpy(STATE_V2_SCALE)[None, :, None, None])
        self.register_buffer("limit", torch.from_numpy(STEP_V2_LIMIT)[None, :, None, None])

        gx = torch.linspace(-1.0, 1.0, self.grid.nx)
        gy = torch.linspace(-1.0, 1.0, self.grid.ny)
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        self.register_buffer("base_grid", torch.stack((xx, yy), dim=-1)[None])

        self._adv_250_raw = nn.Parameter(torch.tensor(0.2))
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

        in_ch = ATMOS_V2_STATE_CH * 2 + ATMOS_V2_DIAG_CH + ATMOS_V2_CTX_CH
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
        self.head = nn.Conv2d(c1, ATMOS_V2_STATE_CH, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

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
        """Pure-tensor differentiable bilinear backward advection (100% native MPS on PyTorch 2.12+)."""
        bsz, ch, ny, nx = field.shape
        x_back = (self.base_grid[..., 0] + 1.0) * (0.5 * (nx - 1)) - (u_ms.squeeze(1) * DT_SECONDS) / self.grid.dx_m
        y_back = (self.base_grid[..., 1] + 1.0) * (0.5 * (ny - 1)) - (v_ms.squeeze(1) * DT_SECONDS) / self.grid.dy_m
        xc = x_back.clamp(0.0, float(nx - 1))
        yc = y_back.clamp(0.0, float(ny - 1))
        x0 = xc.floor().long().clamp(0, nx - 1)
        y0 = yc.floor().long().clamp(0, ny - 1)
        x1 = (x0 + 1).clamp_max(nx - 1)
        y1 = (y0 + 1).clamp_max(ny - 1)
        wx = (xc - x0.float()).unsqueeze(1)
        wy = (yc - y0.float()).unsqueeze(1)
        # Flatten spatial dims -> (B, C, NY*NX) for fast native gather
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

    def _physics_diagnostics(self, state: Tensor, ctx: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        mslp_a = state[:, 0:1]
        u10, v10 = state[:, 3:4], state[:, 4:5]
        t9_a, td9_a, u9, v9 = state[:, 7:8], state[:, 8:9], state[:, 9:10], state[:, 10:11]
        t8_a, td8_a, u8, v8 = state[:, 12:13], state[:, 13:14], state[:, 14:15], state[:, 15:16]
        t7_a, td7_a, u7, v7 = state[:, 17:18], state[:, 18:19], state[:, 19:20], state[:, 20:21]
        z5_a, u5, v5 = state[:, 21:22], state[:, 22:23], state[:, 23:24]
        u2, v2 = state[:, 25:26], state[:, 26:27]

        dz5_dx, dz5_dy = self._grad(z5_a)
        dp_dx, dp_dy = self._grad(mslp_a)
        inv_f = GRAV / self.f_field
        u_g5 = 65.0 * torch.tanh((-inv_f * dz5_dy) / 65.0)
        v_g5 = 65.0 * torch.tanh((inv_f * dz5_dx) / 65.0)
        u_gs = 45.0 * torch.tanh((-inv_f * HPA_TO_Z1000 * dp_dy) / 45.0)
        v_gs = 45.0 * torch.tanh((inv_f * HPA_TO_Z1000 * dp_dx) / 45.0)

        u_250, v_250 = u2, v2
        u_500 = 0.5 * u5 + 0.5 * u_g5
        v_500 = 0.5 * v5 + 0.5 * v_g5
        u_700 = 0.7 * u7 + 0.3 * u_g5
        v_700 = 0.7 * v7 + 0.3 * v_g5
        u_low = 0.45 * u8 + 0.25 * u9 + 0.30 * u_gs
        v_low = 0.45 * v8 + 0.25 * v9 + 0.30 * v_gs

        with torch.no_grad():
            u2d, v2d = u_250.detach(), v_250.detach()
            u5d, v5d = u_500.detach(), v_500.detach()
            u7d, v7d = u_700.detach(), v_700.detach()
            u8d, v8d = u8.detach(), v8.detach()
            u9d, v9d = u9.detach(), v9.detach()
            t8d, td8d = t8_a.detach(), td8_a.detach()
            t9d, td9d = t9_a.detach(), td9_a.detach()
            t7d, td7d = t7_a.detach(), td7_a.detach()
            u10d, v10d = u10.detach(), v10.detach()

            # 500 hPa vorticity advection
            du5_dx, du5_dy = self._grad(u5d)
            dv5_dx, dv5_dy = self._grad(v5d)
            vort5 = 5e-4 * torch.tanh((dv5_dx - du5_dy) / 5e-4)
            dvor_dx, dvor_dy = self._grad(vort5)
            vort_adv = torch.tanh((-(u5d * dvor_dx + v5d * dvor_dy)) / 2e-9)

            # 250 hPa jet speed & upper-level divergence
            jet_spd = torch.sqrt(u2d * u2d + v2d * v2d + 1e-6) / 40.0
            du2_dx, _ = self._grad(u2d)
            _, dv2_dy = self._grad(v2d)
            div_250 = torch.tanh((du2_dx + dv2_dy) / 1.5e-4)

            # 850 hPa thermal advection, Petterssen frontogenesis, MFC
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
            td8_c = (td8d + TD850_OFF).clamp(-65.0, 35.0)
            es8 = 6.112 * torch.exp((17.67 * td8_c) / (td8_c + 243.5))
            q850 = (0.622 * es8 / (850.0 - 0.378 * es8)).clamp(0.0, 0.03)
            dqu8_dx, _ = self._grad(q850 * u8d)
            _, dqv8_dy = self._grad(q850 * v8d)
            mfc_850 = torch.tanh((-(dqu8_dx + dqv8_dy)) / 1e-6)

            # 925 hPa boundary-layer thermal advection & MFC
            dt9_dx, dt9_dy = self._grad(t9d)
            t_adv_925 = torch.tanh((-(u9d * dt9_dx + v9d * dt9_dy)) / 2e-3)
            td9_c = (td9d + TD925_OFF).clamp(-65.0, 38.0)
            es9 = 6.112 * torch.exp((17.67 * td9_c) / (td9_c + 243.5))
            q925 = (0.622 * es9 / (925.0 - 0.378 * es9)).clamp(0.0, 0.035)
            dqu9_dx, _ = self._grad(q925 * u9d)
            _, dqv9_dy = self._grad(q925 * v9d)
            mfc_925 = torch.tanh((-(dqu9_dx + dqv9_dy)) / 1.2e-6)

            # 500-925 bulk wind shear magnitude
            shear_mag = torch.sqrt((u5d - u9d) ** 2 + (v5d - v9d) ** 2 + 1e-6) / 20.0

            # 10m convergence, orographic lift, lapse, 700 dewpoint depression
            du10_dx, _ = self._grad(u10d)
            _, dv10_dy = self._grad(v10d)
            div_10 = torch.tanh((-(du10_dx + dv10_dy)) / 1.5e-4)
            orog_lift = torch.tanh((u10d * ctx[:, 4:5] + v10d * ctx[:, 5:6]) / 5.0)
            lapse_850_700 = ((t8d + T850_OFF) - (t7d + T700_OFF)).clamp(-10.0, 25.0) / 10.0
            dd_700 = (((t7d + T700_OFF) - (td7d + TD700_OFF)).clamp(0.0, 45.0)) / 15.0

            diag = torch.cat((
                u_g5.detach() / 20.0, v_g5.detach() / 20.0, u_gs.detach() / 15.0, v_gs.detach() / 15.0,
                vort_adv, jet_spd, div_250,
                t_adv_850, fronto_850, mfc_850,
                t_adv_925, mfc_925, shear_mag,
                div_10, orog_lift, lapse_850_700, dd_700,
            ), dim=1)
        return diag, u_250, v_250, u_500, v_500, u_700, v_700, u_low, v_low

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
        state: Tensor,
        ctx: Tensor,
        valid_hour: Tensor,
        lead_hours: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        diag, u_250, v_250, u_500, v_500, u_700, v_700, u_low, v_low = self._physics_diagnostics(state, ctx)

        c2 = 1.2 * torch.sigmoid(self._adv_250_raw)
        c5 = 1.2 * torch.sigmoid(self._adv_500_raw)
        c7 = 1.2 * torch.sigmoid(self._adv_700_raw)
        cl = 1.2 * torch.sigmoid(self._adv_low_raw)
        adv_low = self._advect(state[:, :16], cl * u_low.detach(), cl * v_low.detach())
        adv_700 = self._advect(state[:, 16:21], c7 * u_700.detach(), c7 * v_700.detach())
        adv_500 = self._advect(state[:, 21:24], c5 * u_500.detach(), c5 * v_500.detach())
        adv_250 = self._advect(state[:, 24:27], c2 * u_250.detach(), c2 * v_250.detach())
        state_adv = torch.cat((adv_low, adv_700, adv_500, adv_250), dim=1)

        hr = (valid_hour.float() % 24.0) * (2.0 * math.pi / 24.0)
        doy = (valid_hour.float() / 24.0) * (2.0 * math.pi / 365.2425)
        lead_f = torch.full_like(hr, float(lead_hours) / 60.0)
        cond = self.cond_mlp(torch.stack((torch.sin(hr), torch.cos(hr), torch.sin(doy), torch.cos(doy), lead_f), dim=1))

        x = torch.cat((state_adv / self.scale, state / self.scale, diag, ctx), dim=1)
        if self.use_checkpoint and self.training:
            feat = grad_ckpt(self._unet_forward, x, cond, use_reentrant=False)
        else:
            feat = self._unet_forward(x, cond)

        delta = torch.tanh(self.head(feat)) * self.limit
        nxt = state_adv + delta

        td2 = torch.minimum(nxt[:, 2:3], nxt[:, 1:2] + (T2M_OFF - TD2M_OFF))
        td9 = torch.minimum(nxt[:, 8:9], nxt[:, 7:8] + (T925_OFF - TD925_OFF))
        td8 = torch.minimum(nxt[:, 13:14], nxt[:, 12:13] + (T850_OFF - TD850_OFF))
        td7 = torch.minimum(nxt[:, 18:19], nxt[:, 17:18] + (T700_OFF - TD700_OFF))
        wet = nxt[:, 5:6].clamp(0.0, 4.5)

        w_h = 0.25 * torch.sigmoid(self._hydro_raw)
        z_est_500 = nxt[:, 16:17] + (nxt[:, 16:17] - nxt[:, 11:12]) * 1.45
        z5_new = (1.0 - w_h) * nxt[:, 21:22] + w_h * (0.5 * z_est_500 + 0.5 * (HPA_TO_Z1000 * nxt[:, 0:1] + nxt[:, 21:22]))

        nxt = torch.cat((
            nxt[:, 0:2], td2, nxt[:, 3:5], wet,
            nxt[:, 6:8], td9, nxt[:, 9:13], td8, nxt[:, 14:18], td7, nxt[:, 19:21], z5_new, nxt[:, 22:27],
        ), dim=1)
        return nxt, self.wet_logit_head(feat), self.sat700_logit_head(feat)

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
            raise ValueError(f"NeuralAtmosV2Core leads must be non-negative multiples of 3: {lead_list}")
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


__all__ = [
    "ATMOS_V2_CTX_CH",
    "ATMOS_V2_DIAG_CH",
    "ATMOS_V2_STATE_CH",
    "GOES_BT_MEAN",
    "GOES_BT_STD",
    "NeuralAtmosV2Analyzer",
    "NeuralAtmosV2Core",
    "NeuralAtmosV2Grid",
    "STATE_V2_SCALE",
    "STEP_V2_LIMIT",
    "T925_OFF",
    "TD925_OFF",
    "decode_goes_ctx",
    "magnus_rh",
    "sample_sites",
]
