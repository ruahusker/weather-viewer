"""Lightweight 100% observation-initialized 2-layer baroclinic QG dynamical core.

Implements a differentiable Phillips (1956) two-layer quasi-geostrophic (QG)
dynamical stepper on a coarse ~50 km CONUS + eastern Pacific domain:
  - Upper layer: 500 hPa geopotential height z_u (m)
  - Lower layer: 1000 hPa geopotential height z_l (m), mapped to MSLP (hPa)
  - Baroclinic thickness: z_u - z_l = (R_d / g) * ln(2) * T_v_bar (hydrostatic!)
  - Passive low-level moisture proxy q_low (deg C dewpoint anomaly)

Initialization (`analyze_initial_state`) uses strictly F00 observations:
  - Surface ASOS + NDBC moored buoy (MSLP, T, Td, u, v)
  - Radiosonde 500 hPa & 850 hPa (Z, T, u, v) with age decay
No HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs are used anywhere.

Each RK2 timestep solves exact barotropic (Poisson) and baroclinic (Helmholtz)
elliptic inversions in spectral space (2D FFT with zero-padded taper / Neumann-like
sponge boundaries) to advance:
  - q_bt = 0.5 * (q_u + q_l) = (g / f_0) * lap(z_bar)
  - q_bc = 0.5 * (q_u - q_l) = (g / f_0) * (lap - 2 * lambda^2) * z_hat
where lambda^2 = 1 / (2 * L_d^2) encodes the Rossby deformation radius L_d.
Physical scalars (L_d, beta factor, advection factor, Ekman damping, terrain
forcing, hyperdiffusion, sponge damping) are bounded `nn.Parameter`s that can
be calibrated strictly on 2014-2024 historical observations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor, nn

GRAV = 9.80665            # m / s^2
R_D = 287.05              # J / (kg K)
OMEGA = 7.292115e-5       # rad / s
R_EARTH = 6_371_000.0     # m
RHO_SURF = 1.225          # kg / m^3
HPA_TO_Z1000 = 8.43       # m / hPa near 1000 hPa standard atmosphere
Z_REF_1000 = 111.0        # m standard 1000 hPa height at 1013.25 hPa
Z_REF_500 = 5574.0        # m standard 500 hPa height
TV_REF = 269.0            # K standard 500-1000 hPa mean virtual temperature
THICK_COEFF = (R_D / GRAV) * math.log(2.0)  # ~20.289 m / K
MPH_TO_MS = 0.44704
KT_TO_MS = 0.514444

# Coarse CONUS + eastern Pacific Lambert-like local tangent grid
LON0 = -108.0
LAT0 = 42.0
DX_KM = 60.0
DY_KM = 60.0
NX = 128
NY = 80
LAT_MIN_F = 20.0
LAT_MAX_F = 65.0


@dataclass(frozen=True)
class CoreGrid:
    """Geometry and Coriolis/spectral operators for the coarse 2-layer QG grid."""

    nx: int = NX
    ny: int = NY
    dx_m: float = DX_KM * 1000.0
    dy_m: float = DY_KM * 1000.0
    lon0: float = LON0
    lat0: float = LAT0

    def latlon(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lat, lon) arrays of shape (ny, nx) in degrees."""
        xs = (np.arange(self.nx, dtype=np.float64) - 0.5 * (self.nx - 1)) * (self.dx_m / 1000.0)
        ys = (np.arange(self.ny, dtype=np.float64) - 0.5 * (self.ny - 1)) * (self.dy_m / 1000.0)
        xx, yy = np.meshgrid(xs, ys)
        lat = np.clip(self.lat0 + yy / 111.2, 12.0, 72.0)
        cos_lat = np.maximum(np.cos(np.radians(lat)), 0.25)
        lon = self.lon0 + xx / (111.2 * cos_lat)
        return lat.astype(np.float32), lon.astype(np.float32)

    def project(self, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project (lon, lat) in degrees to fractional grid coordinates (col, row)."""
        lat_c = np.clip(np.asarray(lat, dtype=np.float64), 12.0, 72.0)
        lon_a = np.asarray(lon, dtype=np.float64)
        y_km = (lat_c - self.lat0) * 111.2
        x_km = (lon_a - self.lon0) * (111.2 * np.maximum(np.cos(np.radians(lat_c)), 0.25))
        col = x_km / (self.dx_m / 1000.0) + 0.5 * (self.nx - 1)
        row = y_km / (self.dy_m / 1000.0) + 0.5 * (self.ny - 1)
        return col.astype(np.float32), row.astype(np.float32)

    def sponge_mask(self, width: int = 8) -> np.ndarray:
        """Smooth [0, 1] interior weight: 1 in interior, tapering to 0 at edges."""
        wx = np.minimum(np.arange(self.nx), np.arange(self.nx)[::-1]).astype(np.float32)
        wy = np.minimum(np.arange(self.ny), np.arange(self.ny)[::-1]).astype(np.float32)
        d = np.minimum(wy[:, None], wx[None, :])
        t = np.clip(d / max(float(width), 1.0), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _barnes_weights(
    site_col: np.ndarray,
    site_row: np.ndarray,
    ny: int,
    nx: int,
    radius_cells: float,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute k-nearest Barnes Gaussian interpolation indices and weights."""
    gy, gx = np.mgrid[0:ny, 0:nx]
    gpts = np.column_stack((gx.ravel(), gy.ravel())).astype(np.float64)
    spts = np.column_stack((site_col, site_row)).astype(np.float64)
    k_eff = min(k, len(spts))
    tree = cKDTree(spts)
    dists, idx = tree.query(gpts, k=k_eff)
    if k_eff == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    w = np.exp(-0.5 * (dists / max(radius_cells, 0.5)) ** 2).astype(np.float32)
    return idx.astype(np.int64), w


class StationAnalyzer:
    """Fast 100% obs-only objective analysis projecting station/buoy/raob obs onto CoreGrid."""

    def __init__(
        self,
        surf_lonlat: np.ndarray,
        raob_lonlat: np.ndarray,
        buoy_lonlat: np.ndarray | None = None,
        grid: CoreGrid | None = None,
    ) -> None:
        self.grid = grid or CoreGrid()
        self.n_surf = len(surf_lonlat)
        self.n_raob = len(raob_lonlat)
        self.n_buoy = 0 if buoy_lonlat is None else len(buoy_lonlat)

        # Combine surface ASOS + NDBC buoys for MSLP / T / Td / wind analysis
        if buoy_lonlat is not None and len(buoy_lonlat) > 0:
            all_s = np.concatenate((surf_lonlat, buoy_lonlat), axis=0)
        else:
            all_s = surf_lonlat
        sc, sr = self.grid.project(all_s[:, 0], all_s[:, 1])
        self.s_idx, self.s_w = _barnes_weights(sc, sr, self.grid.ny, self.grid.nx, radius_cells=3.5, k=20)
        self.s_idx_broad, self.s_w_broad = _barnes_weights(
            sc, sr, self.grid.ny, self.grid.nx, radius_cells=9.0, k=24
        )
        # Keep sampling coordinates for stations (to pull dynamic features back to sites)
        self.surf_col, self.surf_row = self.grid.project(surf_lonlat[:, 0], surf_lonlat[:, 1])
        self.raob_col, self.raob_row = self.grid.project(raob_lonlat[:, 0], raob_lonlat[:, 1])

        rc, rr = self.grid.project(raob_lonlat[:, 0], raob_lonlat[:, 1])
        self.r_idx, self.r_w = _barnes_weights(rc, rr, self.grid.ny, self.grid.nx, radius_cells=7.0, k=12)
        self.r_idx_broad, self.r_w_broad = _barnes_weights(
            rc, rr, self.grid.ny, self.grid.nx, radius_cells=14.0, k=16
        )

        # Precompute bilinear sampling weights for surface and radiosonde stations
        self.surf_sample = _bilinear_grid_coords(self.surf_col, self.surf_row, self.grid.ny, self.grid.nx)
        self.raob_sample = _bilinear_grid_coords(self.raob_col, self.raob_row, self.grid.ny, self.grid.nx)

        # Climatological meridional thickness / height baseline on grid (smooth, obs-free)
        lat, _ = self.grid.latlon()
        self.lat = lat
        self.z500_climo = (Z_REF_500 - 18.0 * (lat - 42.0)).astype(np.float32)

    def _interp(
        self, values: np.ndarray, idx: np.ndarray, w: np.ndarray, idx_b: np.ndarray, w_b: np.ndarray, default: float
    ) -> np.ndarray:
        """Barnes interpolation with broad-radius fallback and smooth return to default."""
        v = values[:, idx]  # (B, G, K)
        ok = np.isfinite(v)
        ww = np.where(ok, w[None], 0.0)
        wsum = ww.sum(axis=-1)
        num = (np.where(ok, v, 0.0) * ww).sum(axis=-1)

        vb = values[:, idx_b]
        okb = np.isfinite(vb)
        wwb = np.where(okb, w_b[None], 0.0)
        wsumb = wwb.sum(axis=-1)
        numb = (np.where(okb, vb, 0.0) * wwb).sum(axis=-1)

        # Blend fine analysis -> broad analysis -> default where stations are sparse
        broad = np.where(wsumb > 1e-4, numb / np.maximum(wsumb, 1e-4), default)
        alpha_b = np.clip(wsumb / 0.25, 0.0, 1.0)
        bg = alpha_b * broad + (1.0 - alpha_b) * default
        alpha = np.clip(wsum / 0.35, 0.0, 1.0)
        fine = np.where(wsum > 1e-4, num / np.maximum(wsum, 1e-4), bg)
        out = (alpha * fine + (1.0 - alpha) * bg).astype(np.float32)
        return out.reshape(values.shape[0], self.grid.ny, self.grid.nx)

    def analyze(
        self,
        surf_mslp: np.ndarray,
        surf_t_f: np.ndarray,
        surf_td_f: np.ndarray,
        raob_z500_m: np.ndarray,
        raob_t500_c: np.ndarray | None = None,
        buoy_mslp: np.ndarray | None = None,
        buoy_t_c: np.ndarray | None = None,
        buoy_td_c: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Build balanced F00 initial state (B, ny, nx) from strictly F00 observations."""
        bsz = len(surf_mslp)
        if buoy_mslp is not None and self.n_buoy > 0:
            mslp_all = np.concatenate((surf_mslp, buoy_mslp), axis=1).astype(np.float32)
            bt_f = buoy_t_c * 1.8 + 32.0 if buoy_t_c is not None else np.full((bsz, self.n_buoy), np.nan, np.float32)
            btd_f = buoy_td_c * 1.8 + 32.0 if buoy_td_c is not None else np.full((bsz, self.n_buoy), np.nan, np.float32)
            t_all = np.concatenate((surf_t_f, bt_f), axis=1).astype(np.float32)
            td_all = np.concatenate((surf_td_f, btd_f), axis=1).astype(np.float32)
        else:
            mslp_all = surf_mslp.astype(np.float32)
            t_all = surf_t_f.astype(np.float32)
            td_all = surf_td_f.astype(np.float32)

        # Clean unphysical outliers before objective analysis
        mslp_all = np.where((mslp_all >= 920.0) & (mslp_all <= 1065.0), mslp_all, np.nan)
        t_all = np.where((t_all >= -70.0) & (t_all <= 135.0), t_all, np.nan)
        td_all = np.where((td_all >= -80.0) & (td_all <= 100.0), td_all, np.nan)
        z500_clean = np.where((raob_z500_m >= 4600.0) & (raob_z500_m <= 6150.0), raob_z500_m, np.nan).astype(np.float32)

        mslp_g = self._interp(mslp_all, self.s_idx, self.s_w, self.s_idx_broad, self.s_w_broad, 1013.25)
        t_c_g = (self._interp(t_all, self.s_idx, self.s_w, self.s_idx_broad, self.s_w_broad, 50.0) - 32.0) * (5.0 / 9.0)
        td_c_g = (self._interp(td_all, self.s_idx, self.s_w, self.s_idx_broad, self.s_w_broad, 35.0) - 32.0) * (5.0 / 9.0)

        # 1000 hPa geopotential height from MSLP
        z_l = (Z_REF_1000 + HPA_TO_Z1000 * (mslp_g - 1013.25)).astype(np.float32)

        # 500 hPa height: blend radiosonde analysis with hydrostatic thickness fallback over oceans
        z_u_raob = self._interp(z500_clean, self.r_idx, self.r_w, self.r_idx_broad, self.r_w_broad, np.nan)
        if raob_t500_c is not None:
            t5_clean = np.where((raob_t500_c >= -65.0) & (raob_t500_c <= 20.0), raob_t500_c, np.nan).astype(np.float32)
            t5_g = self._interp(t5_clean, self.r_idx, self.r_w, self.r_idx_broad, self.r_w_broad, -18.0)
            tv_est = 0.5 * ((t_c_g + 273.15) + (t5_g + 273.15))
        else:
            tv_est = (t_c_g + 273.15) - 18.0
        z_u_hydro = z_l + THICK_COEFF * tv_est
        z_u = np.where(np.isfinite(z_u_raob), z_u_raob, z_u_hydro).astype(np.float32)

        # Gently smooth grid analyses once to suppress station-scale gridpoint noise before taking derivatives
        z_u = _gaussian_smooth_np(z_u, sigma=1.1)
        z_l = _gaussian_smooth_np(z_l, sigma=1.1)
        t_c_g = _gaussian_smooth_np(t_c_g, sigma=1.0)
        td_c_g = _gaussian_smooth_np(td_c_g, sigma=1.0)

        return {
            "z_u": np.clip(z_u, 4600.0, 6150.0).astype(np.float32),
            "z_l": np.clip(z_l, -700.0, 600.0).astype(np.float32),
            "t_c": t_c_g.astype(np.float32),
            "td_c": td_c_g.astype(np.float32),
        }


def _gaussian_smooth_np(arr: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    from scipy.ndimage import gaussian_filter

    return np.stack([gaussian_filter(arr[b], sigma=sigma, mode="nearest") for b in range(len(arr))], axis=0)


def _bilinear_grid_coords(col: np.ndarray, row: np.ndarray, ny: int, nx: int) -> dict[str, np.ndarray]:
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


def sample_at_sites(field: Tensor, sample_cfg: dict[str, Tensor]) -> Tensor:
    """Bilinearly sample (B, T, ny, nx) or (B, ny, nx) at precomputed station coords."""
    x0, y0, x1, y1 = sample_cfg["x0"], sample_cfg["y0"], sample_cfg["x1"], sample_cfg["y1"]
    return (
        field[..., y0, x0] * sample_cfg["w00"]
        + field[..., y0, x1] * sample_cfg["w10"]
        + field[..., y1, x0] * sample_cfg["w01"]
        + field[..., y1, x1] * sample_cfg["w11"]
    )


class DynamicalCore(nn.Module):
    """Differentiable 2-layer Phillips baroclinic QG stepper (F00 -> F84).

    All learnable scalars are mapped through sigmoid into physically valid intervals
    so the core cannot learn unphysical blow-ups or reverse-arrow-of-time dynamics.
    """

    def __init__(self, grid: CoreGrid | None = None, dt_minutes: float = 20.0) -> None:
        super().__init__()
        self.grid = grid or CoreGrid()
        self.dt_s = float(dt_minutes * 60.0)
        self.steps_per_hour = max(1, int(round(60.0 / dt_minutes)))

        lat, _ = self.grid.latlon()
        f_lat = 2.0 * OMEGA * np.sin(np.radians(np.clip(lat, LAT_MIN_F, LAT_MAX_F)))
        beta_lat = 2.0 * OMEGA * np.cos(np.radians(np.clip(lat, LAT_MIN_F, LAT_MAX_F))) / R_EARTH
        f0 = float(2.0 * OMEGA * math.sin(math.radians(self.grid.lat0)))
        self.f0 = f0
        self.register_buffer("f_field", torch.from_numpy(f_lat.astype(np.float32)))
        self.register_buffer("beta_field", torch.from_numpy(beta_lat.astype(np.float32)))
        self.register_buffer("sponge", torch.from_numpy(self.grid.sponge_mask(width=8)))

        # Spectral wavenumbers for fast 2D Poisson / Helmholtz inversion on (ny, nx)
        ky = 2.0 * math.pi * np.fft.fftfreq(self.grid.ny, d=self.grid.dy_m)
        kx = 2.0 * math.pi * np.fft.rfftfreq(self.grid.nx, d=self.grid.dx_m)
        k2 = (ky[:, None] ** 2 + kx[None, :] ** 2).astype(np.float32)
        self.register_buffer("k2", torch.from_numpy(k2))
        self.register_buffer("kx", torch.from_numpy(kx.astype(np.float32)))
        self.register_buffer("ky", torch.from_numpy(ky.astype(np.float32)))

        # Soft high-wavenumber spectral filter to suppress 2-dx aliasing
        kmax = float(max(abs(kx).max(), abs(ky).max()))
        kn = np.sqrt(k2) / max(kmax, 1e-12)
        spec_filt = np.exp(-16.0 * (np.clip((kn - 0.48) / 0.52, 0.0, 1.0) ** 4)).astype(np.float32)
        self.register_buffer("spec_filt", torch.from_numpy(spec_filt))

        # Mirror-padded (2*NY, 2*NX) Neumann/DCT-like wavenumbers for wrap-free elliptic inversion
        ky2 = 2.0 * math.pi * np.fft.fftfreq(2 * self.grid.ny, d=self.grid.dy_m)
        kx2 = 2.0 * math.pi * np.fft.rfftfreq(2 * self.grid.nx, d=self.grid.dx_m)
        k2_m = (ky2[:, None] ** 2 + kx2[None, :] ** 2).astype(np.float32)
        kmax_m = float(max(abs(kx2).max(), abs(ky2).max()))
        kn_m = np.sqrt(k2_m) / max(kmax_m, 1e-12)
        spec_filt_m = np.exp(-16.0 * (np.clip((kn_m - 0.48) / 0.52, 0.0, 1.0) ** 4)).astype(np.float32)
        self.register_buffer("k2_m", torch.from_numpy(k2_m))
        self.register_buffer("spec_filt_m", torch.from_numpy(spec_filt_m))

        # Smooth meridional background height (subtracted inside elliptic inversion only)
        z_bg = Z_REF_500 - 18.0 * (lat - self.grid.lat0)
        self.register_buffer("z_u_bg", torch.from_numpy(z_bg.astype(np.float32)))

        # Optional static terrain elevation (m) on CoreGrid (defaults to zero until attached)
        self.register_buffer("terrain_m", torch.zeros(self.grid.ny, self.grid.nx, dtype=torch.float32))

        # Bounded physical parameters (raw unconstrained logits -> sigmoid interval)
        # Initialized with moderate damping & gentle steering for stable F00-F60 skill
        self._ld_km_raw = nn.Parameter(torch.tensor(0.5))       # [450, 1350] km -> init ~1010
        self._adv_scale_raw = nn.Parameter(torch.tensor(-0.6))  # [0.05, 1.5] -> init ~0.56
        self._beta_scale_raw = nn.Parameter(torch.tensor(-0.4)) # [0.05, 1.6] -> init ~0.67
        self._ekman_raw = nn.Parameter(torch.tensor(0.3))       # [0.0, 1.2e-4] s^-1 -> init ~6.9e-5
        self._u_bg_raw = nn.Parameter(torch.tensor(-0.2))       # [-6, +18] m/s -> init ~4.8
        self._drag_low_raw = nn.Parameter(torch.tensor(0.0))    # [0.30, 0.95] -> init 0.625
        self._diff_raw = nn.Parameter(torch.tensor(0.5))        # [1e13, 5e15] m^4/s (log)
        self._sponge_raw = nn.Parameter(torch.tensor(0.2))      # [1e-5, 2e-4] s^-1
        self._thermal_adv_raw = nn.Parameter(torch.tensor(-0.3))# [0.05, 1.3] -> init ~0.58
        self._diab_raw = nn.Parameter(torch.tensor(0.0))        # [0.0, 3e-5] s^-1
        self._topo_raw = nn.Parameter(torch.tensor(-1.5))       # [0.0, 5e-4] m^-1
        self._tend_damp_raw = nn.Parameter(torch.tensor(-0.2))  # [0.0, 4e-5] s^-1 relaxation toward F00 anomaly

    def set_terrain(self, terrain_m: np.ndarray) -> None:
        if terrain_m.shape != (self.grid.ny, self.grid.nx):
            raise ValueError("terrain_m shape mismatch")
        self.terrain_m.copy_(torch.from_numpy(np.nan_to_num(terrain_m, nan=0.0).astype(np.float32)))

    def physical_params(self) -> dict[str, Tensor]:
        ld_m = (450.0 + 900.0 * torch.sigmoid(self._ld_km_raw)) * 1000.0
        lam2 = 1.0 / (2.0 * ld_m * ld_m)
        adv = 0.05 + 1.45 * torch.sigmoid(self._adv_scale_raw)
        beta_s = 0.05 + 1.55 * torch.sigmoid(self._beta_scale_raw)
        ekman = 1.2e-4 * torch.sigmoid(self._ekman_raw)
        u_bg = -6.0 + 24.0 * torch.sigmoid(self._u_bg_raw)
        drag_low = 0.30 + 0.65 * torch.sigmoid(self._drag_low_raw)
        diff = torch.exp(math.log(1.0e13) + (math.log(5.0e15) - math.log(1.0e13)) * torch.sigmoid(self._diff_raw))
        sponge_k = 1.0e-5 + 1.9e-4 * torch.sigmoid(self._sponge_raw)
        t_adv = 0.05 + 1.25 * torch.sigmoid(self._thermal_adv_raw)
        diab = 3.0e-5 * torch.sigmoid(self._diab_raw)
        topo = 5.0e-4 * torch.sigmoid(self._topo_raw)
        tend_damp = 4.0e-5 * torch.sigmoid(self._tend_damp_raw)
        return {
            "ld_km": ld_m / 1000.0,
            "lam2": lam2,
            "adv": adv,
            "beta_s": beta_s,
            "ekman": ekman,
            "u_bg": u_bg,
            "drag_low": drag_low,
            "diff": diff,
            "sponge_k": sponge_k,
            "t_adv": t_adv,
            "diab": diab,
            "topo": topo,
            "tend_damp": tend_damp,
        }

    def _grad(self, f: Tensor) -> tuple[Tensor, Tensor]:
        """Centered finite-difference horizontal gradient (df/dx, df/dy) in SI."""
        dfdx = torch.empty_like(f)
        dfdy = torch.empty_like(f)
        dx2 = 2.0 * self.grid.dx_m
        dy2 = 2.0 * self.grid.dy_m
        dfdx[..., 1:-1] = (f[..., 2:] - f[..., :-2]) / dx2
        dfdx[..., 0] = (f[..., 1] - f[..., 0]) / self.grid.dx_m
        dfdx[..., -1] = (f[..., -1] - f[..., -2]) / self.grid.dx_m
        dfdy[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / dy2
        dfdy[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / self.grid.dy_m
        dfdy[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / self.grid.dy_m
        return dfdx, dfdy

    def _lap(self, f: Tensor) -> Tensor:
        """5-point finite-difference Laplacian with zero-curvature edges."""
        out = torch.zeros_like(f)
        inv_dx2 = 1.0 / (self.grid.dx_m * self.grid.dx_m)
        inv_dy2 = 1.0 / (self.grid.dy_m * self.grid.dy_m)
        out[..., 1:-1, 1:-1] = (
            (f[..., 1:-1, 2:] - 2.0 * f[..., 1:-1, 1:-1] + f[..., 1:-1, :-2]) * inv_dx2
            + (f[..., 2:, 1:-1] - 2.0 * f[..., 1:-1, 1:-1] + f[..., :-2, 1:-1]) * inv_dy2
        )
        return out

    def _invert_elliptic(self, rhs: Tensor, shift: Tensor) -> Tensor:
        """Solve (lap - shift) * z = (f0 / g) * rhs using mirror-padded Neumann/DCT-like FFT."""
        rhs_z = rhs - rhs.mean(dim=(-2, -1), keepdim=True)
        rhs_t = rhs_z * self.sponge
        # Even mirror reflection eliminates periodic wrap-around jumps along all 4 boundaries
        rx = torch.cat((rhs_t, rhs_t.flip(-1)), dim=-1)
        rxy = torch.cat((rx, rx.flip(-2)), dim=-2)
        spec = torch.fft.rfft2(rxy)
        denom = -(self.k2_m + shift)
        inv = torch.where(denom.abs() > 1e-18, 1.0 / denom, torch.zeros_like(denom))
        z_spec = spec * inv * (self.f0 / GRAV) * self.spec_filt_m
        z_ext = torch.fft.irfft2(z_spec, s=(2 * self.grid.ny, 2 * self.grid.nx))
        return z_ext[..., : self.grid.ny, : self.grid.nx]

    def _geowind(self, z: Tensor, speed_cap: float = 70.0) -> tuple[Tensor, Tensor]:
        dzdx, dzdy = self._grad(z)
        inv_f = GRAV / self.f_field
        u = -inv_f * dzdy
        v = inv_f * dzdx
        spd = torch.sqrt(u * u + v * v + 1e-6)
        fac = torch.clamp(speed_cap / spd, max=1.0)
        return u * fac, v * fac

    def _tendency(
        self,
        z_u: Tensor,
        z_l: Tensor,
        t_c: Tensor,
        td_c: Tensor,
        z_u0: Tensor,
        z_l0: Tensor,
        t_c0: Tensor,
        td_c0: Tensor,
        p: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_u, v_u = self._geowind(z_u, speed_cap=70.0)
        u_l, v_l = self._geowind(z_l, speed_cap=45.0)
        u_l_eff = p["drag_low"] * u_l
        v_l_eff = p["drag_low"] * v_l

        # Relative vorticities on meridional-background-subtracted anomalies (avoids N/S edge jumps)
        z_u_anom = z_u - self.z_u_bg
        vort_u = (GRAV / self.f0) * self._lap(z_u_anom)
        vort_l = (GRAV / self.f0) * self._lap(z_l)
        stretch = (GRAV / self.f0) * p["lam2"] * (z_u_anom - z_l)

        q_u = vort_u - stretch
        q_l = vort_l + stretch

        # Add gentle background zonal advection (westerly jet steering)
        u_u_adv = u_u + p["u_bg"]
        u_l_adv = u_l_eff + 0.35 * p["u_bg"]

        dqu_dx, dqu_dy = self._grad(q_u)
        dql_dx, dql_dy = self._grad(q_l)
        dq_u = (
            -p["adv"] * (u_u_adv * dqu_dx + v_u * dqu_dy)
            - p["beta_s"] * self.beta_field * v_u
            - p["diff"] * self._lap(self._lap(q_u))
        )
        # Terrain vortex-compression forcing at lower layer
        dhdx, dhdy = self._grad(self.terrain_m)
        topo_term = -self.f0 * p["topo"] * (u_l_eff * dhdx + v_l_eff * dhdy)
        dq_l = (
            -p["adv"] * (u_l_adv * dql_dx + v_l_eff * dql_dy)
            - p["beta_s"] * self.beta_field * v_l
            - p["ekman"] * vort_l
            + topo_term
            - p["diff"] * self._lap(self._lap(q_l))
        )

        # Decouple into barotropic (Poisson) and baroclinic (Helmholtz) modes
        dq_bt = 0.5 * (dq_u + dq_l)
        dq_bc = 0.5 * (dq_u - dq_l)
        dz_bar = self._invert_elliptic(dq_bt, torch.zeros_like(p["lam2"]))
        dz_hat = self._invert_elliptic(dq_bc, 2.0 * p["lam2"])
        dz_u = dz_bar + dz_hat
        dz_l = dz_bar - dz_hat

        # Passive low-level temperature/moisture advection coupled to steering wind
        u_s = 0.55 * u_u + 0.45 * u_l_eff + 0.5 * p["u_bg"]
        v_s = 0.55 * v_u + 0.45 * v_l_eff
        dtdx, dtdy = self._grad(t_c)
        dtddx, dtddy = self._grad(td_c)
        # Couple thermal wind thickness tendency directly into low-level T tendency
        dt_thick = (2.0 * dz_hat) / THICK_COEFF * 0.15
        dt_c = -p["t_adv"] * (u_s * dtdx + v_s * dtdy) + dt_thick + p["diab"] * (t_c0 - t_c)
        dtd_c = -p["t_adv"] * (u_s * dtddx + v_s * dtddy) + p["diab"] * (td_c0 - td_c)

        # Outer sponge boundary damping + gentle interior radiative/synoptic damping
        damp = p["sponge_k"] * (1.0 - self.sponge) + p["tend_damp"]
        dz_u = dz_u - damp * (z_u - z_u0)
        dz_l = dz_l - damp * (z_l - z_l0)
        dt_c = dt_c - damp * (t_c - t_c0)
        dtd_c = dtd_c - damp * (td_c - td_c0)
        return dz_u, dz_l, dt_c, dtd_c

    def forward(
        self,
        z_u0: Tensor,
        z_l0: Tensor,
        t_c0: Tensor,
        td_c0: Tensor,
        leads: Sequence[int] | np.ndarray,
    ) -> dict[str, Tensor]:
        """Integrate from F00 through max(leads), returning state stacks at requested leads.

        Output dict tensors have shape (B, len(leads), ny, nx):
          mslp_hpa, z500_m, tv_bar_k, t_c, td_c, u500_ms, v500_ms, vort500
        """
        lead_list = [int(h) for h in leads]
        max_h = max(lead_list)
        want = {h: [] for h in lead_list}
        for i, h in enumerate(lead_list):
            want[h].append(i)

        p = self.physical_params()
        z_u, z_l, t_c, td_c = z_u0, z_l0, t_c0, td_c0
        snaps: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
        if 0 in want:
            snaps[0] = (z_u, z_l, t_c, td_c)

        dt = self.dt_s
        for hr in range(1, max_h + 1):
            for _ in range(self.steps_per_hour):
                # Heun / RK2 time integration for 2nd-order phase accuracy
                k1u, k1l, k1t, k1d = self._tendency(z_u, z_l, t_c, td_c, z_u0, z_l0, t_c0, td_c0, p)
                pu = (z_u + dt * k1u).clamp(4500.0, 6250.0)
                pl = (z_l + dt * k1l).clamp(-800.0, 700.0)
                pt = (t_c + dt * k1t).clamp(-65.0, 55.0)
                pd = (td_c + dt * k1d).clamp(-75.0, 40.0)
                k2u, k2l, k2t, k2d = self._tendency(pu, pl, pt, pd, z_u0, z_l0, t_c0, td_c0, p)
                z_u = (z_u + 0.5 * dt * (k1u + k2u)).clamp(4500.0, 6250.0)
                z_l = (z_l + 0.5 * dt * (k1l + k2l)).clamp(-800.0, 700.0)
                t_c = (t_c + 0.5 * dt * (k1t + k2t)).clamp(-65.0, 55.0)
                td_c = (td_c + 0.5 * dt * (k1d + k2d)).clamp(-75.0, 40.0)
            if hr in want:
                snaps[hr] = (z_u, z_l, t_c, td_c)

        # Assemble requested leads in exact input order
        z_us = torch.stack([snaps[h][0] for h in lead_list], dim=1)
        z_ls = torch.stack([snaps[h][1] for h in lead_list], dim=1)
        t_cs = torch.stack([snaps[h][2] for h in lead_list], dim=1)
        td_cs = torch.stack([snaps[h][3] for h in lead_list], dim=1)
        mslp = (1013.25 + (z_ls - Z_REF_1000) / HPA_TO_Z1000).clamp(930.0, 1060.0)
        tv_bar = (z_us - z_ls) / THICK_COEFF
        u500, v500 = self._geowind(z_us, speed_cap=75.0)
        vort500 = (GRAV / self.f0) * self._lap(z_us) * 1.0e5  # 10^-5 s^-1
        return {
            "mslp_hpa": mslp,
            "z500_m": z_us,
            "tv_bar_k": tv_bar,
            "t_c": t_cs,
            "td_c": td_cs,
            "u500_ms": u500,
            "v500_ms": v500,
            "vort500": vort500,
        }


def extract_station_features(
    traj: dict[str, Tensor],
    sample_cfg: dict[str, Tensor],
) -> Tensor:
    """Sample 8 dynamical trajectory channels at station locations: (B, T, N_sites, 8)."""
    mslp = sample_at_sites(traj["mslp_hpa"], sample_cfg)
    d_mslp = mslp - mslp[:, :1]
    z500 = sample_at_sites(traj["z500_m"], sample_cfg)
    d_z500 = z500 - z500[:, :1]
    t_c = sample_at_sites(traj["t_c"], sample_cfg)
    td_c = sample_at_sites(traj["td_c"], sample_cfg)
    u500 = sample_at_sites(traj["u500_ms"], sample_cfg)
    vort = sample_at_sites(traj["vort500"], sample_cfg)
    return torch.stack((mslp, d_mslp, z500, d_z500, t_c, td_c, u500, vort), dim=-1)
