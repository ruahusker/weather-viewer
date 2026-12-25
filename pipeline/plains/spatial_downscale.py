"""3DEP terrain-aware spatial downscaler for off-airport temperature & dew point.

Directly targets the ASOS-to-USCRN generalization gap by combining static USGS
3DEP topographic structure (elevation delta, 6 km and 24 km Topographic Position
Index, local relief/roughness, slope/aspect, distance to nearest input station)
with FART's own interpolated surface fields, local vertical lapse rate,
neighbor forecast spread, and solar geometry.

No USCRN observations, site IDs, or NWP products ever enter training or inputs.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.spatial import cKDTree
from torch import Tensor, nn

VERSION = 1
K_NEIGHBORS = 12
LIMIT_T = 8.0   # bounded temperature residual (°F)
LIMIT_TD = 8.0  # bounded dew-point residual (°F)

# Feature vector layout (all normalized, finite):
#  0..8  : base interpolated [T, Td, u, v, speed, peak, mslp, sky, vis]
#  9..10 : base sigma, lapse_925_or_dz_proxy (dz_m / 100)
# 11..16 : 3DEP [elev_m, dz_m, tpi_6km, tpi_24km, rough_9km, rough_24km]
# 17..19 : 3DEP [slope_x, slope_y, slope_mag]
# 20..21 : station density [log1p(d_min_km), log1p(d_mean_km)]
# 22..25 : neighbor forecast spread [std(T), std(Td), dz_weighted_T_slope, min_max_T]
# 26..30 : solar [sin(local_h), cos(local_h), sin(doy), cos(doy), mixing_proxy]
# 31..33 : lead [lead/60, log1p(lead)/4, exp(-lead/6)]
# 34..37 : interactions [tpi_6km * calm_night, dz_100m * clear_sky, rough_9km * calm, tpi_24km * solar]
FEATURES = 38


def compute_terrain_descriptors(elev: np.ndarray, spacing_m: float = 3000.0) -> dict[str, np.ndarray]:
    """Compute static USGS 3DEP topographic indices (zero weather data).

    Returns float32 rasters matching ``elev.shape``:
      tpi_6km, tpi_24km, rough_9km, rough_24km, slope_x, slope_y, slope_mag
    """
    z = np.nan_to_num(elev.astype(np.float32), nan=0.0)
    # 6 km radius ~ sigma=2 px; 24 km radius ~ sigma=8 px (at 3 km spacing)
    s6 = max(1.0, 6000.0 / spacing_m)
    s24 = max(2.0, 24000.0 / spacing_m)
    tpi_6 = (z - gaussian_filter(z, sigma=s6, mode="nearest")).astype(np.float32)
    tpi_24 = (z - gaussian_filter(z, sigma=s24, mode="nearest")).astype(np.float32)

    def _local_std(win_m: float) -> np.ndarray:
        k = max(3, int(round(win_m / spacing_m)))
        mu = uniform_filter(z, size=k, mode="nearest")
        mu2 = uniform_filter(z * z, size=k, mode="nearest")
        return np.sqrt(np.maximum(0.0, mu2 - mu * mu)).astype(np.float32)

    rough_9 = _local_std(9000.0)
    rough_24 = _local_std(24000.0)
    dy, dx = np.gradient(z, spacing_m)
    slope_mag = np.hypot(dx, dy).astype(np.float32)
    return {
        "tpi_6km": tpi_6,
        "tpi_24km": tpi_24,
        "rough_9km": rough_9,
        "rough_24km": rough_24,
        "slope_x": dx.astype(np.float32),
        "slope_y": dy.astype(np.float32),
        "slope_mag": slope_mag,
    }


def build_station_terrain_table(
    coords_xy_km: np.ndarray,
    elev_m: np.ndarray,
    tpi6: np.ndarray,
    tpi24: np.ndarray,
    rough9: np.ndarray,
    rough24: np.ndarray,
    slopex: np.ndarray,
    slopey: np.ndarray,
    slopem: np.ndarray,
    ref_xy_km: np.ndarray,
    ref_elev_m: np.ndarray,
    *,
    skip_self: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute K-neighbor indices, normalized weights, and static terrain vectors.

    Returns:
      nb_idx     : (M, K_NEIGHBORS) int32 indices into ref stations
      nb_weights : (M, K_NEIGHBORS) float32 inverse-distance weights summing to 1
      static_vec : (M, 11) float32 [elev/1000, dz/100, tpi6/100, tpi24/100, r9/100,
                                     r24/100, sx*100, sy*100, sm*100, log1p(dmin), log1p(dmean)]
    """
    k_q = K_NEIGHBORS + int(skip_self)
    dist, idx = cKDTree(ref_xy_km).query(coords_xy_km, k=k_q)
    if skip_self:
        dist, idx = dist[:, 1:], idx[:, 1:]
    scale = np.maximum(dist[:, -1:], 1.0)
    r = dist / scale
    w = ((1.0 - r * r) ** 2) / (r * r + 0.04)
    w = (w / np.maximum(w.sum(axis=1, keepdims=True), 1.0e-8)).astype(np.float32)

    mean_ref_elev = (w * ref_elev_m[idx]).sum(axis=1)
    dz = elev_m - mean_ref_elev
    static = np.column_stack(
        (
            elev_m / 1000.0,
            np.clip(dz / 100.0, -6.0, 6.0),
            np.clip(tpi6 / 100.0, -5.0, 5.0),
            np.clip(tpi24 / 100.0, -5.0, 5.0),
            np.clip(rough9 / 100.0, 0.0, 6.0),
            np.clip(rough24 / 100.0, 0.0, 6.0),
            np.clip(slopex * 100.0, -5.0, 5.0),
            np.clip(slopey * 100.0, -5.0, 5.0),
            np.clip(slopem * 100.0, 0.0, 6.0),
            np.log1p(dist[:, 0].clip(0.0, 500.0)),
            np.log1p(dist.mean(axis=1).clip(0.0, 500.0)),
        )
    ).astype(np.float32)
    return idx.astype(np.int32), w, static


def assemble_features(
    base_pred: np.ndarray,
    nb_temp: np.ndarray,
    nb_dew: np.ndarray,
    nb_elev_m: np.ndarray,
    nb_w: np.ndarray,
    static_vec: np.ndarray,
    lon_deg: np.ndarray,
    valid_hour: np.ndarray,
    lead_h: np.ndarray,
) -> np.ndarray:
    """Build (N, FEATURES) input matrix for SpatialDownscaler.

    base_pred: (N, >=10) FART interpolated fields [T, Td, u, v, speed, peak, mslp, sky, vis, sigma, ...]
    nb_temp  : (N, K) neighbor temperatures (°F)
    nb_dew   : (N, K) neighbor dew points (°F)
    nb_elev_m: (N, K) neighbor elevations (m)
    nb_w     : (N, K) neighbor weights summing to 1
    static_vec: (N, 11) from build_station_terrain_table
    """
    n = len(base_pred)
    t_mean = (nb_w * nb_temp).sum(axis=1)
    td_mean = (nb_w * nb_dew).sum(axis=1)
    t_std = np.sqrt(np.maximum(0.0, (nb_w * (nb_temp - t_mean[:, None]) ** 2).sum(axis=1)))
    td_std = np.sqrt(np.maximum(0.0, (nb_w * (nb_dew - td_mean[:, None]) ** 2).sum(axis=1)))
    t_span = np.ptp(nb_temp, axis=1)

    # Local empirical lapse rate from the neighbor cloud (F/100m), regularized.
    dz_nb = (nb_elev_m - (nb_w * nb_elev_m).sum(axis=1, keepdims=True)) / 100.0
    dt_nb = nb_temp - t_mean[:, None]
    cov = (nb_w * dz_nb * dt_nb).sum(axis=1)
    var = (nb_w * dz_nb * dz_nb).sum(axis=1) + 0.5
    local_lapse = np.clip(cov / var, -2.5, 2.5)

    local_h = ((valid_hour + lon_deg / 15.0) % 24.0) * (2.0 * math.pi / 24.0)
    doy = valid_hour * (2.0 * math.pi / (24.0 * 365.2425))
    calm = np.clip(1.0 - base_pred[:, 4] / 12.0, 0.0, 1.0)
    clear = np.clip(1.0 - base_pred[:, 7] / 100.0, 0.0, 1.0)
    calm_night = calm * clear * np.clip(-np.cos(local_h - 0.5), 0.0, 1.0)
    solar_day = clear * np.clip(np.cos(local_h - 0.5), 0.0, 1.0)

    lead_f = lead_h.astype(np.float32)
    b = base_pred[:, :10].astype(np.float32)
    x = np.column_stack(
        (
            b[:, 0] / 50.0,
            b[:, 1] / 50.0,
            b[:, 2] / 15.0,
            b[:, 3] / 15.0,
            b[:, 4] / 15.0,
            b[:, 5] / 20.0,
            b[:, 6] / 20.0,
            b[:, 7] / 100.0,
            b[:, 8] / 10.0,
            b[:, 9] / 5.0,
            local_lapse,
            static_vec,
            np.clip(t_std / 5.0, 0.0, 4.0),
            np.clip(td_std / 5.0, 0.0, 4.0),
            np.clip(t_span / 15.0, 0.0, 4.0),
            np.clip(local_lapse * static_vec[:, 1] / 5.0, -3.0, 3.0),
            np.sin(local_h),
            np.cos(local_h),
            np.sin(doy),
            np.cos(doy),
            calm * clear,
            lead_f / 60.0,
            np.log1p(lead_f) / 4.0,
            np.exp(-lead_f / 6.0),
            static_vec[:, 2] * calm_night,
            static_vec[:, 1] * clear,
            static_vec[:, 4] * calm,
            static_vec[:, 3] * solar_day,
        )
    ).astype(np.float32)
    if x.shape != (n, FEATURES):
        raise ValueError(f"Expected ({n}, {FEATURES}), got {x.shape}")
    return np.nan_to_num(x, nan=0.0, posinf=5.0, neginf=-5.0)


class SpatialDownscaler(nn.Module):
    """Bounded residual MLP predicting (dT, dTd) corrections to interpolated FART fields."""

    def __init__(self, in_dim: int = FEATURES, width: int = 96, dropout: float = 0.12) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.dropout = dropout
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        z = ((x - self.center) * self.scale).clamp(-6.0, 6.0)
        raw = self.net(z)
        dt = LIMIT_T * torch.tanh(raw[:, 0] / LIMIT_T)
        dtd = LIMIT_TD * torch.tanh(raw[:, 1] / LIMIT_TD)
        return torch.stack((dt, dtd), dim=-1)


def apply_correction(base_t: np.ndarray, base_td: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply bounded (dT, dTd) correction while preserving Td <= T."""
    t_out = base_t + np.clip(delta[:, 0], -LIMIT_T, LIMIT_T)
    td_out = np.minimum(t_out, base_td + np.clip(delta[:, 1], -LIMIT_TD, LIMIT_TD))
    return t_out.astype(np.float32), td_out.astype(np.float32)


def save_checkpoint(model: SpatialDownscaler, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": VERSION,
            "in_dim": model.in_dim,
            "width": model.width,
            "dropout": model.dropout,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> tuple[SpatialDownscaler, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["version"] != VERSION:
        raise ValueError("Incompatible SpatialDownscaler checkpoint")
    model = SpatialDownscaler(obj["in_dim"], obj["width"], obj["dropout"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]
