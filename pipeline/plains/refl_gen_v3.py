"""Handoff-free continuous F01-F60 reflectivity generator (`ReflSharpNetV3`).

Upgrades `ReflSharpNetV2` (`r32`/`r33`) with:
  - 1h/3h dual-rate `NeuralAtmos-v3` 3D atmospheric physics (`F00..F18` at 1h,
    `F21..F66` at 3h; 38 ocean buoys, raw GOES ABI, F00 NEXRAD, NOAA-20/21 ATMS).
  - Offshore-capable pure-3D synoptic anchor (`marshall_palmer_anchor_v3`) so
    coherent synoptic moisture/lift systems (Pacific NW & East Coast offshore
    lows) generate crisp radar support even where inland station PoP fades out,
    while keeping dry/clear air strictly at `CLEAR_DBZ` (-32 dBZ).

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import Tensor

from .refl_gen import (
    CLEAR_DBZ,
    CLEAR_VAL,
    DBZ_SCALE,
    MAX_DBZ,
    MIN_DBZ,
    TILE,
    AdvectedNoise,
    _hann2d,
    despeckle_output_dbz,
    norm_to_dbz,
    smooth_prior_from_env,
)
from .refl_gen_v2 import (
    ATMOS_PHYS_KEYS,
    COND_V2_CH,
    ReflFlowNetV2,
    ReflSharpNetV2,
    SCALAR_V2_DIM,
    TileRunV2Stats,
    advect_f00_radar,
    build_cond_channels_v2,
    make_scalar_cond_v2,
    radar_decay_weight,
)

VERSION_V3 = "refl-gen-v3"
# 35 knots: exact 1h steps F00..F18 + 3h steps F21..F66 matching NeuralAtmos-v3.
KNOT_LEADS_PHYS_V3: tuple[int, ...] = tuple(range(0, 19)) + tuple(range(21, 67, 3))


def interp_phys_knots(
    phys_traj: np.ndarray,
    knot_leads: Sequence[int],
    lead_h: float,
) -> np.ndarray:
    """Piecewise-linear interpolation over monotonic `knot_leads`.

    Exact lookup at integer hours `0..18` when `knot_leads` uses 1h early knots,
    and linear interpolation between adjacent 3h knots past F18.
    """
    n_k = len(knot_leads)
    if phys_traj.shape[0] != n_k or n_k == 0:
        raise ValueError(f"Expected {n_k} physics knots, got {phys_traj.shape[0]}")
    h = float(lead_h)
    if h <= float(knot_leads[0]):
        return phys_traj[0].astype(np.float32)
    if h >= float(knot_leads[-1]):
        return phys_traj[-1].astype(np.float32)
    for i in range(n_k - 1):
        h0 = float(knot_leads[i])
        h1 = float(knot_leads[i + 1])
        if h <= h1:
            if h == h0:
                return phys_traj[i].astype(np.float32)
            if h == h1:
                return phys_traj[i + 1].astype(np.float32)
            w = (h - h0) / max(1.0e-6, h1 - h0)
            return ((1.0 - w) * phys_traj[i].astype(np.float32) + w * phys_traj[i + 1].astype(np.float32)).astype(np.float32)
    return phys_traj[-1].astype(np.float32)


def marshall_palmer_anchor_v3(cond: Tensor) -> Tensor:
    """Marshall-Palmer + pure-3D offshore synoptic reflectivity anchor in [0, 58/65].

    Strictly zero in dry/clear air while allowing strong coherent synoptic
    moisture + lift (from `NeuralAtmos-v3` 3D fields) to anchor offshore storm
    precip even where surface-station PoP/rate interpolate toward zero.
    """
    pop = cond[:, 5:6].clamp(0.0, 1.0)
    pr_log = cond[:, 6:7].clamp(0.0, 1.5)
    th = cond[:, 7:8].clamp(0.0, 1.0)
    wet_p = cond[:, 14:15].clamp(0.0, 1.0)
    sat85 = cond[:, 15:16].clamp(0.0, 1.0)
    mfc_850 = cond[:, 20:21]
    fronto_850 = cond[:, 21:22]
    mfc_925 = cond[:, 22:23]

    rate_inh = (torch.expm1(pr_log * 3.0) / 10.0).clamp(0.0, 8.0)
    r_mmh = (rate_inh * 25.4) / pop.clamp_min(0.12)
    z_mp = 200.0 * r_mmh.clamp_min(1.0e-3).pow(1.6)
    dbz_mp = (10.0 * torch.log10(z_mp.clamp_min(1.0))).clamp(0.0, 52.0)

    wet_gate = ((pop - 0.08) / 0.42).clamp(0.0, 1.0)
    atmo_gate = torch.maximum(wet_gate, ((wet_p - 0.30) / 0.45).clamp(0.0, 1.0) * (rate_inh > 2.0e-3).float())
    dbz_mp_env = (atmo_gate * dbz_mp + th * 10.0 * (pop + 0.15).clamp(0.0, 1.0)).clamp(0.0, 58.0)

    # Offshore-capable pure-3D synoptic anchor (strictly 0 when wet_p <= 0.50 or sat85 <= 0.55)
    syn_wet = ((wet_p - 0.50) / 0.35).clamp(0.0, 1.0)
    syn_sat = ((sat85 - 0.55) / 0.35).clamp(0.0, 1.0)
    syn_lift = 0.5 + 0.5 * torch.clamp(torch.maximum(mfc_850, mfc_925) + 0.5 * fronto_850, -1.0, 1.0)
    dbz_syn = (syn_wet * syn_sat * (14.0 + 20.0 * syn_wet * syn_lift)).clamp(0.0, 36.0)

    dbz_env = torch.maximum(dbz_mp_env, dbz_syn).clamp(0.0, 58.0)
    return torch.where(dbz_env >= MIN_DBZ, dbz_env / DBZ_SCALE, torch.zeros_like(dbz_env))


def continuous_anchor_v3(cond: Tensor) -> Tensor:
    """Smoothly blend advected F00 NEXRAD into V3 offshore-capable anchor across F01..F60."""
    r_adv = cond[:, 0:1].clamp(0.0, MAX_DBZ / DBZ_SCALE)
    w_adv = cond[:, 4:5].clamp(0.0, 1.0)
    w_anc = torch.clamp(w_adv * 1.15, 0.0, 0.95)
    mp_norm = marshall_palmer_anchor_v3(cond)
    return w_anc * r_adv + (1.0 - w_anc) * mp_norm


def continuous_support_v3(cond: Tensor) -> Tensor:
    """Purely continuous echo support in [0, 1] across ALL F01..F60 using V3 anchor."""
    r_adv = cond[:, 0:1]
    r_mean = cond[:, 1:2]
    w_adv = cond[:, 4:5].clamp(0.0, 1.0)
    pop = cond[:, 5:6]
    rate = cond[:, 6:7]
    wet_p = cond[:, 14:15]
    sat85 = cond[:, 15:16]
    mfc_850 = cond[:, 20:21]
    fronto_850 = cond[:, 21:22]
    mfc_925 = cond[:, 22:23]

    rad_raw = torch.maximum((r_adv * DBZ_SCALE - 6.0) / 8.0, (r_mean - 0.030) / 0.040).clamp(0.0, 1.0)
    rad_sup = rad_raw * torch.clamp(w_adv * 1.45, 0.0, 1.0)

    rate_floor = 0.028 + 0.012 * ((0.14 - pop) / 0.05).clamp(0.0, 1.0)
    rain_frac = ((rate - rate_floor) / (0.052 - rate_floor)).clamp(0.0, 1.0)
    pop_frac = ((pop - 0.14) / 0.08).clamp(0.0, 1.0)
    env_prior_frac = ((marshall_palmer_anchor_v3(cond) * DBZ_SCALE - 6.0) / 8.0).clamp(0.0, 1.0)
    frac = torch.maximum(rad_sup, torch.maximum(pop_frac, torch.maximum(rain_frac, env_prior_frac))).clamp(0.0, 1.0)

    adj = (
        0.14 * ((wet_p - 0.30) / 0.25).clamp(-1.0, 1.0)
        + 0.10 * ((sat85 - 0.45) / 0.30).clamp(-1.0, 1.0)
        + 0.08 * torch.clamp(torch.maximum(mfc_850, mfc_925) + 0.5 * fronto_850, -1.0, 1.0)
    )
    frac = (frac + adj * (4.0 * frac * (1.0 - frac))).clamp(0.0, 1.0)
    strong_atmo = ((wet_p - 0.45) / 0.25).clamp(0.0, 1.0) * ((sat85 - 0.45) / 0.25).clamp(0.0, 1.0)
    frac = torch.maximum(frac, strong_atmo).clamp(0.0, 1.0)
    return frac.square() * (3.0 - 2.0 * frac)


def apply_dry_guardrail_v3(x_norm: Tensor, cond: Tensor, support: Tensor | None = None) -> Tensor:
    """Smooth dry-air guardrail retaining exact CLEAR_VAL sentinel."""
    if support is None:
        support = continuous_support_v3(cond)
    x = x_norm.clamp(CLEAR_VAL, MAX_DBZ / DBZ_SCALE)
    contrast = ((x * DBZ_SCALE - 16.0) / 14.0).clamp(-1.0, 1.0)
    weight = (support + 0.75 * contrast * support * (1.0 - support)).clamp(0.0, 1.0)
    return torch.where(support > 1.0e-4, x * weight, torch.full_like(x, CLEAR_VAL))


class ReflFlowNetV3(ReflFlowNetV2):
    """4-step Conditional Rectified Flow teacher with V3 offshore synoptic anchor."""

    @staticmethod
    def base_anchor(cond: Tensor) -> Tensor:
        return continuous_anchor_v3(cond)

    @torch.inference_mode()
    def sample_flow(
        self,
        cond: Tensor,
        scalar: Tensor,
        z0: Tensor | None = None,
        steps: int = 4,
        noise_scale: float = 0.60,
        use_heun: bool = True,
        support: Tensor | None = None,
    ) -> Tensor:
        if z0 is None:
            z0 = torch.randn((cond.size(0), 1, cond.size(2), cond.size(3)), device=cond.device, dtype=cond.dtype)
        x = self.base_anchor(cond) + noise_scale * z0
        dt = 1.0 / float(steps)
        bsz = cond.size(0)
        for s in range(steps):
            t0 = torch.full((bsz,), s * dt, device=cond.device, dtype=cond.dtype)
            v0 = self.forward(x, t0, cond, scalar)
            x_e = x + dt * v0
            if use_heun and s < steps - 1:
                t1 = torch.full((bsz,), (s + 1) * dt, device=cond.device, dtype=cond.dtype)
                v1 = self.forward(x_e, t1, cond, scalar)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x_e
        return apply_dry_guardrail_v3(x, cond, support)


class ReflSharpNetV3(ReflSharpNetV2):
    """Single-step continuous F01-F60 storm-scale reflectivity network (V3)."""

    def _base_anchor(self, cond: Tensor) -> Tensor:
        return continuous_anchor_v3(cond)

    @torch.inference_mode()
    def sample(
        self,
        cond: Tensor,
        scalar: Tensor,
        z0: Tensor | None = None,
        noise_scale: float = 0.60,
        *,
        support: Tensor | None = None,
    ) -> Tensor:
        if z0 is None:
            z0 = torch.randn((cond.size(0), 1, cond.size(2), cond.size(3)), device=cond.device, dtype=cond.dtype)
        return apply_dry_guardrail_v3(self.forward(z0, cond, scalar, noise_scale=noise_scale), cond, support)


def run_conus_tiles_v3(
    model: ReflSharpNetV3,
    cond_full: np.ndarray,
    scalar: np.ndarray,
    z0_full: np.ndarray,
    *,
    tile: int = TILE,
    stride: int = 96,
    batch_size: int = 12,
    noise_scale: float = 0.60,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, TileRunV2Stats]:
    """Run overlapping tiles seamlessly over full (H, W) CONUS grid with V3 support."""
    _, h, w = cond_full.shape
    pad_h = max(0, (math.ceil(max(0, h - tile) / stride) * stride + tile) - h)
    pad_w = max(0, (math.ceil(max(0, w - tile) / stride) * stride + tile) - w)
    hp, wp = h + pad_h, w + pad_w

    support = continuous_support_v3(torch.from_numpy(cond_full)[None])[0, 0].numpy()
    support_p = np.pad(support, ((0, pad_h), (0, pad_w)), mode="edge")
    cond_p = np.pad(cond_full, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")
    z0_p = np.pad(z0_full, ((0, pad_h), (0, pad_w)), mode="wrap")

    win = _hann2d(tile)
    acc = np.zeros((hp, wp), dtype=np.float32)
    wacc = np.zeros((hp, wp), dtype=np.float32)
    stats = TileRunV2Stats()

    coords = []
    for y in range(0, hp - tile + 1, stride):
        for x in range(0, wp - tile + 1, stride):
            stats.total_tiles += 1
            if not (support_p[y : y + tile, x : x + tile] > 1.0e-4).any():
                continue
            coords.append((y, x))
    stats.active_tiles = len(coords)

    if coords:
        model.eval()
        sc_t = torch.from_numpy(scalar.astype(np.float32)).to(device)
        for i in range(0, len(coords), batch_size):
            batch_xy = coords[i : i + batch_size]
            cb = torch.from_numpy(np.stack([cond_p[:, y : y + tile, x : x + tile] for y, x in batch_xy])).to(device)
            zb = torch.from_numpy(np.stack([z0_p[y : y + tile, x : x + tile][None] for y, x in batch_xy])).to(device)
            wb = torch.from_numpy(np.stack([support_p[y : y + tile, x : x + tile] for y, x in batch_xy]))[:, None].to(device)
            sb = sc_t.unsqueeze(0).expand(len(batch_xy), -1)
            out_np = model.sample(cb, sb, z0=zb, noise_scale=noise_scale, support=wb).squeeze(1).cpu().numpy()
            for (y, x), patch in zip(batch_xy, out_np, strict=True):
                acc[y : y + tile, x : x + tile] += patch * win
                wacc[y : y + tile, x : x + tile] += win

    out_norm = np.where(wacc > 1.0e-5, acc / np.maximum(wacc, 1.0e-5), CLEAR_VAL)[:h, :w]
    return norm_to_dbz(out_norm), stats


class ReflGenV3Companion:
    """Verified handoff-free F01-F60 companion driven by `NeuralAtmos-v3` 1h/3h physics."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder, info: dict, report: dict, *, seed: int) -> None:
        from .domain import mask as domain_mask
        from .observations import LEVELS

        self.folder = Path(folder)
        self.info = info
        self.report = report
        cfg = json.loads((self.folder / "config.json").read_text())
        widths = tuple(int(v) for v in cfg.get("widths", (28, 56, 84, 112)))
        self.noise_scale = float(cfg.get("noise_scale", 0.60))
        self.rho = float(cfg.get("rho", 0.88))
        self.stride = int(cfg.get("stride", 96))
        self.batch_size = int(cfg.get("batch_size", 12))

        self.model = ReflSharpNetV3(widths=widths)
        ckpt = torch.load(self.folder / "sharp_v3_best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError("Non-finite ReflSharpNetV3 checkpoint")
        self.model.eval().to(memory_format=torch.channels_last).requires_grad_(False)

        self.mask = domain_mask()
        self.my, self.mx = np.nonzero(self.mask)
        self.height, self.width = self.mask.shape
        self.noise = AdvectedNoise(seed=int(seed), height=self.height, width=self.width)
        self.i700 = LEVELS.index(700)
        self._f00_adv_dbz: np.ndarray | None = None
        self._na3_phys_traj: np.ndarray | None = None
        self._na3_knot_leads: tuple[int, ...] = KNOT_LEADS_PHYS_V3
        self._na3_mx: np.ndarray | None = None
        self._na3_my: np.ndarray | None = None
        self.stats: dict[str, dict] = {}

    def set_na3_physics(
        self,
        phys_traj: np.ndarray,
        na3_grid,
        *,
        knot_leads: Sequence[int] = KNOT_LEADS_PHYS_V3,
    ) -> None:
        """Register precomputed `(K, 14, NY, NX)` `NeuralAtmos-v3` 1h/3h physics fields."""
        from .domain import grid as domain_grid

        leads_t = tuple(int(h) for h in knot_leads)
        if phys_traj.shape[0] != len(leads_t):
            raise ValueError(f"Expected {len(leads_t)} physics knots, got {phys_traj.shape[0]}")
        lon_2d, lat_2d = domain_grid()
        col, row = na3_grid.project(lon_2d, lat_2d)
        self._na3_mx = np.clip(col, 0.0, float(na3_grid.nx - 1)).astype(np.float32)
        self._na3_my = np.clip(row, 0.0, float(na3_grid.ny - 1)).astype(np.float32)
        self._na3_phys_traj = np.asarray(phys_traj, dtype=np.float16)
        self._na3_knot_leads = leads_t

    def seed_f00_radar(self, f00_dbz_vec: np.ndarray) -> None:
        """Initialize the continuously advected F00 live NEXRAD composite mosaic."""
        arr = np.full((self.height, self.width), CLEAR_DBZ, dtype=np.float32)
        arr[self.my, self.mx] = np.nan_to_num(f00_dbz_vec, nan=CLEAR_DBZ).astype(np.float32, copy=False)
        self._f00_adv_dbz = arr

    def apply(
        self,
        h: int,
        now: int,
        weather: np.ndarray,
        upper: np.ndarray,
        atmos_phys_vec: dict[str, np.ndarray] | None = None,
        *,
        precip_rate: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return continuous sharp reflectivity (dBZ) on active CONUS cells for any F01..F60."""
        from .observations import instant

        if not self.FIRST <= h <= self.LAST:
            raise ValueError(f"Unsupported ReflGenV3 lead hour: {h}")

        shape = (self.height, self.width)

        def _scatter(vals: np.ndarray, fill: float = 0.0) -> np.ndarray:
            arr = np.full(shape, fill, dtype=np.float32)
            arr[self.my, self.mx] = np.nan_to_num(vals, nan=fill).astype(np.float32, copy=False)
            return arr

        t_f = _scatter(weather[:, 0], 55.0)
        td_f = _scatter(weather[:, 1], 45.0)
        u10 = _scatter(weather[:, 2], 0.0)
        v10 = _scatter(weather[:, 3], 0.0)
        mslp = _scatter(weather[:, 6], 1013.25)
        pop = _scatter(np.clip(weather[:, 10], 0.0, 1.0), 0.0)
        rate_vec = weather[:, 10] * weather[:, 11] if precip_rate is None else precip_rate
        rate = _scatter(np.clip(rate_vec, 0.0, 8.0), 0.0)
        th = _scatter(np.clip(weather[:, 13], 0.0, 1.0), 0.0)

        u700_kt = _scatter(upper[:, self.i700, 2], 10.0)
        v700_kt = _scatter(upper[:, self.i700, 3], 0.0)
        u_cells = np.clip(u700_kt * (1.852 / 3.0), -12.0, 12.0)
        v_cells = np.clip(-v700_kt * (1.852 / 3.0), -12.0, 12.0)

        if self._f00_adv_dbz is None:
            self._f00_adv_dbz = smooth_prior_from_env(pop, rate, th)
        else:
            self._f00_adv_dbz = advect_f00_radar(self._f00_adv_dbz, u_cells, v_cells)

        z_field = self.noise.step(u_cells, v_cells, rho=self.rho)
        if atmos_phys_vec is not None:
            atmos_2d = {k: _scatter(v, 0.0) for k, v in atmos_phys_vec.items() if k in ATMOS_PHYS_KEYS}
        elif self._na3_phys_traj is not None and self._na3_mx is not None and self._na3_my is not None:
            p_interp = interp_phys_knots(self._na3_phys_traj, self._na3_knot_leads, float(h))
            atmos_2d = {
                key: cv2.remap(
                    np.ascontiguousarray(p_interp[ci], dtype=np.float32),
                    self._na3_mx, self._na3_my,
                    interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                for ci, key in enumerate(ATMOS_PHYS_KEYS)
            }
        else:
            atmos_2d = {}

        dt = instant(int(now) + int(h))
        sc = make_scalar_cond_v2(h, float(dt.hour), float(dt.timetuple().tm_yday))
        cond_full = build_cond_channels_v2(
            self._f00_adv_dbz, h, pop, rate, th, t_f, td_f, u10, v10, mslp, atmos_2d,
        )
        out_2d, run_stats = run_conus_tiles_v3(
            self.model, cond_full, sc, z_field,
            stride=self.stride, batch_size=self.batch_size,
            noise_scale=self.noise_scale, device="cpu",
        )
        out_2d = despeckle_output_dbz(out_2d, min_area=12, keep_peak_dbz=22.0)
        out = np.around(out_2d[self.my, self.mx], 2).astype(np.float32)
        out = np.where(out >= MIN_DBZ, np.clip(out, MIN_DBZ, MAX_DBZ), CLEAR_DBZ).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite ReflGenV3 output at F{h:02d}")
        self.stats[str(h)] = {
            "active_tiles": int(run_stats.active_tiles),
            "total_tiles": int(run_stats.total_tiles),
            "w_adv": round(radar_decay_weight(h), 4),
            "ge20": int((out >= 20.0).sum()),
            "ge35": int((out >= 35.0).sum()),
            "ge45": int((out >= 45.0).sum()),
        }
        return out

    def summary(self) -> dict:
        if not self.stats:
            return {}
        return {
            "version": VERSION_V3,
            "hours": len(self.stats),
            "has_na3_phys": self._na3_phys_traj is not None,
            "avg_active_tiles": round(float(np.mean([v["active_tiles"] for v in self.stats.values()])), 1),
            "max_ge35": int(max(v["ge35"] for v in self.stats.values())),
            "max_ge45": int(max(v["ge45"] for v in self.stats.values())),
        }


__all__ = [
    "ATMOS_PHYS_KEYS",
    "COND_V2_CH",
    "KNOT_LEADS_PHYS_V3",
    "ReflFlowNetV3",
    "ReflGenV3Companion",
    "ReflSharpNetV3",
    "SCALAR_V2_DIM",
    "VERSION_V3",
    "apply_dry_guardrail_v3",
    "continuous_anchor_v3",
    "continuous_support_v3",
    "interp_phys_knots",
    "marshall_palmer_anchor_v3",
    "run_conus_tiles_v3",
]
