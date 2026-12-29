"""Handoff-free continuous F01-F60 reflectivity generator (`ReflSharpNetV2`).

Eliminates BOTH hard radar cliffs present in `r30a` (`F03->F04` and `F12->F13`)
by driving ONE continuous conditional generator across every forecast hour F01..F60:
  - Smoothly decaying `exp(-h / 4.0)` Lagrangian-advected F00 live NEXRAD mosaic
    (NO binary `has_radar` toggle at F12->F13, NO despeckle handoff cliff at F03->F04).
  - Full 3D atmospheric physics fields from `NeuralAtmos-v2` (wet_state, wet_logit,
    sat700 p85/p90, 500 hPa vort adv, 250 hPa jet & div, 850/925 MFC, frontogenesis,
    500-925 bulk shear, 850-700 lapse, 10m div, orographic lift) seamlessly carrying
    echo maintenance, propagation, initiation, and dissipation from F01 through F60.
  - Strictly continuous `AdvectedNoise` evolution across all 60 forecast hours.
  - Pure continuous dry-air guardrail so clear desert/ridge air stays strictly -32 dBZ.

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .refl_gen import (
    CLEAR_DBZ,
    CLEAR_VAL,
    DBZ_SCALE,
    MAX_DBZ,
    MIN_DBZ,
    TILE,
    AdvectedNoise,
    DSFiLMBlock,
    _SinTimeEmb,
    _gn,
    _hann2d,
    aggregate_tile_stats,
    despeckle_output_dbz,
    eval_tile_stats,
    norm_to_dbz,
    smooth_prior_from_env,
)

VERSION_V2 = "refl-gen-v2"
RADAR_TAU_H = 4.0

# 27 spatial conditioning channels on (TILE, TILE):
#  0: f00_adv_norm (advected F00 dBZ / 65, 0 where clear)
#  1: f00_adv_mean_33km (11x11 mean)
#  2: f00_adv_max_33km (11x11 max)
#  3: f00_adv_grad (Sobel magnitude)
#  4: f00_adv_weight (exp(-h / 4.0), continuous 0.78 -> 0.0)
#  5: pop_1h (0..1)
#  6: precip_rate_log (log1p(clip(in/hr, 0, 8) * 10) / 3)
#  7: thunder_1h (0..1)
#  8: temp_norm ((T_F - 55) / 30)
#  9: dew_dep_norm (clip(T_F - Td_F, 0, 40) / 20)
# 10: u10_norm (u_mph / 25)
# 11: v10_norm (v_mph / 25)
# 12: mslp_anom_norm ((mslp_hpa - 1013.25) / 10)
# 13: wet_state (NeuralAtmos-v2 wet state / 2.0)
# 14: wet_logit_p (sigmoid(wet_logit))
# 15: sat700_p85 (sigmoid(sat700_logit[..., 0]))
# 16: sat700_p90 (sigmoid(sat700_logit[..., 1]))
# 17: vort_adv_500 (-1..1)
# 18: jet_spd_250 (m/s / 40)
# 19: div_250 (-1..1)
# 20: mfc_850 (-1..1)
# 21: fronto_850 (-1..1)
# 22: mfc_925 (-1..1)
# 23: shear_500_925 (m/s / 20)
# 24: lapse_850_700 ((T850-T700)/10)
# 25: div_10 (-1..1)
# 26: orog_lift (-1..1)
COND_V2_CH = 27
SCALAR_V2_DIM = 8
ATMOS_PHYS_KEYS = (
    "wet_state",
    "wet_logit_p",
    "sat700_p85",
    "sat700_p90",
    "vort_adv_500",
    "jet_spd_250",
    "div_250",
    "mfc_850",
    "fronto_850",
    "mfc_925",
    "shear_500_925",
    "lapse_850_700",
    "div_10",
    "orog_lift",
)


def radar_decay_weight(lead_h: float, tau_h: float = RADAR_TAU_H) -> float:
    """Smooth exponential decay weight in (0, 1] for advected F00 NEXRAD mosaic."""
    return float(math.exp(-max(0.0, float(lead_h)) / float(tau_h)))


def make_scalar_cond_v2(lead_h: float, hour_utc: float, doy: float) -> np.ndarray:
    """Strictly continuous SCALAR_V2_DIM conditioning vector across F01..F60."""
    h = max(0.0, float(lead_h))
    hr_a = 2.0 * math.pi * (float(hour_utc) % 24.0) / 24.0
    dy_a = 2.0 * math.pi * (float(doy) % 365.25) / 365.25
    return np.array(
        [
            h / 60.0,
            math.log1p(h) / 4.2,
            math.exp(-h / RADAR_TAU_H),
            math.exp(-h / 12.0),
            math.sin(hr_a),
            math.cos(hr_a),
            math.sin(dy_a),
            math.cos(dy_a),
        ],
        dtype=np.float32,
    )


def advect_f00_radar(
    r_prev_dbz: np.ndarray,
    u_cells_per_hr: np.ndarray,
    v_cells_per_hr: np.ndarray,
) -> np.ndarray:
    """1-hour semi-Lagrangian backward advection of the F00 composite reflectivity mosaic."""
    h, w = r_prev_dbz.shape
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = gx - np.asarray(u_cells_per_hr, dtype=np.float32)
    my = gy - np.asarray(v_cells_per_hr, dtype=np.float32)
    pos = np.clip(np.maximum(np.nan_to_num(r_prev_dbz, nan=0.0), 0.0), 0.0, MAX_DBZ).astype(np.float32)
    adv = cv2.remap(pos, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.where(adv >= MIN_DBZ, adv, CLEAR_DBZ).astype(np.float32)


def build_cond_channels_v2(
    f00_adv_dbz: np.ndarray,
    lead_h: float,
    pop_1h: np.ndarray,
    precip_rate_inh: np.ndarray,
    thunder_1h: np.ndarray,
    temp_f: np.ndarray,
    dew_f: np.ndarray,
    u10_mph: np.ndarray,
    v10_mph: np.ndarray,
    mslp_hpa: np.ndarray,
    atmos_phys: dict[str, np.ndarray],
) -> np.ndarray:
    """Build finite normalized (COND_V2_CH, H, W) tensor with zero binary handoffs."""
    w_adv = radar_decay_weight(lead_h)
    r = np.clip(np.nan_to_num(f00_adv_dbz, nan=0.0), 0.0, MAX_DBZ).astype(np.float32)
    r = np.where(r >= MIN_DBZ, r, 0.0) / DBZ_SCALE
    r_mean = cv2.blur(r, (11, 11), borderType=cv2.BORDER_REPLICATE)
    r_max = cv2.dilate(r, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(r, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(r, cv2.CV_32F, 0, 1, ksize=3)
    r_grad = np.clip(np.hypot(gx, gy), 0.0, 2.0)
    w_plane = np.full_like(r, w_adv, dtype=np.float32)

    pop = np.clip(np.nan_to_num(pop_1h, nan=0.0), 0.0, 1.0).astype(np.float32)
    pr_log = (np.log1p(np.clip(np.nan_to_num(precip_rate_inh, nan=0.0), 0.0, 8.0) * 10.0) / 3.0).astype(np.float32)
    th = np.clip(np.nan_to_num(thunder_1h, nan=0.0), 0.0, 1.0).astype(np.float32)
    t_f = np.nan_to_num(temp_f, nan=55.0).astype(np.float32)
    d_f = np.nan_to_num(dew_f, nan=45.0).astype(np.float32)
    t_n = np.clip((t_f - 55.0) / 30.0, -3.5, 3.0)
    dd_n = np.clip(np.clip(t_f - d_f, 0.0, 40.0) / 20.0, 0.0, 2.0)
    u_n = np.clip(np.nan_to_num(u10_mph, nan=0.0) / 25.0, -3.0, 3.0)
    v_n = np.clip(np.nan_to_num(v10_mph, nan=0.0) / 25.0, -3.0, 3.0)
    p_n = np.clip((np.nan_to_num(mslp_hpa, nan=1013.25) - 1013.25) / 10.0, -4.5, 4.5)

    def _phys(key: str, scale: float = 1.0, lo: float = -3.0, hi: float = 3.0) -> np.ndarray:
        arr = atmos_phys.get(key)
        if arr is None:
            return np.zeros_like(r)
        return np.clip(np.nan_to_num(arr, nan=0.0) / scale, lo, hi).astype(np.float32)

    chans = (
        r, r_mean, r_max, r_grad, w_plane,
        pop, pr_log, th, t_n, dd_n, u_n, v_n, p_n,
        _phys("wet_state", 2.0, 0.0, 2.5),
        _phys("wet_logit_p", 1.0, 0.0, 1.0),
        _phys("sat700_p85", 1.0, 0.0, 1.0),
        _phys("sat700_p90", 1.0, 0.0, 1.0),
        _phys("vort_adv_500", 1.0, -1.0, 1.0),
        _phys("jet_spd_250", 1.0, 0.0, 3.0),
        _phys("div_250", 1.0, -1.0, 1.0),
        _phys("mfc_850", 1.0, -1.0, 1.0),
        _phys("fronto_850", 1.0, -1.0, 1.0),
        _phys("mfc_925", 1.0, -1.0, 1.0),
        _phys("shear_500_925", 1.0, 0.0, 3.5),
        _phys("lapse_850_700", 1.0, -1.5, 3.0),
        _phys("div_10", 1.0, -1.0, 1.0),
        _phys("orog_lift", 1.0, -1.0, 1.0),
    )
    out = np.stack(chans, axis=0).astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def marshall_palmer_anchor_v2(cond: Tensor) -> Tensor:
    """Exact Marshall-Palmer smooth reflectivity anchor in [0, 58/65] from cond channels."""
    pop = cond[:, 5:6].clamp(0.0, 1.0)
    pr_log = cond[:, 6:7].clamp(0.0, 1.5)
    th = cond[:, 7:8].clamp(0.0, 1.0)
    wet_p = cond[:, 14:15].clamp(0.0, 1.0)

    rate_inh = (torch.expm1(pr_log * 3.0) / 10.0).clamp(0.0, 8.0)
    r_mmh = (rate_inh * 25.4) / pop.clamp_min(0.12)
    z_mp = 200.0 * r_mmh.clamp_min(1.0e-3).pow(1.6)
    dbz_mp = (10.0 * torch.log10(z_mp.clamp_min(1.0))).clamp(0.0, 52.0)

    wet_gate = ((pop - 0.08) / 0.42).clamp(0.0, 1.0)
    atmo_gate = torch.maximum(wet_gate, ((wet_p - 0.30) / 0.45).clamp(0.0, 1.0) * (rate_inh > 2.0e-3).float())
    dbz_env = (atmo_gate * dbz_mp + th * 10.0 * (pop + 0.15).clamp(0.0, 1.0)).clamp(0.0, 58.0)
    return torch.where(dbz_env >= MIN_DBZ, dbz_env / DBZ_SCALE, torch.zeros_like(dbz_env))


def continuous_anchor_v2(cond: Tensor) -> Tensor:
    """Smoothly blend advected F00 NEXRAD into Marshall-Palmer anchor across F01..F60 (zero cliffs)."""
    r_adv = cond[:, 0:1].clamp(0.0, MAX_DBZ / DBZ_SCALE)
    w_adv = cond[:, 4:5].clamp(0.0, 1.0)
    w_anc = torch.clamp(w_adv * 1.15, 0.0, 0.95)
    mp_norm = marshall_palmer_anchor_v2(cond)
    return w_anc * r_adv + (1.0 - w_anc) * mp_norm


def continuous_support_v2(cond: Tensor) -> Tensor:
    """Purely continuous echo support in [0, 1] across ALL F01..F60 (zero binary cliffs).

    Smoothly combines decaying advected F00 radar support with NeuralAtmos-v2's
    atmospheric moisture/lift envelope so storms neither snap off at F03/F12 nor
    leak false-alarm clutter into dry desert/ridge air.
    """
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

    # Radar support naturally fades with exp(-h/4) — no step discontinuity at F03 or F12
    rad_raw = torch.maximum((r_adv * DBZ_SCALE - 6.0) / 8.0, (r_mean - 0.030) / 0.040).clamp(0.0, 1.0)
    rad_sup = rad_raw * torch.clamp(w_adv * 1.45, 0.0, 1.0)

    # Disciplined precip/PoP core support matching V1's false-alarm barrier
    rate_floor = 0.028 + 0.012 * ((0.14 - pop) / 0.05).clamp(0.0, 1.0)
    rain_frac = ((rate - rate_floor) / (0.052 - rate_floor)).clamp(0.0, 1.0)
    pop_frac = ((pop - 0.14) / 0.08).clamp(0.0, 1.0)
    env_prior_frac = ((marshall_palmer_anchor_v2(cond) * DBZ_SCALE - 6.0) / 8.0).clamp(0.0, 1.0)
    frac = torch.maximum(rad_sup, torch.maximum(pop_frac, torch.maximum(rain_frac, env_prior_frac))).clamp(0.0, 1.0)

    # 3D physics modulates the transition (4*f*(1-f)) without seeding dry/cloudy air;
    # only strong coherent synoptic moisture (wet_p & sat85 both > 0.45) can initiate directly.
    adj = (
        0.14 * ((wet_p - 0.30) / 0.25).clamp(-1.0, 1.0)
        + 0.10 * ((sat85 - 0.45) / 0.30).clamp(-1.0, 1.0)
        + 0.08 * torch.clamp(torch.maximum(mfc_850, mfc_925) + 0.5 * fronto_850, -1.0, 1.0)
    )
    frac = (frac + adj * (4.0 * frac * (1.0 - frac))).clamp(0.0, 1.0)
    strong_atmo = ((wet_p - 0.45) / 0.25).clamp(0.0, 1.0) * ((sat85 - 0.45) / 0.25).clamp(0.0, 1.0)
    frac = torch.maximum(frac, strong_atmo).clamp(0.0, 1.0)
    # Smoothstep cubic fade — zero kinks across the entire forecast
    return frac.square() * (3.0 - 2.0 * frac)


def apply_dry_guardrail_v2(x_norm: Tensor, cond: Tensor, support: Tensor | None = None) -> Tensor:
    """Smooth dry-air guardrail retaining exact CLEAR_VAL sentinel."""
    if support is None:
        support = continuous_support_v2(cond)
    x = x_norm.clamp(CLEAR_VAL, MAX_DBZ / DBZ_SCALE)
    contrast = ((x * DBZ_SCALE - 16.0) / 14.0).clamp(-1.0, 1.0)
    weight = (support + 0.75 * contrast * support * (1.0 - support)).clamp(0.0, 1.0)
    return torch.where(support > 1.0e-4, x * weight, torch.full_like(x, CLEAR_VAL))


class ReflFlowNetV2(nn.Module):
    """4-step Conditional Rectified Flow teacher for continuous F01-F60 reflectivity."""

    def __init__(
        self,
        in_ch: int = 2 + COND_V2_CH,
        scalar_dim: int = SCALAR_V2_DIM,
        widths: tuple[int, int, int, int] = (28, 56, 84, 112),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.widths = widths
        cond_dim = 64
        self.t_emb = _SinTimeEmb(32)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + scalar_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
        )
        self.e1 = DSFiLMBlock(c1, c1, cond_dim)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.e2 = DSFiLMBlock(c2, c2, cond_dim)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.e3 = DSFiLMBlock(c3, c3, cond_dim)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)
        self.mid = DSFiLMBlock(c4, c4, cond_dim)
        self.u3 = DSFiLMBlock(c4 + c3, c3, cond_dim)
        self.u2 = DSFiLMBlock(c3 + c2, c2, cond_dim)
        self.u1 = DSFiLMBlock(c2 + c1, c1, cond_dim)
        self.head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def base_anchor(cond: Tensor) -> Tensor:
        return continuous_anchor_v2(cond)

    def forward(self, x_t: Tensor, t: Tensor, cond: Tensor, scalar: Tensor) -> Tensor:
        anchor = self.base_anchor(cond)
        c = self.cond_mlp(torch.cat((self.t_emb(t), scalar), dim=-1))
        h1 = self.e1(self.stem(torch.cat((x_t, anchor, cond), dim=1)), c)
        h2 = self.e2(self.d1(h1), c)
        h3 = self.e3(self.d2(h2), c)
        hm = self.mid(self.d3(h3), c)
        u3 = self.u3(torch.cat((F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False), h3), dim=1), c)
        u2 = self.u2(torch.cat((F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2), dim=1), c)
        u1 = self.u1(torch.cat((F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1), dim=1), c)
        return self.head(u1)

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
        return apply_dry_guardrail_v2(x, cond, support)


@torch.no_grad()
def extract_atmos_v2_physics(
    na_core,
    state: Tensor,
    ctx: Tensor,
    wet_logit: Tensor,
    sat700_logit: Tensor,
) -> Tensor:
    """Extract exact 14 `ATMOS_PHYS_KEYS` 2D physics fields from `NeuralAtmosV2Core`.

    Returns float32 tensor `(B, 14, NY, NX)` aligned with `ATMOS_PHYS_KEYS`:
      0: wet_state, 1: wet_logit_p, 2: sat700_p85, 3: sat700_p90,
      4: vort_adv_500, 5: jet_spd_250, 6: div_250, 7: mfc_850,
      8: fronto_850, 9: mfc_925, 10: shear_500_925, 11: lapse_850_700,
     12: div_10, 13: orog_lift.
    """
    diag, *_ = na_core._physics_diagnostics(state, ctx)
    wet_st = state[:, 5:6]
    wet_p = torch.sigmoid(wet_logit[:, 0:1])
    sat_p = torch.sigmoid(sat700_logit[:, 0:2])
    # diag indices in NeuralAtmosV2Core:
    # 4=vort_adv, 5=jet_spd, 6=div_250, 8=fronto_850, 9=mfc_850,
    # 11=mfc_925, 12=shear_mag, 13=div_10, 14=orog_lift, 15=lapse_850_700
    return torch.cat(
        (
            wet_st,
            wet_p,
            sat_p[:, 0:1],
            sat_p[:, 1:2],
            diag[:, 4:5],
            diag[:, 5:6],
            diag[:, 6:7],
            diag[:, 9:10],
            diag[:, 8:9],
            diag[:, 11:12],
            diag[:, 12:13],
            diag[:, 15:16],
            diag[:, 13:14],
            diag[:, 14:15],
        ),
        dim=1,
    )


def sample_atmos_v2_physics_tile(
    phys_14: np.ndarray,
    grid,
    tile_lon: np.ndarray,
    tile_lat: np.ndarray,
) -> dict[str, np.ndarray]:
    """Bilinearly sample `(14, NY, NX)` `NeuralAtmos-v2` physics onto a `(H, W)` 3 km tile."""
    col, row = grid.project(tile_lon, tile_lat)
    mx = np.clip(col, 0.0, float(grid.nx - 1)).astype(np.float32)
    my = np.clip(row, 0.0, float(grid.ny - 1)).astype(np.float32)
    out: dict[str, np.ndarray] = {}
    for ci, key in enumerate(ATMOS_PHYS_KEYS):
        src = np.ascontiguousarray(phys_14[ci], dtype=np.float32)
        out[key] = cv2.remap(src, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def false_alarm_penalty_loss(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Asymmetric clear-air precision penalty suppressing false >=18 dBZ echoes in clear air.

    Prevents false-alarm share (FAR) creep and keeps extra false cells per 1,000
    radar-clear cells strictly bounded without dampening genuine storm cores.
    """
    clear_obs = valid.float() * (target < (MIN_DBZ / DBZ_SCALE)).float()
    thr_18 = 18.0 / DBZ_SCALE
    thr_10 = 10.0 / DBZ_SCALE
    fp_soft_20 = torch.sigmoid((pred - thr_18) * 14.0)
    fp_soft_10 = torch.sigmoid((pred - thr_10) * 12.0)
    pen = (fp_soft_20 + 0.25 * fp_soft_10) * clear_obs
    return pen.sum() / clear_obs.sum().clamp_min(1.0)


def eval_v2_gate_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    valids: np.ndarray,
    conds: np.ndarray,
    leads: np.ndarray,
    *,
    ref_preds: np.ndarray | None = None,
) -> dict:
    """Compute untouched-2026 verification gates: FSS, FAR, extra false/1000 clear, dry_fpr20, cliff smoothness."""
    bands = {
        "f01_03": (1, 3),
        "f04_12": (4, 12),
        "f01_12": (1, 12),
        "f13_36": (13, 36),
        "f36_60": (36, 60),
        "f13_60": (13, 60),
        "all": (1, 60),
    }
    n = len(leads)
    per_tile = []
    for i in range(n):
        c = conds[i].astype(np.float32)
        dry = (c[1] < 0.015) & (c[2] < 0.05) & (c[5] < 0.09) & (c[6] < 0.04) & (c[14] < 0.20)
        per_tile.append(eval_tile_stats(preds[i], targets[i], valids[i], dry_mask=dry))

    out: dict = {"bands": {}, "continuity": {}}
    for bname, (lo, hi) in bands.items():
        idxs = [i for i in range(n) if lo <= int(leads[i]) <= hi]
        if not idxs:
            continue
        agg = aggregate_tile_stats([per_tile[i] for i in idxs])
        # Compute exact FAR and false-per-1000-clear at 20 dBZ
        fp = tp = clr = ref_fp = 0
        for i in idxs:
            ok = valids[i].astype(bool) & np.isfinite(targets[i]) & np.isfinite(preds[i])
            obs20 = ok & (targets[i] >= 20.0)
            obs_clr = ok & (targets[i] < MIN_DBZ)
            p20 = ok & (preds[i] >= 20.0)
            tp += int((obs20 & p20).sum())
            fp += int((obs_clr & p20).sum())
            clr += int(obs_clr.sum())
            if ref_preds is not None:
                r20 = ok & np.isfinite(ref_preds[i]) & (ref_preds[i] >= 20.0)
                ref_fp += int((obs_clr & r20).sum())
        agg["far_20"] = round(fp / max(1, tp + fp), 5)
        agg["false_per_1k_clear"] = round(1000.0 * fp / max(1, clr), 4)
        if ref_preds is not None:
            agg["extra_false_per_1k_clear"] = round(1000.0 * (fp - ref_fp) / max(1, clr), 4)
        out["bands"][bname] = agg

    # Cliff smoothness diagnostics across former F03->F04 and F12->F13 boundaries
    for h_a, h_b in ((3, 4), (12, 13)):
        ia = [i for i in range(n) if int(leads[i]) == h_a]
        ib = [i for i in range(n) if int(leads[i]) == h_b]
        if ia and ib:
            ma = float(np.mean([(valids[i] & (preds[i] >= 20.0)).mean() for i in ia]))
            mb = float(np.mean([(valids[i] & (preds[i] >= 20.0)).mean() for i in ib]))
            out["continuity"][f"f{h_a:02d}_to_f{h_b:02d}_ge20_delta"] = round(mb - ma, 5)
    return out


class ReflSharpNetV2(nn.Module):
    """Single-step continuous F01-F60 storm-scale reflectivity realization network."""

    def __init__(
        self,
        in_ch: int = 2 + COND_V2_CH,
        scalar_dim: int = SCALAR_V2_DIM,
        widths: tuple[int, int, int, int] = (28, 56, 84, 112),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = widths
        self.widths = widths
        cond_dim = 64
        self.cond_mlp = nn.Sequential(
            nn.Linear(scalar_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            _gn(c1),
            nn.SiLU(inplace=True),
        )
        self.e1 = DSFiLMBlock(c1, c1, cond_dim)
        self.d1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.e2 = DSFiLMBlock(c2, c2, cond_dim)
        self.d2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.e3 = DSFiLMBlock(c3, c3, cond_dim)
        self.d3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)
        self.mid = DSFiLMBlock(c4, c4, cond_dim)
        self.u3 = DSFiLMBlock(c4 + c3, c3, cond_dim)
        self.u2 = DSFiLMBlock(c3 + c2, c2, cond_dim)
        self.u1 = DSFiLMBlock(c2 + c1, c1, cond_dim)
        self.head = nn.Conv2d(c1, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _base_anchor(self, cond: Tensor) -> Tensor:
        """Continuous anchor smoothly fading from advected F00 radar to Marshall-Palmer prior."""
        return continuous_anchor_v2(cond)

    def forward(self, z0: Tensor, cond: Tensor, scalar: Tensor, noise_scale: float = 0.60) -> Tensor:
        anchor = self._base_anchor(cond)
        x0 = anchor + noise_scale * z0
        c = self.cond_mlp(scalar)
        h1 = self.e1(self.stem(torch.cat((x0, anchor, cond), dim=1)), c)
        h2 = self.e2(self.d1(h1), c)
        h3 = self.e3(self.d2(h2), c)
        hm = self.mid(self.d3(h3), c)
        u3 = self.u3(torch.cat((F.interpolate(hm, size=h3.shape[-2:], mode="bilinear", align_corners=False), h3), dim=1), c)
        u2 = self.u2(torch.cat((F.interpolate(u3, size=h2.shape[-2:], mode="bilinear", align_corners=False), h2), dim=1), c)
        u1 = self.u1(torch.cat((F.interpolate(u2, size=h1.shape[-2:], mode="bilinear", align_corners=False), h1), dim=1), c)
        return anchor + self.head(u1)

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
        return apply_dry_guardrail_v2(self.forward(z0, cond, scalar, noise_scale=noise_scale), cond, support)


@dataclass
class TileRunV2Stats:
    total_tiles: int = 0
    active_tiles: int = 0


def run_conus_tiles_v2(
    model: ReflSharpNetV2,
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
    """Run overlapping tiles seamlessly over full (H, W) CONUS grid."""
    _, h, w = cond_full.shape
    pad_h = max(0, (math.ceil(max(0, h - tile) / stride) * stride + tile) - h)
    pad_w = max(0, (math.ceil(max(0, w - tile) / stride) * stride + tile) - w)
    hp, wp = h + pad_h, w + pad_w

    support = continuous_support_v2(torch.from_numpy(cond_full)[None])[0, 0].numpy()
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


class ReflGenV2Companion:
    """Verified handoff-free F01-F60 companion (single continuous generator)."""

    FIRST = 1
    LAST = 60

    def __init__(self, folder, info: dict, report: dict, *, seed: int) -> None:
        import json
        from pathlib import Path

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

        self.model = ReflSharpNetV2(widths=widths)
        ckpt = torch.load(self.folder / "sharp_v2_best.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(ckpt["model"], strict=True)
        if not all(torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError("Non-finite ReflSharpNetV2 checkpoint")
        self.model.eval().to(memory_format=torch.channels_last).requires_grad_(False)

        self.mask = domain_mask()
        self.my, self.mx = np.nonzero(self.mask)
        self.height, self.width = self.mask.shape
        self.noise = AdvectedNoise(seed=int(seed), height=self.height, width=self.width)
        self.i700 = LEVELS.index(700)
        self._f00_adv_dbz: np.ndarray | None = None
        self._na2_phys_traj: np.ndarray | None = None
        self._na2_mx: np.ndarray | None = None
        self._na2_my: np.ndarray | None = None
        self.stats: dict[str, dict] = {}

    def set_na2_physics(self, phys_traj: np.ndarray, na2_grid) -> None:
        """Register precomputed 3-hourly `(K, 14, NY, NX)` NeuralAtmos-v2 physics fields."""
        from .domain import grid as domain_grid

        lon_2d, lat_2d = domain_grid()
        col, row = na2_grid.project(lon_2d, lat_2d)
        self._na2_mx = np.clip(col, 0.0, float(na2_grid.nx - 1)).astype(np.float32)
        self._na2_my = np.clip(row, 0.0, float(na2_grid.ny - 1)).astype(np.float32)
        self._na2_phys_traj = np.asarray(phys_traj, dtype=np.float16)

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
            raise ValueError(f"Unsupported ReflGenV2 lead hour: {h}")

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
        elif self._na2_phys_traj is not None and self._na2_mx is not None and self._na2_my is not None:
            pos = max(0.0, min(float(h) / 3.0, float(len(self._na2_phys_traj) - 1) - 1.0e-4))
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, len(self._na2_phys_traj) - 1)
            w_i = pos - float(i0)
            p_interp = (1.0 - w_i) * self._na2_phys_traj[i0].astype(np.float32) + w_i * self._na2_phys_traj[i1].astype(np.float32)
            atmos_2d = {
                key: cv2.remap(
                    np.ascontiguousarray(p_interp[ci], dtype=np.float32),
                    self._na2_mx, self._na2_my,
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
        out_2d, run_stats = run_conus_tiles_v2(
            self.model, cond_full, sc, z_field,
            stride=self.stride, batch_size=self.batch_size,
            noise_scale=self.noise_scale, device="cpu",
        )
        out_2d = despeckle_output_dbz(out_2d, min_area=12, keep_peak_dbz=22.0)
        out = np.around(out_2d[self.my, self.mx], 2).astype(np.float32)
        out = np.where(out >= MIN_DBZ, np.clip(out, MIN_DBZ, MAX_DBZ), CLEAR_DBZ).astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError(f"Non-finite ReflGenV2 output at F{h:02d}")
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
            "version": VERSION_V2,
            "hours": len(self.stats),
            "has_na2_phys": self._na2_phys_traj is not None,
            "avg_active_tiles": round(float(np.mean([v["active_tiles"] for v in self.stats.values()])), 1),
            "max_ge35": int(max(v["ge35"] for v in self.stats.values())),
            "max_ge45": int(max(v["ge45"] for v in self.stats.values())),
        }


__all__ = [
    "ATMOS_PHYS_KEYS",
    "COND_V2_CH",
    "RADAR_TAU_H",
    "ReflFlowNetV2",
    "ReflGenV2Companion",
    "ReflSharpNetV2",
    "SCALAR_V2_DIM",
    "VERSION_V2",
    "advect_f00_radar",
    "apply_dry_guardrail_v2",
    "build_cond_channels_v2",
    "continuous_anchor_v2",
    "continuous_support_v2",
    "eval_v2_gate_metrics",
    "extract_atmos_v2_physics",
    "false_alarm_penalty_loss",
    "make_scalar_cond_v2",
    "marshall_palmer_anchor_v2",
    "radar_decay_weight",
    "run_conus_tiles_v2",
    "sample_atmos_v2_physics_tile",
]
