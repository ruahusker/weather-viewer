"""Train & strictly verify 100% obs-only NeuralAtmos-v1 (192x120 3D rollout core).

Zero-disk-cache trainer designed for M5 Pro 64 GB unified RAM (keeps all 2014-2026
observations in memory and constructs batched Barnes F00 analyses on-the-fly on MPS).

Strict chronology:
  - Train: 2014-2024 (6-hourly cycles 00/06/12/18Z; RAOB losses wherever valid%12==0)
  - Dev:   2025 (12-hourly cycles; strict checkpoint selection)
  - Test:  2026 (untouched; exact same 722-cycle calendar as NeuralQGCore-v2)

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs anywhere.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoys import STATIONS as BUOY_STATIONS
from .neural_atmos import (
    ATMOS_STATE_CH,
    KT_TO_MS,
    MPH_TO_MS,
    NeuralAtmosAnalyzer,
    NeuralAtmosCore,
    NeuralAtmosGrid,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    magnus_rh,
    sample_sites,
)
from .observations import LEVELS
from .records import coordinates, surface_history, target_ids, upper_history
from .train_synoptic import _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "neural_atmos_v1"
EVAL_LEADS = (3, 6, 12, 18, 24, 36, 48, 60)

IDX_850 = LEVELS.index(850)
IDX_700 = LEVELS.index(700)
IDX_500 = LEVELS.index(500)


def _merge_mslp_alt(mslp: np.ndarray, alt: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(mslp), mslp, alt).astype(np.float32)


def _buoy_uv_ms(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert buoy (WDIR deg, WSPD m/s) in channels 3,4 to (u, v) m/s."""
    wdir = np.deg2rad(b[..., 3])
    wspd = b[..., 4]
    ok = np.isfinite(wdir) & np.isfinite(wspd) & (wspd >= 0.0) & (wspd <= 55.0)
    u = np.where(ok, -np.sin(wdir) * wspd, np.nan).astype(np.float32)
    v = np.where(ok, -np.cos(wdir) * wspd, np.nan).astype(np.float32)
    return u, v


def _build_station_pairs(lonlat: np.ndarray, d_min_km: float = 80.0, d_max_km: float = 260.0, max_pairs: int = 1200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Precompute nearby station pairs for front/gradient preservation loss & sharpness eval."""
    rng = np.random.default_rng(seed)
    n = len(lonlat)
    i_list: list[int] = []
    j_list: list[int] = []
    cos_lat = np.cos(np.radians(lonlat[:, 1]))
    for _ in range(max_pairs * 20):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        if i == j:
            continue
        dx = (lonlat[i, 0] - lonlat[j, 0]) * 111.2 * 0.5 * (cos_lat[i] + cos_lat[j])
        dy = (lonlat[i, 1] - lonlat[j, 1]) * 111.2
        d = math.hypot(dx, dy)
        if d_min_km <= d <= d_max_km:
            i_list.append(i)
            j_list.append(j)
            if len(i_list) >= max_pairs:
                break
    return np.asarray(i_list, dtype=np.int64), np.asarray(j_list, dtype=np.int64)


def _auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Fast rank-based ROC AUC without sklearn dependency."""
    ok = np.isfinite(y_true) & np.isfinite(scores)
    y = y_true[ok]
    s = scores[ok]
    n_pos = int((y > 0.5).sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    sum_pos = float(ranks[y > 0.5].sum())
    return float((sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _load_split_ram(
    start_yr: int,
    end_yr: int,
    q_ids: np.ndarray,
    stride_h: int,
) -> dict[str, np.ndarray | int]:
    """Load [start_yr, end_yr) raw obs arrays compactly in RAM (~0.5-4 GB)."""
    s_hr = parse_date(f"{start_yr}-01-01")
    e_hr = parse_date(f"{end_yr}-01-01")
    surf_full = surface_history(s_hr, e_hr - 1)[:, q_ids]  # (H, N_q, 16)
    upper_full = upper_history(s_hr, e_hr - 1)             # (H12, N_r, 8, 5)
    buoy_obs, buoy_first = _load_buoy_range(start_yr, min(end_yr - 1, 2026))
    a_surf, a_raob, _ = arctic.history(s_hr, e_hr)

    # Extract only required channels to save RAM:
    # surf: (H, N_q, 7) -> mslp_abs, alt_abs, T_F, Td_F, u_ms, v_ms, pr_in
    mslp_abs = surf_full[..., 6] + 1000.0
    alt_abs = surf_full[..., 7] + 1000.0
    p_merged = _merge_mslp_alt(mslp_abs, alt_abs)
    s_compact = np.stack((
        mslp_abs.astype(np.float32),
        p_merged,
        surf_full[..., 0].astype(np.float32),
        surf_full[..., 1].astype(np.float32),
        (surf_full[..., 2] * MPH_TO_MS).astype(np.float32),
        (surf_full[..., 3] * MPH_TO_MS).astype(np.float32),
        surf_full[..., 8].astype(np.float32),
    ), axis=-1)
    del surf_full

    # upper: (H12, N_r, 3, 5) -> levels [850, 700, 500], chans (tc, tdc, u_kt, v_kt, z)
    u_compact = upper_full[:, :, [IDX_850, IDX_700, IDX_500], :].astype(np.float32)
    del upper_full

    # arctic surface: (H, N_a, 5) -> p_merged_abs, T_F, Td_F, u_ms, v_ms
    a_p_merged = _merge_mslp_alt(a_surf[..., 0], a_surf[..., 1])
    a_s_compact = np.stack((
        a_p_merged,
        a_surf[..., 2].astype(np.float32),
        a_surf[..., 3].astype(np.float32),
        (a_surf[..., 4] * MPH_TO_MS).astype(np.float32),
        (a_surf[..., 5] * MPH_TO_MS).astype(np.float32),
    ), axis=-1)
    del a_surf

    max_h = min(
        e_hr - 61,
        s_hr + len(s_compact) - 61,
        s_hr + (len(u_compact) - 1) * 12 - 60,
        s_hr + len(a_s_compact) - 61,
    )
    issues = np.arange(s_hr + 24, max_h, stride_h, dtype=np.int64)
    if stride_h == 12:
        issues = issues[issues % 12 == 0]
    else:
        issues = issues[issues % 6 == 0]

    LOG.info(
        "Loaded RAM split %d-%d: %d cycles (stride=%dh, surf=%.1fMB, upper=%.1fMB, arctic=%.1fMB)",
        start_yr, end_yr, len(issues), stride_h,
        s_compact.nbytes / 1e6, u_compact.nbytes / 1e6,
        (a_s_compact.nbytes + a_raob.nbytes) / 1e6,
    )
    return {
        "issues": issues,
        "s_hr": int(s_hr),
        "surf": s_compact,
        "upper": u_compact,
        "buoy": buoy_obs.astype(np.float32),
        "buoy_first": int(buoy_first),
        "a_surf": a_s_compact,
        "a_raob": a_raob.astype(np.float32),  # (H12, N_ar, 2[500,850], 3[z,u,v])
    }


def _precip_3h(surf: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sum exact 3 consecutive hourly gauges (idx-2, idx-1, idx); NaN if ANY hour missing."""
    p0 = surf[idx, :, 6]
    p1 = surf[idx - 1, :, 6]
    p2 = surf[idx - 2, :, 6]
    ok = np.isfinite(p0) & np.isfinite(p1) & np.isfinite(p2) & (p0 >= 0) & (p1 >= 0) & (p2 >= 0)
    return np.where(ok, np.clip(p0 + p1 + p2, 0.0, 12.0), np.nan).astype(np.float32)


def _assemble_batch(
    split: dict,
    hb: np.ndarray,
    analyzer: NeuralAtmosAnalyzer,
    leads: tuple[int, ...],
    device: torch.device,
    *,
    arctic_raob_drop: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, np.ndarray]]:
    """Build F00 (state0, ctx) on device via vectorized Barnes + future station target arrays."""
    s_hr = int(split["s_hr"])
    surf = split["surf"]
    upper = split["upper"]
    buoy = split["buoy"]
    b_first = int(split["buoy_first"])
    a_surf = split["a_surf"]
    a_raob = split["a_raob"]

    idx0 = hb - s_hr
    # Most recent causal 12Z/00Z balloon index <= hb
    u0 = idx0 // 12
    u_prev = np.maximum(0, u0 - 1)
    bsz = len(hb)
    n_rc = upper.shape[1]
    n_ra = a_raob.shape[1]

    def _to_t(arr: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

    # Buoy windows (-0, -3, -6h) right-closed <= hb - 1
    b0_i = hb - b_first - 1

    def _bslice(off: int) -> np.ndarray:
        bi = b0_i - off
        ok = (bi >= 0) & (bi < len(buoy))
        out = np.full((bsz, len(BUOY_STATIONS), 5), np.nan, dtype=np.float32)
        if ok.any():
            out[ok] = buoy[bi[ok]]
        return out

    b0, bm3, bm6 = _bslice(0), _bslice(3), _bslice(6)
    bu0, bv0 = _buoy_uv_ms(b0)

    # Concatenate CONUS + Arctic surface
    p0 = np.concatenate((surf[idx0, :, 1], a_surf[idx0, :, 0]), axis=1)
    pm3 = np.concatenate((surf[idx0 - 3, :, 1], a_surf[idx0 - 3, :, 0]), axis=1)
    pm6 = np.concatenate((surf[idx0 - 6, :, 1], a_surf[idx0 - 6, :, 0]), axis=1)
    t0 = np.concatenate((surf[idx0, :, 2], a_surf[idx0, :, 1]), axis=1)
    tm3 = np.concatenate((surf[idx0 - 3, :, 2], a_surf[idx0 - 3, :, 1]), axis=1)
    td0 = np.concatenate((surf[idx0, :, 3], a_surf[idx0, :, 2]), axis=1)
    u0_s = np.concatenate((surf[idx0, :, 4], a_surf[idx0, :, 3]), axis=1)
    v0_s = np.concatenate((surf[idx0, :, 5], a_surf[idx0, :, 4]), axis=1)
    w_c = np.log1p(np.maximum(_precip_3h(surf, idx0), 0.0) * 10.0)
    w_c[~np.isfinite(_precip_3h(surf, idx0))] = np.nan
    wet0 = np.concatenate((w_c, np.full((bsz, a_surf.shape[1]), np.nan, dtype=np.float32)), axis=1)

    # Concatenate CONUS + Arctic RAOBs (Arctic has 500 & 850 Z/u/v only; NaN for 700 & T/Td)
    a_r0 = a_raob[u0].copy()
    a_rp = a_raob[u_prev].copy()
    if arctic_raob_drop > 0.0 and rng is not None:
        drop_mask = rng.random((bsz, n_ra)) < arctic_raob_drop
        a_r0[drop_mask] = np.nan
        a_rp[drop_mask] = np.nan

    nan_ar = np.full((bsz, n_ra), np.nan, dtype=np.float32)

    s0_t, ctx_t = analyzer.build_inputs_torch(
        surf_mslp=_to_t(p0), surf_mslp_m3=_to_t(pm3), surf_mslp_m6=_to_t(pm6),
        surf_t_f=_to_t(t0), surf_t_m3_f=_to_t(tm3), surf_td_f=_to_t(td0),
        surf_u_ms=_to_t(u0_s), surf_v_ms=_to_t(v0_s), surf_wet3h=_to_t(wet0),
        raob_z850=_to_t(np.concatenate((upper[u0, :, 0, 4], a_r0[:, :, 1, 0]), axis=1)),
        raob_z850_m12=_to_t(np.concatenate((upper[u_prev, :, 0, 4], a_rp[:, :, 1, 0]), axis=1)),
        raob_t850_c=_to_t(np.concatenate((upper[u0, :, 0, 0], nan_ar), axis=1)),
        raob_td850_c=_to_t(np.concatenate((upper[u0, :, 0, 1], nan_ar), axis=1)),
        raob_u850_kt=_to_t(np.concatenate((upper[u0, :, 0, 2], a_r0[:, :, 1, 1]), axis=1)),
        raob_v850_kt=_to_t(np.concatenate((upper[u0, :, 0, 3], a_r0[:, :, 1, 2]), axis=1)),
        raob_z700=_to_t(np.concatenate((upper[u0, :, 1, 4], nan_ar), axis=1)),
        raob_z700_m12=_to_t(np.concatenate((upper[u_prev, :, 1, 4], nan_ar), axis=1)),
        raob_t700_c=_to_t(np.concatenate((upper[u0, :, 1, 0], nan_ar), axis=1)),
        raob_td700_c=_to_t(np.concatenate((upper[u0, :, 1, 1], nan_ar), axis=1)),
        raob_u700_kt=_to_t(np.concatenate((upper[u0, :, 1, 2], nan_ar), axis=1)),
        raob_v700_kt=_to_t(np.concatenate((upper[u0, :, 1, 3], nan_ar), axis=1)),
        raob_z500=_to_t(np.concatenate((upper[u0, :, 2, 4], a_r0[:, :, 0, 0]), axis=1)),
        raob_z500_m12=_to_t(np.concatenate((upper[u_prev, :, 2, 4], a_rp[:, :, 0, 0]), axis=1)),
        raob_u500_kt=_to_t(np.concatenate((upper[u0, :, 2, 2], a_r0[:, :, 0, 1]), axis=1)),
        raob_v500_kt=_to_t(np.concatenate((upper[u0, :, 2, 3], a_r0[:, :, 0, 2]), axis=1)),
        buoy_mslp=_to_t(b0[:, :, 0]), buoy_mslp_m3=_to_t(bm3[:, :, 0]), buoy_mslp_m6=_to_t(bm6[:, :, 0]),
        buoy_t_c=_to_t(b0[:, :, 1]), buoy_td_c=_to_t(b0[:, :, 2]),
        buoy_u_ms=_to_t(bu0), buoy_v_ms=_to_t(bv0),
    )

    # Targets strictly on CONUS/CA/MX stations & RAOBs (apples-to-apples vs NeuralQGCore-v2)
    leads_a = np.asarray(leads, dtype=np.int64)
    fut_h = hb[:, None] + leads_a - s_hr  # (B, L)
    sf = surf[fut_h]  # (B, L, N_q, 7)
    n_q = sf.shape[2]
    n_l = len(leads)

    pr3 = np.empty((bsz, n_l, n_q), dtype=np.float32)
    for li in range(n_l):
        pr3[:, li] = _precip_3h(surf, fut_h[:, li])

    # Exact raw MSLP (chan 0) for apples-to-apples comparison vs NQG-v2
    mslp_obs = sf[..., 0] - 1013.25
    t2m_obs = (sf[..., 2] - 32.0) * (5.0 / 9.0) - T2M_OFF
    td2m_obs = (sf[..., 3] - 32.0) * (5.0 / 9.0) - TD2M_OFF
    u10_obs = sf[..., 4]
    v10_obs = sf[..., 5]
    wet_obs = np.where(np.isfinite(pr3), np.log1p(np.maximum(pr3, 0.0) * 10.0), np.nan).astype(np.float32)
    wet_bin = np.where(np.isfinite(pr3), (pr3 >= 0.01).astype(np.float32), np.nan).astype(np.float32)

    # Persistence references from F00
    s0_c = surf[idx0]
    mslp_p = s0_c[..., 0] - 1013.25
    t2m_p = (s0_c[..., 2] - 32.0) * (5.0 / 9.0) - T2M_OFF
    td2m_p = (s0_c[..., 3] - 32.0) * (5.0 / 9.0) - TD2M_OFF

    # Upper-air targets at valid hours divisible by 12
    up_t = np.full((bsz, n_l, n_rc, 3, 5), np.nan, dtype=np.float32)
    for li, ld in enumerate(leads):
        vh = hb + ld
        ok_u = (vh % 12) == 0
        if ok_u.any():
            up_t[ok_u, li] = upper[(vh[ok_u] - s_hr) // 12]

    targets = {
        "mslp_a": mslp_obs.astype(np.float32),
        "t2m_a": t2m_obs.astype(np.float32),
        "td2m_a": td2m_obs.astype(np.float32),
        "u10_ms": u10_obs.astype(np.float32),
        "v10_ms": v10_obs.astype(np.float32),
        "wet_log": wet_obs,
        "wet_bin": wet_bin,
        "up_t": up_t,
        "mslp_pers": mslp_p.astype(np.float32),
        "t2m_pers": t2m_p.astype(np.float32),
        "td2m_pers": td2m_p.astype(np.float32),
        "up_pers": upper[u0].astype(np.float32),
    }
    return s0_t, ctx_t, torch.from_numpy(hb).to(device=device, dtype=torch.long), targets


def _masked_l1(pred: Tensor, tgt: Tensor, scale: float) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return pred.sum() * 0.0
    return (pred[ok] - tgt[ok]).abs().mean() / scale


def _grad_l1(pred: Tensor, tgt: Tensor, pi: Tensor, pj: Tensor, scale: float) -> Tensor:
    dp = pred[..., pi] - pred[..., pj]
    dt = tgt[..., pi] - tgt[..., pj]
    ok = torch.isfinite(dt)
    if not ok.any():
        return pred.sum() * 0.0
    return (dp[ok] - dt[ok]).abs().mean() / scale


def _masked_bce(logit: Tensor, tgt: Tensor) -> Tensor:
    ok = torch.isfinite(tgt)
    if not ok.any():
        return logit.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logit[ok], tgt[ok])


@torch.inference_mode()
def evaluate_split(
    model: NeuralAtmosCore,
    split: dict,
    analyzer: NeuralAtmosAnalyzer,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r: tuple[np.ndarray, np.ndarray, np.ndarray],
    pairs: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    """Comprehensive verification on dev/test matching NeuralQGCore-v2 metrics + sharpness/wet/RH700."""
    model.eval()
    z8_bg, z7_bg, z5_bg = bg_r
    pi, pj = pairs
    issues = split["issues"]
    n_l = len(EVAL_LEADS)

    # Accumulators per lead
    fields = (
        "mslp_hpa", "temp_f", "dew_f", "wind10_ms",
        "z500_m", "z850_m", "z700_m",
        "t850_c", "td850_c", "t700_c", "td700_c",
        "wind500_ms", "wind850_ms", "wind700_ms",
    )
    sums = {f: np.zeros(n_l, np.float64) for f in fields}
    pers = {f: np.zeros(n_l, np.float64) for f in fields}
    cnts = {f: np.zeros(n_l, np.int64) for f in fields}

    # Gradient sharpness (pred vs obs abs diff across nearby pairs)
    g_pred = {"mslp": np.zeros(n_l, np.float64), "temp": np.zeros(n_l, np.float64)}
    g_obs = {"mslp": np.zeros(n_l, np.float64), "temp": np.zeros(n_l, np.float64)}
    g_err = {"mslp": np.zeros(n_l, np.float64), "temp": np.zeros(n_l, np.float64)}
    g_cnt = {"mslp": np.zeros(n_l, np.int64), "temp": np.zeros(n_l, np.int64)}

    # 700 hPa RH >= 90% and surface 3h wet >= 0.01" calibration
    rh90_y, rh90_p_aux, rh90_p_state = [], [], []
    rh90_obs_by_l = np.zeros(n_l, np.int64)
    rh90_n_by_l = np.zeros(n_l, np.int64)
    rh90_aux_by_l = np.zeros(n_l, np.float64)
    rh90_st_by_l = np.zeros(n_l, np.float64)

    wet_brier_sum = np.zeros(n_l, np.float64)
    wet_clim_sum = np.zeros(n_l, np.float64)
    wet_n = np.zeros(n_l, np.int64)
    wet_pos = np.zeros(n_l, np.int64)
    wet_y_sample, wet_p_sample = [], []

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        s0, ctx, ih, tg = _assemble_batch(split, hb, analyzer, EVAL_LEADS, device)
        out, aux = model(s0, ctx, ih, EVAL_LEADS, return_aux=True)

        ps = sample_sites(out[:, :, :6], s_cfg).cpu().numpy()   # (B, L, 6, N_q)
        pr = sample_sites(out[:, :, 6:], r_cfg).cpu().numpy()   # (B, L, 13, N_r)
        wl = torch.sigmoid(sample_sites(aux["wet_logit"], s_cfg)).squeeze(2).cpu().numpy()   # (B, L, N_q)
        sl = torch.sigmoid(sample_sites(aux["sat700_logit"], r_cfg)).cpu().numpy()           # (B, L, 2, N_r)

        def _add(key: str, pred_a: np.ndarray, obs_a: np.ndarray, pers_a: np.ndarray | None = None):
            for li in range(n_l):
                ok = np.isfinite(obs_a[:, li]) & np.isfinite(pred_a[:, li])
                if not ok.any():
                    continue
                sums[key][li] += float(np.abs(pred_a[:, li][ok] - obs_a[:, li][ok]).sum())
                cnts[key][li] += int(ok.sum())
                if pers_a is not None:
                    p_ref = pers_a if pers_a.ndim == 2 else (pers_a[:, 0] if pers_a.shape[1] == 1 else pers_a[:, li])
                    okp = ok & np.isfinite(p_ref)
                    if okp.any():
                        pers[key][li] += float(np.abs(p_ref[okp] - obs_a[:, li][okp]).sum())

        _add("mslp_hpa", ps[:, :, 0], tg["mslp_a"], tg["mslp_pers"])
        _add("temp_f", ps[:, :, 1] * 1.8, tg["t2m_a"] * 1.8, tg["t2m_pers"] * 1.8)
        _add("dew_f", ps[:, :, 2] * 1.8, tg["td2m_a"] * 1.8, tg["td2m_pers"] * 1.8)
        w10_p = np.hypot(ps[:, :, 3], ps[:, :, 4])
        w10_o = np.hypot(tg["u10_ms"], tg["v10_ms"])
        _add("wind10_ms", w10_p, w10_o)

        up_t = tg["up_t"]  # (B, L, N_r, 3[850,700,500], 5[tc,tdc,u,v,z])
        up_p = tg["up_pers"]
        _add("z850_m", pr[:, :, 0], up_t[..., 0, 4] - z8_bg[None, None], up_p[:, None, :, 0, 4] - z8_bg[None, None])
        _add("t850_c", pr[:, :, 1], up_t[..., 0, 0] - T850_OFF, up_p[:, None, :, 0, 0] - T850_OFF)
        _add("td850_c", pr[:, :, 2], up_t[..., 0, 1] - TD850_OFF, up_p[:, None, :, 0, 1] - TD850_OFF)
        _add("wind850_ms", np.hypot(pr[:, :, 3], pr[:, :, 4]), np.hypot(up_t[..., 0, 2], up_t[..., 0, 3]) * KT_TO_MS)

        _add("z700_m", pr[:, :, 5], up_t[..., 1, 4] - z7_bg[None, None], up_p[:, None, :, 1, 4] - z7_bg[None, None])
        _add("t700_c", pr[:, :, 6], up_t[..., 1, 0] - T700_OFF, up_p[:, None, :, 1, 0] - T700_OFF)
        _add("td700_c", pr[:, :, 7], up_t[..., 1, 1] - TD700_OFF, up_p[:, None, :, 1, 1] - TD700_OFF)
        _add("wind700_ms", np.hypot(pr[:, :, 8], pr[:, :, 9]), np.hypot(up_t[..., 1, 2], up_t[..., 1, 3]) * KT_TO_MS)

        _add("z500_m", pr[:, :, 10], up_t[..., 2, 4] - z5_bg[None, None], up_p[:, None, :, 2, 4] - z5_bg[None, None])
        _add("wind500_ms", np.hypot(pr[:, :, 11], pr[:, :, 12]), np.hypot(up_t[..., 2, 2], up_t[..., 2, 3]) * KT_TO_MS)

        # Station-pair spatial gradient sharpness (mslp & temp_f)
        for key, p_arr, o_arr in (("mslp", ps[:, :, 0], tg["mslp_a"]), ("temp", ps[:, :, 1] * 1.8, tg["t2m_a"] * 1.8)):
            for li in range(n_l):
                dp = p_arr[:, li, pi] - p_arr[:, li, pj]
                do = o_arr[:, li, pi] - o_arr[:, li, pj]
                ok = np.isfinite(dp) & np.isfinite(do)
                if ok.any():
                    g_pred[key][li] += float(np.abs(dp[ok]).sum())
                    g_obs[key][li] += float(np.abs(do[ok]).sum())
                    g_err[key][li] += float(np.abs(dp[ok] - do[ok]).sum())
                    g_cnt[key][li] += int(ok.sum())

        # 700 hPa RH >= 90%
        obs_t7 = up_t[..., 1, 0]
        obs_td7 = up_t[..., 1, 1]
        ok_rh = np.isfinite(obs_t7) & np.isfinite(obs_td7)
        obs_rh = np.where(ok_rh, magnus_rh(obs_t7, obs_td7), np.nan)
        pred_rh = magnus_rh(pr[:, :, 6] + T700_OFF, pr[:, :, 7] + TD700_OFF)
        for li in range(n_l):
            ok = ok_rh[:, li]
            if not ok.any():
                continue
            y90 = (obs_rh[:, li][ok] >= 0.90).astype(np.float32)
            pa = sl[:, li, 1][ok]
            ps90 = (pred_rh[:, li][ok] >= 0.90).astype(np.float32)
            rh90_obs_by_l[li] += int(y90.sum())
            rh90_n_by_l[li] += int(ok.sum())
            rh90_aux_by_l[li] += float(pa.sum())
            rh90_st_by_l[li] += float(ps90.sum())
            if EVAL_LEADS[li] >= 12:
                rh90_y.append(y90[::4])
                rh90_p_aux.append(pa[::4])
                rh90_p_state.append(pred_rh[:, li][ok][::4])

        # Surface 3h wet >= 0.01"
        wb = tg["wet_bin"]
        for li in range(n_l):
            ok = np.isfinite(wb[:, li])
            if not ok.any():
                continue
            yy = wb[:, li][ok]
            pp = wl[:, li][ok]
            wet_brier_sum[li] += float(((pp - yy) ** 2).sum())
            wet_n[li] += int(ok.sum())
            wet_pos[li] += int(yy.sum())
            if EVAL_LEADS[li] >= 12 and (i // batch_size) % 3 == 0:
                wet_y_sample.append(yy[::8])
                wet_p_sample.append(pp[::8])

    leads_rep: dict[str, dict] = {}
    for li, ld in enumerate(EVAL_LEADS):
        row: dict[str, dict] = {}
        for f in fields:
            if cnts[f][li] > 0:
                row[f] = {
                    "mae": round(float(sums[f][li] / cnts[f][li]), 4),
                    "pers": round(float(pers[f][li] / cnts[f][li]), 4) if pers[f][li] > 0 else 0.0,
                    "n": int(cnts[f][li]),
                }
        for key in ("mslp", "temp"):
            if g_cnt[key][li] > 0 and g_obs[key][li] > 0:
                row[f"grad_{key}"] = {
                    "ratio": round(float(g_pred[key][li] / g_obs[key][li]), 4),
                    "mae": round(float(g_err[key][li] / g_cnt[key][li]), 4),
                }
        if rh90_n_by_l[li] > 0:
            row["rh700_ge90"] = {
                "obs_pct": round(100.0 * float(rh90_obs_by_l[li] / rh90_n_by_l[li]), 2),
                "aux_mean_pct": round(100.0 * float(rh90_aux_by_l[li] / rh90_n_by_l[li]), 2),
                "state_pct": round(100.0 * float(rh90_st_by_l[li] / rh90_n_by_l[li]), 2),
                "n": int(rh90_n_by_l[li]),
            }
        if wet_n[li] > 0:
            p_base = float(wet_pos[li] / wet_n[li])
            b_ref = p_base * (1.0 - p_base)
            b_mod = float(wet_brier_sum[li] / wet_n[li])
            row["wet3h"] = {
                "brier": round(b_mod, 5),
                "brier_skill": round(1.0 - b_mod / max(b_ref, 1e-8), 4),
                "obs_pct": round(100.0 * p_base, 2),
                "n": int(wet_n[li]),
            }
        leads_rep[f"F{ld:02d}"] = row

    # Summary over F12..F60 matching NeuralQGCore-v2 eval_2026.json
    f12_idx = [i for i, ld in enumerate(EVAL_LEADS) if ld >= 12]
    summary: dict[str, float | None] = {}
    for f in fields:
        c = int(cnts[f][f12_idx].sum())
        if c > 0:
            summary[f"{f}_f12_60"] = round(float(sums[f][f12_idx].sum() / c), 4)
            if pers[f][f12_idx].sum() > 0:
                summary[f"{f}_f12_60_pers"] = round(float(pers[f][f12_idx].sum() / c), 4)
    for key in ("mslp", "temp"):
        go = float(g_obs[key][f12_idx].sum())
        gc = int(g_cnt[key][f12_idx].sum())
        if gc > 0 and go > 0:
            summary[f"grad_{key}_ratio_f12_60"] = round(float(g_pred[key][f12_idx].sum() / go), 4)
            summary[f"grad_{key}_mae_f12_60"] = round(float(g_err[key][f12_idx].sum() / gc), 4)
    if rh90_y:
        ry = np.concatenate(rh90_y)
        rpa = np.concatenate(rh90_p_aux)
        rps = np.concatenate(rh90_p_state)
        summary["rh700_ge90_aux_auc"] = round(_auc_binary(ry, rpa) or 0.0, 4)
        summary["rh700_ge90_state_auc"] = round(_auc_binary(ry, rps) or 0.0, 4)
        summary["rh700_ge90_obs_pct"] = round(100.0 * float(ry.mean()), 2)
    if wet_y_sample:
        wy = np.concatenate(wet_y_sample)
        wp = np.concatenate(wet_p_sample)
        wb_m = float(((wp - wy) ** 2).mean())
        p_b = float(wy.mean())
        summary["wet3h_auc_f12_60"] = round(_auc_binary(wy, wp) or 0.0, 4)
        summary["wet3h_brier_skill_f12_60"] = round(1.0 - wb_m / max(p_b * (1.0 - p_b), 1e-8), 4)

    return {"cycles": int(len(issues)), "summary": summary, "leads": leads_rep}


def _compute_loss(
    out: Tensor,
    aux: dict[str, Tensor],
    tg: dict[str, np.ndarray],
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r_t: tuple[Tensor, Tensor, Tensor],
    pi_t: Tensor,
    pj_t: Tensor,
    device: torch.device,
) -> tuple[Tensor, dict[str, float]]:
    z8_bg, z7_bg, z5_bg = bg_r_t
    ps = sample_sites(out[:, :, :6], s_cfg)  # (B, L, 6, N_q)
    pr = sample_sites(out[:, :, 6:], r_cfg)  # (B, L, 13, N_r)
    wl = sample_sites(aux["wet_logit"], s_cfg).squeeze(2)   # (B, L, N_q)
    sl = sample_sites(aux["sat700_logit"], r_cfg)           # (B, L, 2, N_r)

    def _to(a: np.ndarray) -> Tensor:
        return torch.from_numpy(a).to(device)

    mslp_t = _to(tg["mslp_a"])
    t2_t = _to(tg["t2m_a"])
    td2_t = _to(tg["td2m_a"])
    u10_t = _to(tg["u10_ms"])
    v10_t = _to(tg["v10_ms"])
    wet_l_t = _to(tg["wet_log"])
    wet_b_t = _to(tg["wet_bin"])
    up_t = _to(tg["up_t"])

    l_mslp = _masked_l1(ps[:, :, 0], mslp_t, 4.0)
    l_t2 = _masked_l1(ps[:, :, 1], t2_t, 4.0)
    l_td2 = _masked_l1(ps[:, :, 2], td2_t, 4.5)
    l_w10 = 0.5 * (_masked_l1(ps[:, :, 3], u10_t, 4.0) + _masked_l1(ps[:, :, 4], v10_t, 4.0))
    l_wet_st = _masked_l1(ps[:, :, 5], wet_l_t, 1.0)

    l_z8 = _masked_l1(pr[:, :, 0], up_t[..., 0, 4] - z8_bg[None, None], 30.0)
    l_t8 = _masked_l1(pr[:, :, 1], up_t[..., 0, 0] - T850_OFF, 4.0)
    l_td8 = _masked_l1(pr[:, :, 2], up_t[..., 0, 1] - TD850_OFF, 6.0)
    l_uv8 = 0.5 * (
        _masked_l1(pr[:, :, 3], up_t[..., 0, 2] * KT_TO_MS, 7.0)
        + _masked_l1(pr[:, :, 4], up_t[..., 0, 3] * KT_TO_MS, 7.0)
    )

    l_z7 = _masked_l1(pr[:, :, 5], up_t[..., 1, 4] - z7_bg[None, None], 35.0)
    l_t7 = _masked_l1(pr[:, :, 6], up_t[..., 1, 0] - T700_OFF, 4.0)
    l_td7 = _masked_l1(pr[:, :, 7], up_t[..., 1, 1] - TD700_OFF, 7.0)
    l_uv7 = 0.5 * (
        _masked_l1(pr[:, :, 8], up_t[..., 1, 2] * KT_TO_MS, 8.0)
        + _masked_l1(pr[:, :, 9], up_t[..., 1, 3] * KT_TO_MS, 8.0)
    )

    l_z5 = _masked_l1(pr[:, :, 10], up_t[..., 2, 4] - z5_bg[None, None], 45.0)
    l_uv5 = 0.5 * (
        _masked_l1(pr[:, :, 11], up_t[..., 2, 2] * KT_TO_MS, 9.0)
        + _masked_l1(pr[:, :, 12], up_t[..., 2, 3] * KT_TO_MS, 9.0)
    )

    # Spatial gradient preservation on nearby station pairs (penalizes front/low smearing)
    l_grad = (
        _grad_l1(ps[:, :, 0], mslp_t, pi_t, pj_t, 2.5)
        + _grad_l1(ps[:, :, 1], t2_t, pi_t, pj_t, 3.0)
        + _grad_l1(ps[:, :, 2], td2_t, pi_t, pj_t, 3.5)
    ) / 3.0

    # Auxiliary wet-event & 700 hPa saturation BCE
    l_wet_bce = _masked_bce(wl, wet_b_t)
    rh700 = magnus_rh(up_t[..., 1, 0], up_t[..., 1, 1])
    ok_rh = torch.isfinite(up_t[..., 1, 0]) & torch.isfinite(up_t[..., 1, 1])
    y85 = torch.where(ok_rh, (rh700 >= 0.85).float(), torch.full_like(rh700, float("nan")))
    y90 = torch.where(ok_rh, (rh700 >= 0.90).float(), torch.full_like(rh700, float("nan")))
    l_sat_bce = 0.5 * (_masked_bce(sl[:, :, 0], y85) + _masked_bce(sl[:, :, 1], y90))

    loss = (
        1.6 * l_mslp + 0.9 * l_t2 + 0.7 * l_td2 + 0.6 * l_w10 + 0.25 * l_wet_st
        + 0.7 * l_z8 + 0.5 * l_t8 + 0.45 * l_td8 + 0.45 * l_uv8
        + 0.7 * l_z7 + 0.55 * l_t7 + 0.65 * l_td7 + 0.45 * l_uv7
        + 1.1 * l_z5 + 0.7 * l_uv5
        + 0.35 * l_grad + 0.40 * l_wet_bce + 0.35 * l_sat_bce
    )
    parts = {
        "mslp": float(l_mslp.item() * 4.0),
        "z500": float(l_z5.item() * 45.0),
        "td700": float(l_td7.item() * 7.0),
        "wet_bce": float(l_wet_bce.item()),
        "sat_bce": float(l_sat_bce.item()),
        "grad": float(l_grad.item()),
    }
    return loss, parts


def _update_ema(ema: NeuralAtmosCore, model: NeuralAtmosCore, decay: float = 0.995) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "train", "verify"), required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--steps", type=int, default=11000)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--ckpt", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    LOG.info("NeuralAtmos-v1 stage=%s device=%s out=%s", args.stage, device, out_dir)

    sites = catalog()
    a_meta = arctic.load_stations()
    q_ids = target_ids(sites["surface"])
    s_conus = coordinates(sites["surface"])[q_ids][:, :2]
    r_conus = coordinates(sites["balloons"])[:, :2]
    s_arctic = np.array([[s["lon"], s["lat"]] for s in a_meta["surface"]], dtype=np.float32)
    r_arctic = np.array([[r["lon"], r["lat"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)

    grid = NeuralAtmosGrid()
    topo_path = ROOT / "topography.tif"
    an = NeuralAtmosAnalyzer(
        np.concatenate((s_conus, s_arctic), axis=0),
        np.concatenate((r_conus, r_arctic), axis=0),
        buoy_lonlat=b_coords,
        grid=grid,
        topo_path=topo_path if topo_path.is_file() else None,
    )
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(s_conus).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(r_conus).items()}
    bg_r = grid.background_heights(r_conus[:, 1])
    bg_r_t = tuple(torch.from_numpy(x).to(device) for x in bg_r)
    pairs = _build_station_pairs(s_conus)
    pi_t = torch.from_numpy(pairs[0]).to(device)
    pj_t = torch.from_numpy(pairs[1]).to(device)

    model = NeuralAtmosCore(grid=grid).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info("NeuralAtmosCore grid=%dx%d (%.0fkm) params=%d pairs=%d arctic=(%d,%d)",
             grid.nx, grid.ny, grid.dx_m / 1000.0, n_params, len(pairs[0]), len(s_arctic), len(r_arctic))

    if args.stage == "verify":
        ckpt_path = args.ckpt or (out_dir / "best_ema.pt")
        if not ckpt_path.is_file():
            ckpt_path = out_dir / "best.pt"
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        te = _load_split_ram(2026, 2027, q_ids, stride_h=12)
        rep = evaluate_split(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=16)
        rep["checkpoint"] = str(ckpt_path.name)
        rep["step"] = int(ck.get("step", -1))
        rep["params"] = n_params
        (out_dir / "eval_2026.json").write_text(json.dumps(rep, indent=2))
        sm = rep["summary"]
        LOG.info(
            "TEST 2026 NeuralAtmos-v1 (untouched, %d cycles): MSLP=%.4f (NQGv2=2.8078) | "
            "Z500=%.2f (34.86) | Z850=%.2f (23.12) | T=%.3f (4.808) | Td=%.3f (4.754) | "
            "W500=%.3f (8.024) | RH700>=90%% auxAUC=%.4f obs=%.2f%% | wet3h AUC=%.4f BS=%.4f | "
            "gradRatio MSLP=%.3f T=%.3f",
            rep["cycles"],
            sm.get("mslp_hpa_f12_60", 0), sm.get("z500_m_f12_60", 0), sm.get("z850_m_f12_60", 0),
            sm.get("temp_f_f12_60", 0), sm.get("dew_f_f12_60", 0), sm.get("wind500_ms_f12_60", 0),
            sm.get("rh700_ge90_aux_auc", 0), sm.get("rh700_ge90_obs_pct", 0),
            sm.get("wet3h_auc_f12_60", 0), sm.get("wet3h_brier_skill_f12_60", 0),
            sm.get("grad_mslp_ratio_f12_60", 0), sm.get("grad_temp_ratio_f12_60", 0),
        )
        return

    if args.stage == "smoke":
        tr = _load_split_ram(2024, 2025, q_ids, stride_h=12)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        rng = np.random.default_rng(args.seed)
        t0 = time.monotonic()
        for step in range(1, 21):
            leads = (3, 6, 9, 12, 18, 24) if step <= 10 else (3, 6, 12, 18, 24, 36, 48, 60)
            bsz = 8 if step <= 10 else 4
            hb = rng.choice(tr["issues"], size=bsz, replace=False)
            s0, ctx, ih, tg = _assemble_batch(tr, hb, an, leads, device, arctic_raob_drop=0.45, rng=rng)
            opt.zero_grad(set_to_none=True)
            out, aux = model(s0, ctx, ih, leads, return_aux=True)
            loss, parts = _compute_loss(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite smoke loss at step {step}: {parts}")
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            if step in (1, 10, 11, 20):
                LOG.info("SMOKE step %d/20 leads=%d loss=%.4f gnorm=%.3f %s elapsed=%.2fs",
                         step, len(leads), loss.item(), gnorm, parts, time.monotonic() - t0)
        eval_rep = evaluate_split(model, {**tr, "issues": tr["issues"][:16]}, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=8)
        LOG.info("SMOKE EVAL OK: %s", eval_rep["summary"])
        LOG.info("SMOKE OK (avg %.1f ms/step)", (time.monotonic() - t0) * 1000.0 / 20.0)
        return

    # Full training: 2014-2024 train (6-hourly), 2025 dev (12-hourly)
    tr = _load_split_ram(2014, 2025, q_ids, stride_h=6)
    dv = _load_split_ram(2025, 2026, q_ids, stride_h=12)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed)
    t0 = time.monotonic()
    last_t = t0
    best_obj = float("inf")
    best_ema_obj = float("inf")

    s_a = int(args.steps * (3000.0 / 11000.0))
    s_b = int(args.steps * (7000.0 / 11000.0))

    for step in range(1, args.steps + 1):
        model.train()
        if step <= s_a:
            leads_cur = (3, 6, 9, 12, 18, 24)
            bsz = 16
        elif step <= s_b:
            leads_cur = (3, 6, 12, 18, 24, 30, 36, 42, 48)
            bsz = 12
        else:
            leads_cur = (3, 6, 12, 18, 24, 36, 48, 60)
            bsz = 8

        hb = rng.choice(tr["issues"], size=bsz, replace=False)
        s0, ctx, ih, tg = _assemble_batch(tr, hb, an, leads_cur, device, arctic_raob_drop=0.45, rng=rng)
        opt.zero_grad(set_to_none=True)
        out, aux = model(s0, ctx, ih, leads_cur, return_aux=True)
        loss, parts = _compute_loss(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
        if not torch.isfinite(loss):
            LOG.warning("Skipping non-finite loss at step %d: %s", step, parts)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema, model, decay=0.995 if step > 200 else 0.96)

        if step in (1, 100) or step % 250 == 0 or step == args.steps:
            LOG.info("na-v1 step %d/%d B=%d maxF=%d loss=%.4f mslp=%.2f z5=%.1f td7=%.2f wet=%.3f sat=%.3f elapsed=%.1fs",
                     step, args.steps, bsz, leads_cur[-1], loss.item(),
                     parts["mslp"], parts["z500"], parts["td700"], parts["wet_bce"], parts["sat_bce"],
                     time.monotonic() - t0)
            now_t = time.monotonic()
            thermal_backoff(now_t - last_t)
            last_t = now_t

        if step % args.eval_every == 0 or step == args.steps:
            for tag, net, is_ema in (("raw", model, False), ("ema", ema, True)):
                rep = evaluate_split(net, dv, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=16)
                sm = rep["summary"]
                obj = (
                    sm["mslp_hpa_f12_60"]
                    + 0.05 * sm["z500_m_f12_60"]
                    + 0.04 * sm["z850_m_f12_60"]
                    + 0.12 * sm["temp_f_f12_60"]
                    + 0.10 * sm["dew_f_f12_60"]
                    + 0.12 * sm.get("td700_c_f12_60", 0.0)
                )
                LOG.info(
                    "DEV 2025 [%s] step %d: MSLP=%.4f | Z500=%.2f | Z850=%.2f | T=%.3f | Td=%.3f | "
                    "Td7=%.2f | RH90_auc=%.3f | wet_auc=%.3f BS=%.3f | gR_P=%.3f | obj=%.4f",
                    tag, step, sm["mslp_hpa_f12_60"], sm["z500_m_f12_60"], sm["z850_m_f12_60"],
                    sm["temp_f_f12_60"], sm["dew_f_f12_60"], sm.get("td700_c_f12_60", 0),
                    sm.get("rh700_ge90_aux_auc", 0), sm.get("wet3h_auc_f12_60", 0),
                    sm.get("wet3h_brier_skill_f12_60", 0), sm.get("grad_mslp_ratio_f12_60", 0), obj,
                )
                if not is_ema and obj < best_obj:
                    best_obj = obj
                    torch.save({
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "step": step, "params": n_params, "obj": obj,
                        "arctic_signature": a_meta["signature"],
                        "widths": model.widths,
                        "dev_2025": rep,
                    }, out_dir / "best.pt")
                    (out_dir / "eval_2025.json").write_text(json.dumps(rep, indent=2))
                if is_ema and obj < best_ema_obj:
                    best_ema_obj = obj
                    torch.save({
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "step": step, "params": n_params, "obj": obj,
                        "arctic_signature": a_meta["signature"],
                        "widths": model.widths,
                        "dev_2025": rep,
                    }, out_dir / "best_ema.pt")
                    (out_dir / "eval_2025_ema.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
