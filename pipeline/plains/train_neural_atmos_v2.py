"""Train & strictly verify 100% obs-only NeuralAtmos-v2 (21 km, 384x240, multi-sensor).

Supports dual-Mac parallel ensemble training (M5 Pro + M1 Pro independently):
  - M5 Pro member A: --widths 48 80 128 160 --seed 20101 --batch-stages 8 6 4 --accum-stages 1 1 1
  - M1 Pro member B: --widths 32 64 96 128  --seed 20202 --batch-stages 4 2 2 --accum-stages 2 3 2 --checkpoint

Extra 100% observation-only feeds (gracefully missing-masked with dropout):
  - 925 hPa boundary layer + 250 hPa jet stream RAOBs (already on disk 2014-2026)
  - GOES-East/West raw measured ABI-L2-CMIPF brightness temps (C08,C09,C10,C12,C13,C15)
    from `data/plains/conus/goes_v2/goes_v2_<YEAR>_12h.npz` (ZERO GFS-backed Level-2 retrievals!)
  - Optional NEXRAD F00 / ATMS slots cleanly masked when absent

Strict chronology:
  - Train: 2014-2024 (6-hourly cycles; GOES attached on matching 00/12Z cycles 2019-2024)
  - Dev:   2025 (12-hourly; strict checkpoint selection)
  - Test:  2026 (untouched; evaluated WITH and WITHOUT GOES to prove satellite gain!)
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoys import STATIONS as BUOY_STATIONS
from .neural_atmos import (
    KT_TO_MS,
    MPH_TO_MS,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    magnus_rh,
    sample_sites,
)
from .neural_atmos_v2 import (
    NeuralAtmosV2Analyzer,
    NeuralAtmosV2Core,
    NeuralAtmosV2Grid,
    T925_OFF,
    TD925_OFF,
)
from .observations import LEVELS
from .records import coordinates, surface_history, target_ids, upper_history
from .train_neural_atmos import (
    EVAL_LEADS,
    _auc_binary,
    _buoy_uv_ms,
    _build_station_pairs,
    _grad_l1,
    _masked_bce,
    _masked_l1,
    _merge_mslp_alt,
    _precip_3h,
)
from .train_synoptic import _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "neural_atmos_v2"
GOES_DIR = ROOT / "goes_v2"

IDX_925 = LEVELS.index(925)
IDX_850 = LEVELS.index(850)
IDX_700 = LEVELS.index(700)
IDX_500 = LEVELS.index(500)
IDX_250 = LEVELS.index(250)


def _load_goes_years(
    start_yr: int,
    end_yr: int,
    goes_dir: Path = GOES_DIR,
    *,
    half_res: bool = False,
) -> dict[int, np.ndarray]:
    """Load compact uint8 (6, H, W) GOES composites keyed by integer epoch hour."""
    table: dict[int, np.ndarray] = {}
    if not goes_dir.is_dir():
        LOG.info("No GOES-v2 directory at %s; running observation-only without GOES", goes_dir)
        return table
    n_bytes = 0
    for y in range(start_yr, end_yr):
        p = goes_dir / f"goes_v2_{y}_12h.npz"
        if not p.is_file():
            continue
        with np.load(p) as z:
            hrs = z["hours"]
            data = z["data"]
            # Copy slices into dict only for non-empty cycles to keep RAM tight
            for i in range(len(hrs)):
                if (data[i] != 0).any():
                    arr = data[i, :, ::2, ::2].copy() if half_res else data[i]
                    table[int(hrs[i])] = arr
                    n_bytes += arr.nbytes
    LOG.info("Loaded GOES-v2 %d-%d (half_res=%s): %d valid cycles (%.2f GB uint8 in RAM)", start_yr, end_yr - 1, half_res, len(table), n_bytes / 1e9)
    return table


def _load_split_ram_v2(
    start_yr: int,
    end_yr: int,
    q_ids: np.ndarray,
    stride_h: int,
    goes_dir: Path = GOES_DIR,
    *,
    low_ram: bool = False,
    half_res: bool = False,
) -> dict:
    s_hr = parse_date(f"{start_yr}-01-01")
    e_hr = parse_date(f"{end_yr}-01-01")
    surf_full = surface_history(s_hr, e_hr - 1)[:, q_ids]
    upper_full = upper_history(s_hr, e_hr - 1)
    buoy_obs, buoy_first = _load_buoy_range(start_yr, min(end_yr - 1, 2026))
    a_surf, a_raob, _ = arctic.history(s_hr, e_hr)

    s_dtype = np.float16 if low_ram else np.float32
    mslp_abs = surf_full[..., 6] + 1000.0
    alt_abs = surf_full[..., 7] + 1000.0
    p_merged = _merge_mslp_alt(mslp_abs, alt_abs)
    s_compact = np.stack((
        mslp_abs.astype(s_dtype),
        p_merged.astype(s_dtype),
        surf_full[..., 0].astype(s_dtype),
        surf_full[..., 1].astype(s_dtype),
        (surf_full[..., 2] * MPH_TO_MS).astype(s_dtype),
        (surf_full[..., 3] * MPH_TO_MS).astype(s_dtype),
        surf_full[..., 8].astype(s_dtype),
    ), axis=-1)
    del surf_full

    # 5 levels: [925, 850, 700, 500, 250]
    u_compact = upper_full[:, :, [IDX_925, IDX_850, IDX_700, IDX_500, IDX_250], :].astype(np.float32)
    del upper_full

    a_p_merged = _merge_mslp_alt(a_surf[..., 0], a_surf[..., 1])
    a_s_compact = np.stack((
        a_p_merged,
        a_surf[..., 2].astype(np.float32),
        a_surf[..., 3].astype(np.float32),
        (a_surf[..., 4] * MPH_TO_MS).astype(np.float32),
        (a_surf[..., 5] * MPH_TO_MS).astype(np.float32),
    ), axis=-1)
    del a_surf

    goes_tbl = _load_goes_years(start_yr, end_yr, goes_dir, half_res=half_res)

    max_h = min(
        e_hr - 61,
        s_hr + len(s_compact) - 61,
        s_hr + (len(u_compact) - 1) * 12 - 60,
        s_hr + len(a_s_compact) - 61,
    )
    issues = np.arange(s_hr + 24, max_h, stride_h, dtype=np.int64)
    issues = issues[issues % (12 if stride_h == 12 else 6) == 0]
    n_goes_hit = int(sum(1 for h in issues if int(h) in goes_tbl))
    LOG.info(
        "Loaded v2 RAM split %d-%d: %d cycles (stride=%dh, GOES hits=%d, surf=%.0fMB, upper=%.0fMB)",
        start_yr, end_yr, len(issues), stride_h, n_goes_hit, s_compact.nbytes / 1e6, u_compact.nbytes / 1e6,
    )
    return {
        "issues": issues,
        "s_hr": int(s_hr),
        "surf": s_compact,
        "upper": u_compact,
        "buoy": buoy_obs.astype(np.float32),
        "buoy_first": int(buoy_first),
        "a_surf": a_s_compact,
        "a_raob": a_raob.astype(np.float32),
        "goes": goes_tbl,
    }


def _assemble_batch_v2(
    split: dict,
    hb: np.ndarray,
    analyzer: NeuralAtmosV2Analyzer,
    leads: tuple[int, ...],
    device: torch.device,
    *,
    arctic_raob_drop: float = 0.0,
    sat_drop: float = 0.0,
    use_goes: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, np.ndarray]]:
    s_hr = int(split["s_hr"])
    surf, upper = split["surf"], split["upper"]
    buoy, b_first = split["buoy"], int(split["buoy_first"])
    a_surf, a_raob = split["a_surf"], split["a_raob"]
    goes_tbl = split["goes"]

    idx0 = hb - s_hr
    u0 = idx0 // 12
    u_prev = np.maximum(0, u0 - 1)
    bsz = len(hb)
    n_rc = upper.shape[1]
    n_ra = a_raob.shape[1]

    def _to_t(arr: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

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

    p0 = np.concatenate((surf[idx0, :, 1], a_surf[idx0, :, 0]), axis=1)
    pm3 = np.concatenate((surf[idx0 - 3, :, 1], a_surf[idx0 - 3, :, 0]), axis=1)
    pm6 = np.concatenate((surf[idx0 - 6, :, 1], a_surf[idx0 - 6, :, 0]), axis=1)
    t0 = np.concatenate((surf[idx0, :, 2], a_surf[idx0, :, 1]), axis=1)
    tm3 = np.concatenate((surf[idx0 - 3, :, 2], a_surf[idx0 - 3, :, 1]), axis=1)
    td0 = np.concatenate((surf[idx0, :, 3], a_surf[idx0, :, 2]), axis=1)
    u0_s = np.concatenate((surf[idx0, :, 4], a_surf[idx0, :, 3]), axis=1)
    v0_s = np.concatenate((surf[idx0, :, 5], a_surf[idx0, :, 4]), axis=1)
    pr0 = _precip_3h(surf, idx0)
    w_c = np.where(np.isfinite(pr0), np.log1p(np.maximum(pr0, 0.0) * 10.0), np.nan).astype(np.float32)
    wet0 = np.concatenate((w_c, np.full((bsz, a_surf.shape[1]), np.nan, dtype=np.float32)), axis=1)

    a_r0 = a_raob[u0].copy()
    a_rp = a_raob[u_prev].copy()
    if arctic_raob_drop > 0.0 and rng is not None:
        drop_mask = rng.random((bsz, n_ra)) < arctic_raob_drop
        a_r0[drop_mask] = np.nan
        a_rp[drop_mask] = np.nan
    nan_ar = np.full((bsz, n_ra), np.nan, dtype=np.float32)

    goes_t = None
    if use_goes and goes_tbl:
        g_arr = np.zeros((bsz, 6, analyzer.grid.ny, analyzer.grid.nx), dtype=np.uint8)
        any_g = False
        for bi, h_val in enumerate(hb):
            if sat_drop > 0.0 and rng is not None and rng.random() < sat_drop:
                continue
            sc = goes_tbl.get(int(h_val))
            if sc is not None:
                g_arr[bi] = sc
                any_g = True
        if any_g:
            goes_t = torch.from_numpy(g_arr).to(device)

    # upper levels order: 0=925, 1=850, 2=700, 3=500, 4=250
    s0_t, ctx_t = analyzer.build_inputs_torch(
        surf_mslp=_to_t(p0), surf_mslp_m3=_to_t(pm3), surf_mslp_m6=_to_t(pm6),
        surf_t_f=_to_t(t0), surf_t_m3_f=_to_t(tm3), surf_td_f=_to_t(td0),
        surf_u_ms=_to_t(u0_s), surf_v_ms=_to_t(v0_s), surf_wet3h=_to_t(wet0),
        raob_z925=_to_t(np.concatenate((upper[u0, :, 0, 4], nan_ar), axis=1)),
        raob_t925_c=_to_t(np.concatenate((upper[u0, :, 0, 0], nan_ar), axis=1)),
        raob_td925_c=_to_t(np.concatenate((upper[u0, :, 0, 1], nan_ar), axis=1)),
        raob_u925_kt=_to_t(np.concatenate((upper[u0, :, 0, 2], nan_ar), axis=1)),
        raob_v925_kt=_to_t(np.concatenate((upper[u0, :, 0, 3], nan_ar), axis=1)),
        raob_z850=_to_t(np.concatenate((upper[u0, :, 1, 4], a_r0[:, :, 1, 0]), axis=1)),
        raob_z850_m12=_to_t(np.concatenate((upper[u_prev, :, 1, 4], a_rp[:, :, 1, 0]), axis=1)),
        raob_t850_c=_to_t(np.concatenate((upper[u0, :, 1, 0], nan_ar), axis=1)),
        raob_td850_c=_to_t(np.concatenate((upper[u0, :, 1, 1], nan_ar), axis=1)),
        raob_u850_kt=_to_t(np.concatenate((upper[u0, :, 1, 2], a_r0[:, :, 1, 1]), axis=1)),
        raob_v850_kt=_to_t(np.concatenate((upper[u0, :, 1, 3], a_r0[:, :, 1, 2]), axis=1)),
        raob_z700=_to_t(np.concatenate((upper[u0, :, 2, 4], nan_ar), axis=1)),
        raob_z700_m12=_to_t(np.concatenate((upper[u_prev, :, 2, 4], nan_ar), axis=1)),
        raob_t700_c=_to_t(np.concatenate((upper[u0, :, 2, 0], nan_ar), axis=1)),
        raob_td700_c=_to_t(np.concatenate((upper[u0, :, 2, 1], nan_ar), axis=1)),
        raob_u700_kt=_to_t(np.concatenate((upper[u0, :, 2, 2], nan_ar), axis=1)),
        raob_v700_kt=_to_t(np.concatenate((upper[u0, :, 2, 3], nan_ar), axis=1)),
        raob_z500=_to_t(np.concatenate((upper[u0, :, 3, 4], a_r0[:, :, 0, 0]), axis=1)),
        raob_z500_m12=_to_t(np.concatenate((upper[u_prev, :, 3, 4], a_rp[:, :, 0, 0]), axis=1)),
        raob_u500_kt=_to_t(np.concatenate((upper[u0, :, 3, 2], a_r0[:, :, 0, 1]), axis=1)),
        raob_v500_kt=_to_t(np.concatenate((upper[u0, :, 3, 3], a_r0[:, :, 0, 2]), axis=1)),
        raob_z250=_to_t(np.concatenate((upper[u0, :, 4, 4], nan_ar), axis=1)),
        raob_z250_m12=_to_t(np.concatenate((upper[u_prev, :, 4, 4], nan_ar), axis=1)),
        raob_u250_kt=_to_t(np.concatenate((upper[u0, :, 4, 2], nan_ar), axis=1)),
        raob_v250_kt=_to_t(np.concatenate((upper[u0, :, 4, 3], nan_ar), axis=1)),
        buoy_mslp=_to_t(b0[:, :, 0]), buoy_mslp_m3=_to_t(bm3[:, :, 0]), buoy_mslp_m6=_to_t(bm6[:, :, 0]),
        buoy_t_c=_to_t(b0[:, :, 1]), buoy_td_c=_to_t(b0[:, :, 2]),
        buoy_u_ms=_to_t(bu0), buoy_v_ms=_to_t(bv0),
        goes_u8=goes_t,
    )

    leads_a = np.asarray(leads, dtype=np.int64)
    fut_h = hb[:, None] + leads_a - s_hr
    sf = surf[fut_h]
    n_q, n_l = sf.shape[2], len(leads)
    pr3 = np.empty((bsz, n_l, n_q), dtype=np.float32)
    for li in range(n_l):
        pr3[:, li] = _precip_3h(surf, fut_h[:, li])

    up_t = np.full((bsz, n_l, n_rc, 5, 5), np.nan, dtype=np.float32)
    for li, ld in enumerate(leads):
        vh = hb + ld
        ok_u = (vh % 12) == 0
        if ok_u.any():
            up_t[ok_u, li] = upper[(vh[ok_u] - s_hr) // 12]

    targets = {
        "mslp_a": (sf[..., 0] - 1013.25).astype(np.float32),
        "t2m_a": ((sf[..., 2] - 32.0) * (5.0 / 9.0) - T2M_OFF).astype(np.float32),
        "td2m_a": ((sf[..., 3] - 32.0) * (5.0 / 9.0) - TD2M_OFF).astype(np.float32),
        "u10_ms": sf[..., 4].astype(np.float32),
        "v10_ms": sf[..., 5].astype(np.float32),
        "wet_log": np.where(np.isfinite(pr3), np.log1p(np.maximum(pr3, 0.0) * 10.0), np.nan).astype(np.float32),
        "wet_bin": np.where(np.isfinite(pr3), (pr3 >= 0.01).astype(np.float32), np.nan).astype(np.float32),
        "up_t": up_t,
    }
    return s0_t, ctx_t, torch.from_numpy(hb).to(device=device, dtype=torch.long), targets


def _compute_loss_v2(
    out: Tensor,
    aux: dict[str, Tensor],
    tg: dict[str, np.ndarray],
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r_t: tuple[Tensor, ...],
    pi_t: Tensor,
    pj_t: Tensor,
    device: torch.device,
) -> tuple[Tensor, dict[str, float]]:
    z9_bg, z8_bg, z7_bg, z5_bg, z2_bg = bg_r_t
    ps = sample_sites(out[:, :, :6], s_cfg)
    pr = sample_sites(out[:, :, 6:], r_cfg)  # 21 channels: 925(5), 850(5), 700(5), 500(3), 250(3)
    wl = sample_sites(aux["wet_logit"], s_cfg).squeeze(2)
    sl = sample_sites(aux["sat700_logit"], r_cfg)

    def _to(a: np.ndarray) -> Tensor:
        return torch.from_numpy(a).to(device)

    mslp_t = _to(tg["mslp_a"])
    t2_t, td2_t = _to(tg["t2m_a"]), _to(tg["td2m_a"])
    u10_t, v10_t = _to(tg["u10_ms"]), _to(tg["v10_ms"])
    wet_l_t, wet_b_t = _to(tg["wet_log"]), _to(tg["wet_bin"])
    up_t = _to(tg["up_t"])

    l_mslp = _masked_l1(ps[:, :, 0], mslp_t, 4.0)
    l_t2 = _masked_l1(ps[:, :, 1], t2_t, 4.0)
    l_td2 = _masked_l1(ps[:, :, 2], td2_t, 4.5)
    l_w10 = 0.5 * (_masked_l1(ps[:, :, 3], u10_t, 4.0) + _masked_l1(ps[:, :, 4], v10_t, 4.0))
    l_wet_st = _masked_l1(ps[:, :, 5], wet_l_t, 1.0)

    # 925 (0..4)
    l_z9 = _masked_l1(pr[:, :, 0], up_t[..., 0, 4] - z9_bg[None, None], 28.0)
    l_t9 = _masked_l1(pr[:, :, 1], up_t[..., 0, 0] - T925_OFF, 4.0)
    l_td9 = _masked_l1(pr[:, :, 2], up_t[..., 0, 1] - TD925_OFF, 5.5)
    l_uv9 = 0.5 * (_masked_l1(pr[:, :, 3], up_t[..., 0, 2] * KT_TO_MS, 6.5) + _masked_l1(pr[:, :, 4], up_t[..., 0, 3] * KT_TO_MS, 6.5))

    # 850 (5..9)
    l_z8 = _masked_l1(pr[:, :, 5], up_t[..., 1, 4] - z8_bg[None, None], 30.0)
    l_t8 = _masked_l1(pr[:, :, 6], up_t[..., 1, 0] - T850_OFF, 4.0)
    l_td8 = _masked_l1(pr[:, :, 7], up_t[..., 1, 1] - TD850_OFF, 6.0)
    l_uv8 = 0.5 * (_masked_l1(pr[:, :, 8], up_t[..., 1, 2] * KT_TO_MS, 7.0) + _masked_l1(pr[:, :, 9], up_t[..., 1, 3] * KT_TO_MS, 7.0))

    # 700 (10..14)
    l_z7 = _masked_l1(pr[:, :, 10], up_t[..., 2, 4] - z7_bg[None, None], 35.0)
    l_t7 = _masked_l1(pr[:, :, 11], up_t[..., 2, 0] - T700_OFF, 4.0)
    l_td7 = _masked_l1(pr[:, :, 12], up_t[..., 2, 1] - TD700_OFF, 7.0)
    l_uv7 = 0.5 * (_masked_l1(pr[:, :, 13], up_t[..., 2, 2] * KT_TO_MS, 8.0) + _masked_l1(pr[:, :, 14], up_t[..., 2, 3] * KT_TO_MS, 8.0))

    # 500 (15..17) & 250 (18..20)
    l_z5 = _masked_l1(pr[:, :, 15], up_t[..., 3, 4] - z5_bg[None, None], 45.0)
    l_uv5 = 0.5 * (_masked_l1(pr[:, :, 16], up_t[..., 3, 2] * KT_TO_MS, 9.0) + _masked_l1(pr[:, :, 17], up_t[..., 3, 3] * KT_TO_MS, 9.0))
    l_z2 = _masked_l1(pr[:, :, 18], up_t[..., 4, 4] - z2_bg[None, None], 70.0)
    l_uv2 = 0.5 * (_masked_l1(pr[:, :, 19], up_t[..., 4, 2] * KT_TO_MS, 13.0) + _masked_l1(pr[:, :, 20], up_t[..., 4, 3] * KT_TO_MS, 13.0))

    l_grad = (
        _grad_l1(ps[:, :, 0], mslp_t, pi_t, pj_t, 2.5)
        + _grad_l1(ps[:, :, 1], t2_t, pi_t, pj_t, 3.0)
        + _grad_l1(ps[:, :, 2], td2_t, pi_t, pj_t, 3.5)
    ) / 3.0

    l_wet_bce = _masked_bce(wl, wet_b_t)
    rh700 = magnus_rh(up_t[..., 2, 0], up_t[..., 2, 1])
    ok_rh = torch.isfinite(up_t[..., 2, 0]) & torch.isfinite(up_t[..., 2, 1])
    y85 = torch.where(ok_rh, (rh700 >= 0.85).float(), torch.full_like(rh700, float("nan")))
    y90 = torch.where(ok_rh, (rh700 >= 0.90).float(), torch.full_like(rh700, float("nan")))
    l_sat_bce = 0.5 * (_masked_bce(sl[:, :, 0], y85) + _masked_bce(sl[:, :, 1], y90))

    loss = (
        1.6 * l_mslp + 0.9 * l_t2 + 0.7 * l_td2 + 0.6 * l_w10 + 0.25 * l_wet_st
        + 0.45 * l_z9 + 0.35 * l_t9 + 0.35 * l_td9 + 0.30 * l_uv9
        + 0.70 * l_z8 + 0.50 * l_t8 + 0.45 * l_td8 + 0.45 * l_uv8
        + 0.70 * l_z7 + 0.55 * l_t7 + 0.70 * l_td7 + 0.45 * l_uv7
        + 1.10 * l_z5 + 0.70 * l_uv5
        + 0.55 * l_z2 + 0.45 * l_uv2
        + 0.40 * l_grad + 0.45 * l_wet_bce + 0.40 * l_sat_bce
    )
    parts = {
        "mslp": float(l_mslp.item() * 4.0),
        "z500": float(l_z5.item() * 45.0),
        "td700": float(l_td7.item() * 7.0),
        "wet_bce": float(l_wet_bce.item()),
        "sat_bce": float(l_sat_bce.item()),
    }
    return loss, parts


@torch.inference_mode()
def evaluate_split_v2(
    model: NeuralAtmosV2Core,
    split: dict,
    analyzer: NeuralAtmosV2Analyzer,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r: tuple[np.ndarray, ...],
    pairs: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 8,
    use_goes: bool = True,
) -> dict:
    model.eval()
    z9_bg, z8_bg, z7_bg, z5_bg, z2_bg = bg_r
    pi, pj = pairs
    issues = split["issues"]
    n_l = len(EVAL_LEADS)
    fields = (
        "mslp_hpa", "temp_f", "dew_f", "wind10_ms",
        "z925_m", "t925_c", "td925_c", "z850_m", "t850_c", "td850_c",
        "z700_m", "t700_c", "td700_c", "z500_m", "wind500_ms", "z250_m", "wind250_ms",
    )
    sums = {f: np.zeros(n_l, np.float64) for f in fields}
    cnts = {f: np.zeros(n_l, np.int64) for f in fields}
    g_pred = np.zeros(n_l, np.float64)
    g_obs = np.zeros(n_l, np.float64)
    rh90_y, rh90_p_aux, wet_y, wet_p = [], [], [], []
    wet_brier_sum = np.zeros(n_l, np.float64)
    wet_n = np.zeros(n_l, np.int64)
    wet_pos = np.zeros(n_l, np.int64)

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        s0, ctx, ih, tg = _assemble_batch_v2(split, hb, analyzer, EVAL_LEADS, device, use_goes=use_goes)
        out, aux = model(s0, ctx, ih, EVAL_LEADS, return_aux=True)
        ps = sample_sites(out[:, :, :6], s_cfg).cpu().numpy()
        pr = sample_sites(out[:, :, 6:], r_cfg).cpu().numpy()
        wl = torch.sigmoid(sample_sites(aux["wet_logit"], s_cfg)).squeeze(2).cpu().numpy()
        sl = torch.sigmoid(sample_sites(aux["sat700_logit"], r_cfg)).cpu().numpy()

        def _add(key: str, pred_a: np.ndarray, obs_a: np.ndarray):
            for li in range(n_l):
                ok = np.isfinite(obs_a[:, li]) & np.isfinite(pred_a[:, li])
                if ok.any():
                    sums[key][li] += float(np.abs(pred_a[:, li][ok] - obs_a[:, li][ok]).sum())
                    cnts[key][li] += int(ok.sum())

        _add("mslp_hpa", ps[:, :, 0], tg["mslp_a"])
        _add("temp_f", ps[:, :, 1] * 1.8, tg["t2m_a"] * 1.8)
        _add("dew_f", ps[:, :, 2] * 1.8, tg["td2m_a"] * 1.8)
        _add("wind10_ms", np.hypot(ps[:, :, 3], ps[:, :, 4]), np.hypot(tg["u10_ms"], tg["v10_ms"]))
        up_t = tg["up_t"]
        _add("z925_m", pr[:, :, 0], up_t[..., 0, 4] - z9_bg[None, None])
        _add("t925_c", pr[:, :, 1], up_t[..., 0, 0] - T925_OFF)
        _add("td925_c", pr[:, :, 2], up_t[..., 0, 1] - TD925_OFF)
        _add("z850_m", pr[:, :, 5], up_t[..., 1, 4] - z8_bg[None, None])
        _add("t850_c", pr[:, :, 6], up_t[..., 1, 0] - T850_OFF)
        _add("td850_c", pr[:, :, 7], up_t[..., 1, 1] - TD850_OFF)
        _add("z700_m", pr[:, :, 10], up_t[..., 2, 4] - z7_bg[None, None])
        _add("t700_c", pr[:, :, 11], up_t[..., 2, 0] - T700_OFF)
        _add("td700_c", pr[:, :, 12], up_t[..., 2, 1] - TD700_OFF)
        _add("z500_m", pr[:, :, 15], up_t[..., 3, 4] - z5_bg[None, None])
        _add("wind500_ms", np.hypot(pr[:, :, 16], pr[:, :, 17]), np.hypot(up_t[..., 3, 2], up_t[..., 3, 3]) * KT_TO_MS)
        _add("z250_m", pr[:, :, 18], up_t[..., 4, 4] - z2_bg[None, None])
        _add("wind250_ms", np.hypot(pr[:, :, 19], pr[:, :, 20]), np.hypot(up_t[..., 4, 2], up_t[..., 4, 3]) * KT_TO_MS)

        for li in range(n_l):
            dp = ps[:, li, 0, pi] - ps[:, li, 0, pj]
            do = tg["mslp_a"][:, li, pi] - tg["mslp_a"][:, li, pj]
            ok = np.isfinite(dp) & np.isfinite(do)
            if ok.any():
                g_pred[li] += float(np.abs(dp[ok]).sum())
                g_obs[li] += float(np.abs(do[ok]).sum())
            if EVAL_LEADS[li] >= 12:
                ok_rh = np.isfinite(up_t[:, li, :, 2, 0]) & np.isfinite(up_t[:, li, :, 2, 1])
                if ok_rh.any():
                    rh = magnus_rh(up_t[:, li, :, 2, 0][ok_rh], up_t[:, li, :, 2, 1][ok_rh])
                    rh90_y.append((rh >= 0.90).astype(np.float32)[::4])
                    rh90_p_aux.append(sl[:, li, 1][ok_rh][::4])
            wb = tg["wet_bin"][:, li]
            ok_w = np.isfinite(wb)
            if ok_w.any():
                yy, pp = wb[ok_w], wl[:, li][ok_w]
                wet_brier_sum[li] += float(((pp - yy) ** 2).sum())
                wet_n[li] += int(ok_w.sum())
                wet_pos[li] += int(yy.sum())
                if EVAL_LEADS[li] >= 12 and (i // batch_size) % 3 == 0:
                    wet_y.append(yy[::8])
                    wet_p.append(pp[::8])

    f12 = [i for i, ld in enumerate(EVAL_LEADS) if ld >= 12]
    summary = {
        f"{f}_f12_60": round(float(sums[f][f12].sum() / max(1, cnts[f][f12].sum())), 4)
        for f in fields if cnts[f][f12].sum() > 0
    }
    if g_obs[f12].sum() > 0:
        summary["grad_mslp_ratio_f12_60"] = round(float(g_pred[f12].sum() / g_obs[f12].sum()), 4)
    if rh90_y:
        summary["rh700_ge90_aux_auc"] = round(_auc_binary(np.concatenate(rh90_y), np.concatenate(rh90_p_aux)) or 0.0, 4)
    if wet_y:
        wy, wp = np.concatenate(wet_y), np.concatenate(wet_p)
        pb = float(wy.mean())
        bm = float(((wp - wy) ** 2).mean())
        summary["wet3h_auc_f12_60"] = round(_auc_binary(wy, wp) or 0.0, 4)
        summary["wet3h_brier_skill_f12_60"] = round(1.0 - bm / max(pb * (1.0 - pb), 1e-8), 4)
    return {"cycles": int(len(issues)), "use_goes": bool(use_goes), "summary": summary}


def _update_ema(ema: NeuralAtmosV2Core, model: NeuralAtmosV2Core, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "train", "verify"), required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    ap.add_argument("--widths", type=int, nargs=4, default=[48, 80, 128, 160])
    ap.add_argument("--batch-stages", type=int, nargs=3, default=[8, 6, 4])
    ap.add_argument("--accum-stages", type=int, nargs=3, default=[1, 1, 1])
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=9.0e-4)
    ap.add_argument("--seed", type=int, default=20101)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--eval-batch", type=int, default=8)
    ap.add_argument("--train-start-year", type=int, default=2014)
    ap.add_argument("--train-stride-h", type=int, default=6)
    ap.add_argument("--low-ram", action="store_true")
    ap.add_argument("--half-res", action="store_true")
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--stage-c-only", action="store_true")
    ap.add_argument("--ckpt", type=Path, default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()

    sites = catalog()
    a_meta = arctic.load_stations()
    q_ids = target_ids(sites["surface"])
    s_conus = coordinates(sites["surface"])[q_ids][:, :2]
    r_conus = coordinates(sites["balloons"])[:, :2]
    s_arctic = np.array([[s["lon"], s["lat"]] for s in a_meta["surface"]], dtype=np.float32)
    r_arctic = np.array([[r["lon"], r["lat"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)

    grid = (
        NeuralAtmosV2Grid(nx=192, ny=120, dx_m=42000.0, dy_m=42000.0)
        if args.half_res
        else NeuralAtmosV2Grid()
    )
    res_km = int(round(grid.dx_m / 1000.0))
    topo = ROOT / "topography.tif"
    an = NeuralAtmosV2Analyzer(
        np.concatenate((s_conus, s_arctic), axis=0),
        np.concatenate((r_conus, r_arctic), axis=0),
        buoy_lonlat=b_coords,
        grid=grid,
        topo_path=topo if topo.is_file() else None,
    )
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(s_conus).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(r_conus).items()}
    bg_r = grid.background_heights(r_conus[:, 1])
    bg_r_t = tuple(torch.from_numpy(x).to(device) for x in bg_r)
    pairs = _build_station_pairs(s_conus)
    pi_t, pj_t = torch.from_numpy(pairs[0]).to(device), torch.from_numpy(pairs[1]).to(device)

    model = NeuralAtmosV2Core(grid=grid, widths=tuple(args.widths), use_checkpoint=args.checkpoint).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info(
        "NeuralAtmos-v2 stage=%s device=%s grid=%dx%d (%dkm) widths=%s params=%d ckpt=%s batch=%s accum=%s",
        args.stage, device, grid.nx, grid.ny, res_km, tuple(args.widths), n_params, args.checkpoint,
        args.batch_stages, args.accum_stages,
    )

    if args.stage == "verify":
        ckpt_path = args.ckpt or (out_dir / "best_ema.pt")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        te = _load_split_ram_v2(2026, 2027, q_ids, stride_h=12, goes_dir=args.goes_dir, half_res=args.half_res)
        rep_with = evaluate_split_v2(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, use_goes=True)
        rep_no = evaluate_split_v2(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, use_goes=False)
        rep = {"checkpoint": ckpt_path.name, "step": int(ck.get("step", -1)), "params": n_params, "widths": list(args.widths), "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m}, "with_goes": rep_with, "without_goes": rep_no}
        (out_dir / "eval_2026.json").write_text(json.dumps(rep, indent=2))
        LOG.info("TEST 2026 WITH GOES: %s", rep_with["summary"])
        LOG.info("TEST 2026 NO GOES:   %s", rep_no["summary"])
        return

    if args.stage == "smoke":
        tr = _load_split_ram_v2(2024, 2025, q_ids, stride_h=12, goes_dir=args.goes_dir, half_res=args.half_res)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        rng = np.random.default_rng(args.seed)
        t0 = time.monotonic()
        for step in range(1, 7):
            leads = (3, 6, 12, 18, 24) if step <= 3 else (3, 6, 12, 18, 24, 36, 48, 60)
            bsz = args.batch_stages[0] if step <= 3 else args.batch_stages[2]
            hb = rng.choice(tr["issues"], size=bsz, replace=False)
            s0, ctx, ih, tg = _assemble_batch_v2(tr, hb, an, leads, device, arctic_raob_drop=0.45, sat_drop=0.20, rng=rng)
            opt.zero_grad(set_to_none=True)
            out, aux = model(s0, ctx, ih, leads, return_aux=True)
            loss, parts = _compute_loss_v2(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite smoke loss at step {step}: {parts}")
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            LOG.info("SMOKE v2 step %d/6 B=%d maxF=%d loss=%.4f gnorm=%.3f %s (%.2fs)", step, bsz, leads[-1], loss.item(), gnorm, parts, time.monotonic() - t0)
        ev = evaluate_split_v2(model, {**tr, "issues": tr["issues"][:8]}, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=min(4, args.eval_batch))
        LOG.info("SMOKE v2 EVAL OK: %s", ev["summary"])
        return

    if args.init_ckpt is not None:
        ck_init = torch.load(args.init_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck_init["state"], strict=True)
        LOG.info("Warm-started NeuralAtmos-v2 from %s (step=%s)", args.init_ckpt, ck_init.get("step"))

    tr = _load_split_ram_v2(
        args.train_start_year, 2025, q_ids, stride_h=args.train_stride_h,
        goes_dir=args.goes_dir, low_ram=args.low_ram, half_res=args.half_res,
    )
    dv = _load_split_ram_v2(2025, 2026, q_ids, stride_h=12, goes_dir=args.goes_dir, low_ram=args.low_ram, half_res=args.half_res)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed)
    t0 = last_t = time.monotonic()
    best_obj = best_ema_obj = float("inf")
    s_a = 0 if args.stage_c_only else int(args.steps * (3000.0 / 11000.0))
    s_b = 0 if args.stage_c_only else int(args.steps * (7000.0 / 11000.0))

    prev_stage = 0
    for step in range(1, args.steps + 1):
        model.train()
        if step <= s_a:
            stage_id, leads_cur, bsz, accum = 1, (3, 6, 9, 12, 18, 24), args.batch_stages[0], args.accum_stages[0]
        elif step <= s_b:
            stage_id, leads_cur, bsz, accum = 2, (3, 6, 12, 18, 24, 30, 36, 42, 48), args.batch_stages[1], args.accum_stages[1]
        else:
            stage_id, leads_cur, bsz, accum = 3, (3, 6, 12, 18, 24, 36, 48, 60), args.batch_stages[2], args.accum_stages[2]
        if args.low_ram and stage_id != prev_stage and device.type == "mps":
            torch.mps.empty_cache()
        prev_stage = stage_id

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        parts = {}
        ok_step = True
        for _ in range(accum):
            hb = rng.choice(tr["issues"], size=bsz, replace=False)
            s0, ctx, ih, tg = _assemble_batch_v2(tr, hb, an, leads_cur, device, arctic_raob_drop=0.45, sat_drop=0.20, rng=rng)
            out, aux = model(s0, ctx, ih, leads_cur, return_aux=True)
            loss, parts = _compute_loss_v2(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                ok_step = False
                break
            (loss / float(accum)).backward()
            tot_loss += float(loss.item()) / float(accum)
        if not ok_step:
            LOG.warning("Skipping non-finite step %d", step)
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema, model, decay=0.995 if step > 200 else 0.96)

        if step in (1, 100) or step % 250 == 0 or step == args.steps:
            LOG.info("na-v2 step %d/%d B=%dx%d maxF=%d loss=%.4f mslp=%.2f z5=%.1f td7=%.2f wet=%.3f sat=%.3f elapsed=%.1fs",
                     step, args.steps, bsz, accum, leads_cur[-1], tot_loss,
                     parts.get("mslp", 0), parts.get("z500", 0), parts.get("td700", 0),
                     parts.get("wet_bce", 0), parts.get("sat_bce", 0), time.monotonic() - t0)
            now_t = time.monotonic()
            thermal_backoff(now_t - last_t)
            last_t = now_t

        if step % args.eval_every == 0 or step == args.steps:
            for tag, net, is_ema in (("raw", model, False), ("ema", ema, True)):
                rep = evaluate_split_v2(net, dv, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, use_goes=True)
                if args.low_ram and device.type == "mps":
                    torch.mps.empty_cache()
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
                    "DEV 2025 v2 [%s] step %d: MSLP=%.4f | Z500=%.2f | Z850=%.2f | T=%.3f | Td=%.3f | "
                    "Td7=%.2f | RH90_auc=%.3f | wet_auc=%.3f BS=%.3f | gR_P=%.3f | obj=%.4f",
                    tag, step, sm["mslp_hpa_f12_60"], sm["z500_m_f12_60"], sm["z850_m_f12_60"],
                    sm["temp_f_f12_60"], sm["dew_f_f12_60"], sm.get("td700_c_f12_60", 0),
                    sm.get("rh700_ge90_aux_auc", 0), sm.get("wet3h_auc_f12_60", 0),
                    sm.get("wet3h_brier_skill_f12_60", 0), sm.get("grad_mslp_ratio_f12_60", 0), obj,
                )
                fname = "best_ema.pt" if is_ema else "best.pt"
                jname = "eval_2025_ema.json" if is_ema else "eval_2025.json"
                if (not is_ema and obj < best_obj) or (is_ema and obj < best_ema_obj):
                    if is_ema:
                        best_ema_obj = obj
                    else:
                        best_obj = obj
                    torch.save({
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "step": step, "params": n_params, "obj": obj,
                        "arctic_signature": a_meta["signature"],
                        "widths": tuple(args.widths),
                        "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m},
                        "dev_2025": rep,
                    }, out_dir / fname)
                    (out_dir / jname).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
