"""Train & strictly verify Wave 2 100% obs-only NeuralAtmos-v3 (21 km, 5-level, 3-sensor, 1h/3h).

Upgrades over `NeuralAtmos-v2`:
  1. 5-level global-reach DS-FiLM U-Net (`384 -> 192 -> 96 -> 48 -> 24x15`) with
     wider `(64, 96, 128, 160, 192)` stem so 101 multi-sensor channels never choke.
  2. Native assimilation of ALL THREE observation-only remote-sensing archives:
       - `goes_v2`: raw measured GOES-East/West ABI-L2-CMIPF (`C08/09/10/12/13/15`, 2019-2026)
       - `f00_refl_v2`: F00 CONUS NEXRAD composite mosaic (2020-2026)
       - `atms_v2`: NOAA-20/21 ATMS 183 GHz microwave moisture (`Ch 18-22` + pass age, 2023-2026)
     Each sensor has independent training dropout so live production stays rock-solid
     if any single feed drops out.
  3. Dual-rate continuous stepping: `1h` steps across `F00-F18` for crisp diurnal,
     frontal, and storm-initiation timing, seamlessly switching to `3h` steps `F18-F60`.
  4. Warm-start from verified `NeuralAtmos-v2` via exact group-aligned `warm_start_from_v2`.
  5. Rebalanced surface/precip loss (`REBALANCED_V3_LOSS_WEIGHTS`) restoring ~38%
     gradient share to MSLP/T2m/Td2m/W10/wet while retaining full 925/250 hPa skill.

Strict chronology:
  - Train: 2019-2024 (or 2014-2024) 6-hourly cycles
  - Dev:   2025 (12-hourly; strict checkpoint selection)
  - Test:  2026 (untouched; evaluated ALL sensors + `no_goes`, `no_refl`, `no_atms`,
           `obs_only` ablations + `1h` short-range F01-F18 metrics!)

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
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
from .atlantic_buoys import (
    STATIONS as ATLANTIC_BUOY_STATIONS,
    available_years as atlantic_buoy_years,
    history as atlantic_buoy_history,
)
from .buoys import STATIONS as BUOY_STATIONS
from .neural_atmos import (
    KT_TO_MS,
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
    NeuralAtmosV2Grid,
    T925_OFF,
    TD925_OFF,
)
from .neural_atmos_v3 import (
    NeuralAtmosV3Core,
    V3_VERSION,
    compute_loss_v3,
    decode_atms_ctx,
    decode_f00_refl_ctx,
    warm_start_from_v2,
)
from .records import coordinates, target_ids
from .train_neural_atmos import (
    EVAL_LEADS,
    _auc_binary,
    _buoy_uv_ms,
    _build_station_pairs,
    _precip_3h,
)
from .train_neural_atmos_v2 import _load_goes_years, _load_split_ram_v2

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "neural_atmos_v3"
GOES_DIR = ROOT / "goes_v2"
F00_REFL_DIR = ROOT / "f00_refl_v2"
ATMS_DIR = ROOT / "atms_v2"
INIT_V2_DEFAULT = ROOT / "training" / "neural_atmos_v2_mA_cont" / "best_ema.pt"

EVAL_LEADS_V3 = (1, 2, 3, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60)


def _load_f00_refl_years(
    start_yr: int,
    end_yr: int,
    refl_dir: Path = F00_REFL_DIR,
    *,
    half_res: bool = False,
) -> dict[int, np.ndarray]:
    """Load compact uint8 `(2, H, W)` F00 NEXRAD archive keyed by UTC epoch hour."""
    table: dict[int, np.ndarray] = {}
    if not refl_dir.is_dir():
        LOG.info("No f00_refl_v2 dir at %s; running without F00 radar", refl_dir)
        return table
    n_bytes = 0
    for y in range(start_yr, end_yr):
        p = refl_dir / f"f00_refl_v2_{y}_6h.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            hrs = z["hours"]
            data = z["data"]
            for i in range(len(hrs)):
                if (data[i, 1] != 0).any():
                    arr = data[i, :, ::2, ::2].copy() if (half_res and data.shape[-2] > 120) else data[i].copy()
                    table[int(hrs[i])] = arr
                    n_bytes += arr.nbytes
    LOG.info("Loaded f00_refl_v2 %d-%d: %d valid cycles (%.1f MB)", start_yr, end_yr - 1, len(table), n_bytes / 1e6)
    return table


def _load_atms_years(
    start_yr: int,
    end_yr: int,
    atms_dir: Path = ATMS_DIR,
    *,
    half_res: bool = False,
) -> dict[int, np.ndarray]:
    """Load compact uint8 `(6, H, W)` ATMS 183 GHz archive keyed by UTC epoch hour."""
    table: dict[int, np.ndarray] = {}
    if not atms_dir.is_dir():
        LOG.info("No atms_v2 dir at %s; running without ATMS microwave", atms_dir)
        return table
    n_bytes = 0
    for y in range(start_yr, end_yr):
        p = atms_dir / f"atms_v2_{y}_6h.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            hrs = z["hours"]
            data = z["data"]
            for i in range(len(hrs)):
                if (data[i, 5] != 0).any():
                    arr = data[i, :, ::2, ::2].copy() if (half_res and data.shape[-2] > 120) else data[i].copy()
                    table[int(hrs[i])] = arr
                    n_bytes += arr.nbytes
    LOG.info("Loaded atms_v2 %d-%d: %d valid cycles (%.1f MB)", start_yr, end_yr - 1, len(table), n_bytes / 1e6)
    return table


def _load_split_ram_v3(
    start_yr: int,
    end_yr: int,
    q_ids: np.ndarray,
    stride_h: int,
    goes_dir: Path = GOES_DIR,
    refl_dir: Path = F00_REFL_DIR,
    atms_dir: Path = ATMS_DIR,
    *,
    low_ram: bool = False,
    half_res: bool = False,
    use_atlantic_buoys: bool = True,
) -> dict:
    split = _load_split_ram_v2(
        start_yr, end_yr, q_ids, stride_h=stride_h, goes_dir=goes_dir, low_ram=low_ram, half_res=half_res,
    )
    if use_atlantic_buoys:
        b_first = int(split["buoy_first"])
        atl = atlantic_buoy_history(b_first, b_first + len(split["buoy"]))
        valid_pct = 100.0 * float(np.isfinite(atl[..., 0]).mean())
        split["buoy"] = np.concatenate((split["buoy"], atl), axis=1)
        LOG.info("Split %d-%d appended %d Atlantic buoys (total=%d, pres valid=%.1f%%)",
                 start_yr, end_yr, atl.shape[1], split["buoy"].shape[1], valid_pct)
    split["refl"] = _load_f00_refl_years(start_yr, end_yr, refl_dir, half_res=half_res)
    split["atms"] = _load_atms_years(start_yr, end_yr, atms_dir, half_res=half_res)
    n_r = int(sum(1 for h in split["issues"] if int(h) in split["refl"]))
    n_a = int(sum(1 for h in split["issues"] if int(h) in split["atms"]))
    LOG.info("Split %d-%d sensor hits: refl=%d/%d, atms=%d/%d", start_yr, end_yr, n_r, len(split["issues"]), n_a, len(split["issues"]))
    return split


def _assemble_batch_v3(
    split: dict,
    hb: np.ndarray,
    analyzer: NeuralAtmosV2Analyzer,
    leads: tuple[int, ...],
    device: torch.device,
    *,
    arctic_raob_drop: float = 0.0,
    sat_drop: float = 0.0,
    refl_drop: float = 0.0,
    atms_drop: float = 0.0,
    use_goes: bool = True,
    use_refl: bool = True,
    use_atms: bool = True,
    rng: np.random.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, dict[str, np.ndarray]]:
    s_hr = int(split["s_hr"])
    surf, upper = split["surf"], split["upper"]
    buoy, b_first = split["buoy"], int(split["buoy_first"])
    a_surf, a_raob = split["a_surf"], split["a_raob"]
    goes_tbl = split["goes"]
    refl_tbl = split.get("refl", {})
    atms_tbl = split.get("atms", {})

    idx0 = hb - s_hr
    u0 = idx0 // 12
    u_prev = np.maximum(0, u0 - 1)
    bsz = len(hb)
    n_rc = upper.shape[1]
    n_ra = a_raob.shape[1]
    ny, nx = analyzer.grid.ny, analyzer.grid.nx

    def _to_t(arr: np.ndarray) -> Tensor:
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device)

    b0_i = hb - b_first - 1

    def _bslice(off: int) -> np.ndarray:
        bi = b0_i - off
        ok = (bi >= 0) & (bi < len(buoy))
        out = np.full((bsz, buoy.shape[1], 5), np.nan, dtype=np.float32)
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
        g_arr = np.zeros((bsz, 6, ny, nx), dtype=np.uint8)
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

    refl_ctx_t = None
    if use_refl and refl_tbl:
        r_arr = np.zeros((bsz, 2, ny, nx), dtype=np.uint8)
        any_r = False
        for bi, h_val in enumerate(hb):
            if refl_drop > 0.0 and rng is not None and rng.random() < refl_drop:
                continue
            rc = refl_tbl.get(int(h_val))
            if rc is not None:
                r_arr[bi] = rc
                any_r = True
        if any_r:
            refl_ctx_t = decode_f00_refl_ctx(torch.from_numpy(r_arr).to(device))

    atms_ctx_t = None
    if use_atms and atms_tbl:
        a_arr = np.zeros((bsz, 6, ny, nx), dtype=np.uint8)
        any_a = False
        for bi, h_val in enumerate(hb):
            if atms_drop > 0.0 and rng is not None and rng.random() < atms_drop:
                continue
            ac = atms_tbl.get(int(h_val))
            if ac is not None:
                a_arr[bi] = ac
                any_a = True
        if any_a:
            atms_ctx_t = decode_atms_ctx(torch.from_numpy(a_arr).to(device))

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
        f00_refl_ctx=refl_ctx_t,
        atms_ctx=atms_ctx_t,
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


@torch.inference_mode()
def evaluate_split_v3(
    model: NeuralAtmosV3Core,
    split: dict,
    analyzer: NeuralAtmosV2Analyzer,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r: tuple[np.ndarray, ...],
    pairs: tuple[np.ndarray, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 4,
    short_1h_until: int = 18,
    use_goes: bool = True,
    use_refl: bool = True,
    use_atms: bool = True,
) -> dict:
    model.eval()
    z9_bg, z8_bg, z7_bg, z5_bg, z2_bg = bg_r
    pi, pj = pairs
    issues = split["issues"]
    eval_leads = EVAL_LEADS_V3 if short_1h_until >= 3 else EVAL_LEADS
    n_l = len(eval_leads)
    fields = (
        "mslp_hpa", "temp_f", "dew_f", "wind10_ms",
        "z925_m", "t925_c", "td925_c", "z850_m", "t850_c", "td850_c",
        "z700_m", "t700_c", "td700_c", "z500_m", "wind500_ms", "z250_m", "wind250_ms",
    )
    sums = {f: np.zeros(n_l, np.float64) for f in fields}
    cnts = {f: np.zeros(n_l, np.int64) for f in fields}
    g_pred = np.zeros(n_l, np.float64)
    g_obs = np.zeros(n_l, np.float64)
    rh90_y, rh90_p, wet_y, wet_p = [], [], [], []

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        s0, ctx, ih, tg = _assemble_batch_v3(
            split, hb, analyzer, eval_leads, device,
            use_goes=use_goes, use_refl=use_refl, use_atms=use_atms,
        )
        out, aux = model(s0, ctx, ih, eval_leads, short_1h_until=short_1h_until, return_aux=True)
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
            if eval_leads[li] >= 12:
                ok_rh = np.isfinite(up_t[:, li, :, 2, 0]) & np.isfinite(up_t[:, li, :, 2, 1])
                if ok_rh.any():
                    rh = magnus_rh(up_t[:, li, :, 2, 0][ok_rh], up_t[:, li, :, 2, 1][ok_rh])
                    rh90_y.append((rh >= 0.90).astype(np.float32)[::4])
                    rh90_p.append(sl[:, li, 1][ok_rh][::4])
            wb = tg["wet_bin"][:, li]
            ok_w = np.isfinite(wb)
            if ok_w.any() and eval_leads[li] >= 12 and (i // batch_size) % 3 == 0:
                wet_y.append(wb[ok_w][::8])
                wet_p.append(wl[:, li][ok_w][::8])

    f12 = [i for i, ld in enumerate(eval_leads) if ld >= 12]
    f01_06 = [i for i, ld in enumerate(eval_leads) if ld <= 6]
    summary = {
        f"{f}_f12_60": round(float(sums[f][f12].sum() / max(1, cnts[f][f12].sum())), 4)
        for f in fields if cnts[f][f12].sum() > 0
    }
    if f01_06:
        for f in ("mslp_hpa", "temp_f", "dew_f", "wind10_ms"):
            if cnts[f][f01_06].sum() > 0:
                summary[f"{f}_f01_06"] = round(float(sums[f][f01_06].sum() / cnts[f][f01_06].sum()), 4)
    if g_obs[f12].sum() > 0:
        summary["grad_mslp_ratio_f12_60"] = round(float(g_pred[f12].sum() / g_obs[f12].sum()), 4)
    if rh90_y:
        summary["rh700_ge90_aux_auc"] = round(_auc_binary(np.concatenate(rh90_y), np.concatenate(rh90_p)) or 0.0, 4)
    if wet_y:
        wy, wp = np.concatenate(wet_y), np.concatenate(wet_p)
        pb = float(wy.mean())
        bm = float(((wp - wy) ** 2).mean())
        summary["wet3h_auc_f12_60"] = round(_auc_binary(wy, wp) or 0.0, 4)
        summary["wet3h_brier_skill_f12_60"] = round(1.0 - bm / max(pb * (1.0 - pb), 1e-8), 4)
    return {
        "cycles": int(len(issues)),
        "short_1h_until": int(short_1h_until),
        "sensors": {"goes": bool(use_goes), "refl": bool(use_refl), "atms": bool(use_atms)},
        "summary": summary,
    }


def _update_ema(ema: NeuralAtmosV3Core, model: NeuralAtmosV3Core, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "train", "verify"), required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    ap.add_argument("--refl-dir", type=Path, default=F00_REFL_DIR)
    ap.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    ap.add_argument("--init-v2-ckpt", type=Path, default=INIT_V2_DEFAULT)
    ap.add_argument("--widths", type=int, nargs=5, default=[64, 96, 128, 160, 192])
    ap.add_argument("--batch-stages", type=int, nargs=3, default=[2, 2, 2])
    ap.add_argument("--accum-stages", type=int, nargs=3, default=[4, 4, 4])
    ap.add_argument("--short-1h-until", type=int, default=18)
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--seed", type=int, default=30101)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--train-start-year", type=int, default=2019)
    ap.add_argument("--train-stride-h", type=int, default=6)
    ap.add_argument("--half-res", action="store_true")
    ap.add_argument("--no-atlantic-buoys", action="store_true")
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
    use_atl = (not args.no_atlantic_buoys) and bool(atlantic_buoy_years())
    if use_atl:
        b_atl = np.array([[lon, lat] for lat, lon in ATLANTIC_BUOY_STATIONS.values()], dtype=np.float32)
        b_coords = np.concatenate((b_coords, b_atl), axis=0)
        LOG.info("Atlantic buoys ENABLED: %d total ocean buoys (%d Pacific/Gulf + %d Western Atlantic)",
                 len(b_coords), len(BUOY_STATIONS), len(b_atl))
    else:
        LOG.info("Atlantic buoys disabled or not yet archived; using %d Pacific/Gulf buoys", len(b_coords))

    grid = (
        NeuralAtmosV2Grid(nx=192, ny=120, dx_m=42000.0, dy_m=42000.0)
        if args.half_res
        else NeuralAtmosV2Grid()
    )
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

    model = NeuralAtmosV3Core(grid=grid, widths=tuple(args.widths), use_checkpoint=args.checkpoint).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info(
        "%s stage=%s device=%s grid=%dx%d widths=%s params=%d short_1h_until=%d ckpt=%s",
        V3_VERSION, args.stage, device, grid.nx, grid.ny, tuple(args.widths), n_params, args.short_1h_until, args.checkpoint,
    )

    if args.stage == "verify":
        ckpt_path = args.ckpt or (out_dir / "best_ema.pt")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state"])
        te = _load_split_ram_v3(
            2026, 2027, q_ids, stride_h=12,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            half_res=args.half_res, use_atlantic_buoys=use_atl,
        )
        rep_all = evaluate_split_v3(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, short_1h_until=args.short_1h_until, use_goes=True, use_refl=True, use_atms=True)
        rep_nogoes = evaluate_split_v3(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, short_1h_until=args.short_1h_until, use_goes=False, use_refl=True, use_atms=True)
        rep_norefl = evaluate_split_v3(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, short_1h_until=args.short_1h_until, use_goes=True, use_refl=False, use_atms=True)
        rep_noatms = evaluate_split_v3(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, short_1h_until=args.short_1h_until, use_goes=True, use_refl=True, use_atms=False)
        rep_obs = evaluate_split_v3(model, te, an, s_cfg, r_cfg, bg_r, pairs, device, batch_size=args.eval_batch, short_1h_until=args.short_1h_until, use_goes=False, use_refl=False, use_atms=False)
        rep = {
            "version": V3_VERSION,
            "checkpoint": ckpt_path.name,
            "step": int(ck.get("step", -1)),
            "params": n_params,
            "widths": list(args.widths),
            "all_sensors": rep_all,
            "no_goes": rep_nogoes,
            "no_refl": rep_norefl,
            "no_atms": rep_noatms,
            "obs_only": rep_obs,
        }
        (out_dir / "eval_2026.json").write_text(json.dumps(rep, indent=2) + "\n")
        LOG.info("TEST 2026 V3 ALL:      %s", rep_all["summary"])
        LOG.info("TEST 2026 V3 NO_GOES:  %s", rep_nogoes["summary"])
        LOG.info("TEST 2026 V3 NO_REFL:  %s", rep_norefl["summary"])
        LOG.info("TEST 2026 V3 NO_ATMS:  %s", rep_noatms["summary"])
        LOG.info("TEST 2026 V3 OBS_ONLY: %s", rep_obs["summary"])
        return

    if args.init_v2_ckpt is not None and args.init_v2_ckpt.is_file():
        ws = warm_start_from_v2(model, args.init_v2_ckpt)
        LOG.info("Warm-started NeuralAtmos-v3 from %s: %s", args.init_v2_ckpt, ws)

    if args.stage == "smoke":
        tr = _load_split_ram_v3(
            2024, 2025, q_ids, stride_h=12,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            half_res=args.half_res, use_atlantic_buoys=use_atl,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
        rng = np.random.default_rng(args.seed)
        t0 = time.monotonic()
        for step, leads in ((1, (1, 2, 3, 6, 12)), (2, (1, 3, 6, 12, 18, 24))):
            hb = rng.choice(tr["issues"], size=2, replace=False)
            s0, ctx, ih, tg = _assemble_batch_v3(tr, hb, an, leads, device, arctic_raob_drop=0.45, sat_drop=0.20, refl_drop=0.20, atms_drop=0.25, rng=rng)
            opt.zero_grad(set_to_none=True)
            out, aux = model(s0, ctx, ih, leads, short_1h_until=min(args.short_1h_until, 18), return_aux=True)
            loss, parts = compute_loss_v3(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite v3 smoke loss at step {step}: {parts}")
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            LOG.info("SMOKE v3 step %d/2 maxF=%d loss=%.4f gnorm=%.3f %s (%.2fs)", step, leads[-1], float(loss.item()), gnorm, parts, time.monotonic() - t0)
        return

    tr = _load_split_ram_v3(
        args.train_start_year, 2025, q_ids, stride_h=args.train_stride_h,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        half_res=args.half_res, use_atlantic_buoys=use_atl,
    )
    dv = _load_split_ram_v3(
        2025, 2026, q_ids, stride_h=12,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        half_res=args.half_res, use_atlantic_buoys=use_atl,
    )
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed)
    t0 = last_t = time.monotonic()
    best_obj = best_ema_obj = float("inf")

    s_a = int(args.steps * 0.25)
    s_b = int(args.steps * 0.55)
    for step in range(1, args.steps + 1):
        model.train()
        if step <= s_a:
            leads_cur, bsz, accum = (1, 2, 3, 6, 9, 12, 18, 24), args.batch_stages[0], args.accum_stages[0]
        elif step <= s_b:
            leads_cur, bsz, accum = (1, 3, 6, 12, 18, 24, 36, 48), args.batch_stages[1], args.accum_stages[1]
        else:
            leads_cur, bsz, accum = (1, 3, 6, 12, 18, 24, 36, 48, 60), args.batch_stages[2], args.accum_stages[2]

        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        parts = {}
        ok_step = True
        for _ in range(accum):
            hb = rng.choice(tr["issues"], size=bsz, replace=False)
            s0, ctx, ih, tg = _assemble_batch_v3(
                tr, hb, an, leads_cur, device,
                arctic_raob_drop=0.45, sat_drop=0.20, refl_drop=0.20, atms_drop=0.25, rng=rng,
            )
            out, aux = model(s0, ctx, ih, leads_cur, short_1h_until=args.short_1h_until, return_aux=True)
            loss, parts = compute_loss_v3(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                ok_step = False
                break
            (loss / float(accum)).backward()
            tot_loss += float(loss.item()) / float(accum)
        if not ok_step:
            LOG.warning("Skipping non-finite v3 step %d", step)
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        _update_ema(ema, model, decay=0.995 if step > 200 else 0.96)

        if step in (1, 100) or step % 200 == 0 or step == args.steps:
            LOG.info("na-v3 step %d/%d B=%dx%d maxF=%d loss=%.4f mslp=%.2f t2=%.2f z5=%.1f td7=%.2f wet=%.3f sat=%.3f elapsed=%.1fs",
                     step, args.steps, bsz, accum, leads_cur[-1], tot_loss,
                     parts.get("mslp", 0), parts.get("t2_f", 0), parts.get("z500", 0), parts.get("td700", 0),
                     parts.get("wet_bce", 0), parts.get("sat_bce", 0), time.monotonic() - t0)
            now_t = time.monotonic()
            thermal_backoff(now_t - last_t)
            last_t = now_t

        if step % args.eval_every == 0 or step == args.steps:
            for tag, net, is_ema in (("raw", model, False), ("ema", ema, True)):
                rep = evaluate_split_v3(
                    net, dv, an, s_cfg, r_cfg, bg_r, pairs, device,
                    batch_size=args.eval_batch, short_1h_until=args.short_1h_until,
                )
                sm = rep["summary"]
                # Keep identical selection scalar to v1/v2 for exact apples-to-apples DEV 2025 comparison
                obj = (
                    sm["mslp_hpa_f12_60"]
                    + 0.05 * sm["z500_m_f12_60"]
                    + 0.04 * sm["z850_m_f12_60"]
                    + 0.12 * sm["temp_f_f12_60"]
                    + 0.10 * sm["dew_f_f12_60"]
                    + 0.12 * sm.get("td700_c_f12_60", 0.0)
                )
                LOG.info(
                    "DEV 2025 v3 [%s] step %d: MSLP=%.4f | Z500=%.2f | Z850=%.2f | T=%.3f (F01-06=%.3f) | "
                    "Td=%.3f | Td7=%.2f | RH90_auc=%.3f | wet_auc=%.3f BS=%.3f | gR_P=%.3f | obj=%.4f",
                    tag, step, sm["mslp_hpa_f12_60"], sm["z500_m_f12_60"], sm["z850_m_f12_60"],
                    sm["temp_f_f12_60"], sm.get("temp_f_f01_06", 0), sm["dew_f_f12_60"],
                    sm.get("td700_c_f12_60", 0), sm.get("rh700_ge90_aux_auc", 0),
                    sm.get("wet3h_auc_f12_60", 0), sm.get("wet3h_brier_skill_f12_60", 0),
                    sm.get("grad_mslp_ratio_f12_60", 0), obj,
                )
                fname = "best_ema.pt" if is_ema else "best.pt"
                jname = "eval_2025_ema.json" if is_ema else "eval_2025.json"
                if (not is_ema and obj < best_obj) or (is_ema and obj < best_ema_obj):
                    if is_ema:
                        best_ema_obj = obj
                    else:
                        best_obj = obj
                    torch.save({
                        "version": V3_VERSION,
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "step": step, "params": n_params, "obj": obj,
                        "short_1h_until": int(args.short_1h_until),
                        "arctic_signature": a_meta["signature"],
                        "widths": tuple(args.widths),
                        "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m},
                        "dev_2025": rep,
                    }, out_dir / fname)
                    (out_dir / jname).write_text(json.dumps(rep, indent=2) + "\n")


if __name__ == "__main__":
    main()
