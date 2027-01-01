#!/usr/bin/env python3
"""Train, select on 2025 dev, and strictly verify 100% obs-only `ReflFlow-v4`.

Two-stage upgrade over live `fart-refl-gen-v2`:
  - Stage 1 (`synoptic`): Full-domain `384x240` (`21 km`) autoregressive `3h`
    `SynopticReflRolloutV4` (`F00 -> F60`, 20 steps), driven by frozen
    `NeuralAtmos-v3` 3D physics + winds AND 100% obs-only `goes_flow_v1`
    optical-flow winds, vorticity, and divergence.
  - Stage 2 (`detail`): Warm-started `3 km` `ReflDetailNetV4` trained on the
    exact matched `1772 / 659 / 659` tiles with the 4 synoptic rollout channels.
  - Stage 3 (`verify`): Strict untouched-2026 head-to-head verification against
    live `sharp_v2_best.pt` (`verification_2026.json`).

Strict chronology: Train 2020-2024 | Dev 2025 | Untouched Test 2026.
Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .observations import instant
from .neural_atmos_v3 import REFL_DBZ_MIN, REFL_DBZ_STEP
from .plains_v8 import build_na_v3_inputs_from_arrays, load_neural_atmos_v3_core
from .records import History, coordinates, target_ids
from .refl_flow_v4 import (
    ADVECT_LEADS_V4,
    COND_V4_CH,
    GOES_FLOW_CTX_CH,
    SYN_EXTRA_CH,
    VERSION_V4,
    ReflDetailNetV4,
    SynopticReflRolloutV4,
    build_synoptic_tile_features,
    decode_goes_flow_ctx,
    extract_synoptic_refl_driver,
)
from .refl_gen import (
    CLEAR_DBZ,
    DBZ_SCALE,
    MIN_DBZ,
    TILE,
    correlated_noise_torch,
    coverage_calibration_loss,
    dbz_to_norm_torch,
    norm_to_dbz,
    radial_psd_loss,
    regional_conservation_loss,
)
from .refl_gen_v2 import (
    COND_V2_CH,
    ReflSharpNetV2,
    apply_dry_guardrail_v2,
    eval_v2_gate_metrics,
    false_alarm_penalty_loss,
)
from .train_neural_atmos_v2 import _load_goes_years
from .train_neural_atmos_v3 import _load_atms_years, _load_f00_refl_years
from .train_plains_v7 import _build_na_v2_analyzer, _slice_goes_u8
from .train_plains_v8 import (
    _buoy_coords_38,
    _load_buoy_range_38,
    _slice_obs_for_na_v3,
    _slice_sensor_u8,
)
from .train_refl_gen import (
    CTX_PATH,
    EXT_LEADS,
    RADAR_DIR,
    V1_DIR,
    _crop_center_144_to_128,
    _tile_lonlat,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "refl_flow_v4_20261231"
NA_V3_CKPT_DEFAULT = ROOT / "training" / "neural_atmos_v3_mA_20261229" / "best_ema.pt"
V2_CKPT_DEFAULT = ROOT / "training" / "refl_gen_v2_mp_20261229" / "sharp_v2_best.pt"
V3_DATASET_DIR = ROOT / "training" / "refl_gen_v3_20261230" / "dataset"
V2_DATASET_DIR = ROOT / "training" / "refl_gen_v2_20261229" / "dataset"
GOES_DIR = ROOT / "goes_v2"
GOES_FLOW_DIR = ROOT / "goes_flow_v1"
F00_REFL_DIR = ROOT / "f00_refl_v2"
ATMS_DIR = ROOT / "atms_v2"

SUPERVISED_LEADS = (6, 12, 18, 24, 30, 36, 42, 48, 54, 60)
SUPERVISED_IDX = tuple(ADVECT_LEADS_V4.index(h) - 1 for h in SUPERVISED_LEADS)


def _load_goes_flow_years(years: list[int], folder: Path = GOES_FLOW_DIR) -> dict[int, np.ndarray]:
    """Load optional `goes_flow_v1_{year}_12h.npz` packets (graceful empty dict if absent)."""
    tbl: dict[int, np.ndarray] = {}
    for y in years:
        p = folder / f"goes_flow_v1_{y}_12h.npz"
        if not p.is_file():
            continue
        with np.load(p) as z:
            hrs = np.asarray(z["hours"], dtype=np.int64)
            data = np.asarray(z["data"], dtype=np.uint8)
        for i, h in enumerate(hrs):
            tbl[int(h)] = data[i]
    LOG.info("Loaded goes_flow_v1: %d cycles (%.1f MB)", len(tbl), sum(v.nbytes for v in tbl.values()) / 1e6)
    return tbl


def _slice_goes_flow_u8(tbl: dict[int, np.ndarray], hb: np.ndarray, ny: int, nx: int) -> np.ndarray:
    """Strictly causal nearest `<= h` lookup (up to 6h old) for `goes_flow_v1` uint8 packets."""
    out = np.zeros((len(hb), 9, ny, nx), dtype=np.uint8)
    if not tbl:
        return out
    for i, h in enumerate(hb):
        hi = int(h)
        for back in (0, 6):
            rec = tbl.get(hi - back)
            if rec is not None:
                out[i] = rec
                break
    return out


def _decode_refl_norm_mask(u8_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode `f00_refl_v2` uint8 `(B, 2, NY, NX)` -> `(r_norm [0..1], mask [0/1])`."""
    r_u8 = u8_2[:, 0:1]
    m_u8 = u8_2[:, 1:2]
    mask = (m_u8 != 0).astype(np.float32)
    echo = (r_u8 != 0) & (m_u8 != 0)
    dbz = np.where(echo, REFL_DBZ_MIN + (r_u8.astype(np.float32) - 1.0) * REFL_DBZ_STEP, 0.0)
    r_norm = np.where(echo & (dbz >= MIN_DBZ), np.clip(dbz, 0.0, 65.0) / DBZ_SCALE, 0.0).astype(np.float32)
    return r_norm, mask


def _soft_csi_loss(pred_p: Tensor, target_b: Tensor, mask: Tensor) -> Tensor:
    p = pred_p * mask
    y = target_b * mask
    inter = (p * y).sum()
    union = (p + y - p * y).sum().clamp_min(1.0)
    return 1.0 - inter / union


def _soft_fss_loss(pred_p: Tensor, target_b: Tensor, mask: Tensor, win: int = 5) -> Tensor:
    pad = win // 2
    pm = pred_p * mask
    tm = target_b * mask
    fp = F.avg_pool2d(pm, win, stride=1, padding=pad)
    ft = F.avg_pool2d(tm, win, stride=1, padding=pad)
    fw = F.avg_pool2d(mask, win, stride=1, padding=pad)
    ok = (fw > 0.25).float()
    num = ((fp - ft).square() * ok).sum()
    den = ((fp.square() + ft.square()) * ok).sum().clamp_min(1.0e-4)
    return num / den


def _grad_sharp_loss(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    dx_p = pred[..., 1:] - pred[..., :-1]
    dx_t = target[..., 1:] - target[..., :-1]
    mx = mask[..., 1:] * mask[..., :-1]
    dy_p = pred[..., 1:, :] - pred[..., :-1, :]
    dy_t = target[..., 1:, :] - target[..., :-1, :]
    my = mask[..., 1:, :] * mask[..., :-1, :]
    lx = (F.l1_loss(dx_p * mx, dx_t * mx, reduction="sum")) / mx.sum().clamp_min(1.0)
    ly = (F.l1_loss(dy_p * my, dy_t * my, reduction="sum")) / my.sum().clamp_min(1.0)
    return 0.5 * (lx + ly)


def _synoptic_loss(
    out: dict[str, Tensor],
    targets_r: Tensor,
    targets_m: Tensor,
    wet_p_sup: Tensor,
) -> Tensor:
    """Masked multi-horizon synoptic loss + offshore wet-logit consistency."""
    r_pred = out["r_syn"][:, SUPERVISED_IDX]
    p20_l = out["p20_logit"][:, SUPERVISED_IDX]
    p35_l = out["p35_logit"][:, SUPERVISED_IDX]
    bsz, n_s, _, ny, nx = r_pred.shape

    rp = r_pred.reshape(bsz * n_s, 1, ny, nx)
    tr = targets_r.reshape(bsz * n_s, 1, ny, nx)
    tm = targets_m.reshape(bsz * n_s, 1, ny, nx)
    l20 = p20_l.reshape(bsz * n_s, 1, ny, nx)
    l35 = p35_l.reshape(bsz * n_s, 1, ny, nx)

    denom = tm.sum().clamp_min(1.0)
    y_echo = (tr > 0.0).float()
    y20 = (tr >= (20.0 / DBZ_SCALE)).float()
    y35 = (tr >= (35.0 / DBZ_SCALE)).float()
    w_r = 1.0 + 12.0 * y_echo + 20.0 * y20
    l_hub = (F.smooth_l1_loss(rp, tr, beta=0.05, reduction="none") * w_r * tm).sum() / (w_r * tm).sum().clamp_min(1.0)

    p20 = torch.sigmoid(l20)
    p35 = torch.sigmoid(l35)
    bce20 = (F.binary_cross_entropy_with_logits(l20, y20, reduction="none") * tm).sum() / denom
    bce35 = (F.binary_cross_entropy_with_logits(l35, y35, reduction="none") * tm).sum() / denom
    csi20_l = _soft_csi_loss(p20, y20, tm)
    csi35_l = _soft_csi_loss(p35, y35, tm)
    fss20 = 0.5 * (_soft_fss_loss(p20, y20, tm, win=5) + _soft_fss_loss(p20, y20, tm, win=9))
    fss35 = 0.5 * (_soft_fss_loss(p35, y35, tm, win=5) + _soft_fss_loss(p35, y35, tm, win=9))
    sharp = _grad_sharp_loss(rp, tr, tm)
    off = 1.0 - tm
    wp = wet_p_sup.reshape(bsz * n_s, 1, ny, nx)
    off_cons = (F.smooth_l1_loss(p20, wp.clamp(0.0, 1.0), beta=0.1, reduction="none") * off).sum() / off.sum().clamp_min(1.0)
    return (
        1.50 * l_hub
        + 0.35 * bce20
        + 0.25 * bce35
        + 0.35 * csi20_l
        + 0.20 * csi35_l
        + 0.30 * fss20
        + 0.15 * fss35
        + 0.40 * sharp
        + 0.05 * off_cons
    )


def _update_ema(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _eval_fss_binary(pred_b: np.ndarray, obs_b: np.ndarray, mask: np.ndarray, win: int = 5) -> float:
    ok = mask > 0.5
    if not ok.any():
        return float("nan")
    fp = cv2.blur((pred_b * mask).astype(np.float32), (win, win), borderType=cv2.BORDER_REPLICATE)
    ft = cv2.blur((obs_b * mask).astype(np.float32), (win, win), borderType=cv2.BORDER_REPLICATE)
    fw = cv2.blur(mask.astype(np.float32), (win, win), borderType=cv2.BORDER_REPLICATE)
    m = fw > 0.25
    if not m.any():
        return float("nan")
    num = float(np.sum((fp[m] - ft[m]) ** 2))
    den = float(np.sum(fp[m] ** 2 + ft[m] ** 2))
    if den < 1.0e-6:
        return float("nan")
    return 1.0 - num / den


def _csi(pred_b: np.ndarray, obs_b: np.ndarray, mask: np.ndarray) -> float:
    m = mask > 0.5
    tp = int(((pred_b > 0.5) & (obs_b > 0.5) & m).sum())
    fp = int(((pred_b > 0.5) & (obs_b <= 0.5) & m).sum())
    fn = int(((pred_b <= 0.5) & (obs_b > 0.5) & m).sum())
    return float(tp / max(1, tp + fp + fn))


def _load_runtime_context(na3_ckpt: Path, device: torch.device):
    sites = catalog()
    s_coords = coordinates(sites["surface"])
    b_coords = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    h_min = int(datetime(2020, 1, 1, 0, tzinfo=UTC).timestamp() // 3600) - 72
    h_max = int(datetime(2026, 12, 27, 0, tzinfo=UTC).timestamp() // 3600)
    hist = History.load(h_min, h_max)
    a_surf, a_raob, _ = arctic.history(h_min, h_max)
    s_lo = h_min
    buoy_obs_38, _, buoy_first = _load_buoy_range_38(2020, 2026)
    buoy_coords_38 = _buoy_coords_38()
    na3_core, na3_meta = load_neural_atmos_v3_core(na3_ckpt, device=device)
    na3_core.eval().requires_grad_(False)
    na3_grid = na3_core.grid
    half_res = na3_grid.ny == 120
    goes_tbl = _load_goes_years(2020, 2027, GOES_DIR, half_res=half_res)
    gf_tbl = _load_goes_flow_years(list(range(2019, 2027)), GOES_FLOW_DIR)
    refl_tbl = _load_f00_refl_years(2020, 2027, F00_REFL_DIR, half_res=half_res)
    atms_tbl = _load_atms_years(2020, 2027, ATMS_DIR, half_res=half_res)
    an = _build_na_v2_analyzer(s_coords, b_coords, as_coords, ar_coords, buoy_coords_38, na3_grid)
    return {
        "hist": hist, "a_surf": a_surf, "a_raob": a_raob, "s_lo": s_lo,
        "buoy_obs_38": buoy_obs_38, "buoy_first": buoy_first,
        "goes_tbl": goes_tbl, "gf_tbl": gf_tbl, "refl_tbl": refl_tbl, "atms_tbl": atms_tbl,
        "na3_core": na3_core, "na3_grid": na3_grid, "na3_meta": na3_meta, "an": an, "q_all": q_all,
    }


def _collect_valid_issues(refl_tbl: dict[int, np.ndarray], lo_y: int, hi_y: int) -> np.ndarray:
    t0 = int(datetime(lo_y, 1, 1, 0, tzinfo=UTC).timestamp() // 3600)
    t1 = int(datetime(hi_y, 1, 1, 0, tzinfo=UTC).timestamp() // 3600)
    issues = []
    for h in sorted(refl_tbl):
        if not (t0 <= h < t1) or (h % 6) != 0:
            continue
        if all((h + ld) in refl_tbl for ld in SUPERVISED_LEADS):
            issues.append(h)
    return np.asarray(issues, dtype=np.int64)


@torch.inference_mode()
def _eval_synoptic_split(
    model: SynopticReflRolloutV4,
    ctx: dict,
    issues: np.ndarray,
    device: torch.device,
    *,
    max_cycles: int = 120,
) -> dict:
    model.eval()
    na3 = ctx["na3_core"]
    an = ctx["an"]
    ny, nx = an.grid.ny, an.grid.nx
    _, lon_2d = an.grid.latlon()
    west_m = (lon_2d < -116.0).astype(np.float32)
    east_m = (lon_2d > -82.0).astype(np.float32)
    all_m = np.ones((ny, nx), dtype=np.float32)
    regions = {"conus": all_m, "west": west_m, "east": east_m}

    step = max(1, len(issues) // max(1, max_cycles))
    sel = issues[::step][:max_cycles]
    metrics: dict[str, dict[str, list[float]]] = {
        r: {"csi20": [], "csi35": [], "fss20": [], "fss35": [], "r_csi20": [], "r_fss20": [], "na3_csi20": [], "pers_csi20": []}
        for r in regions
    }
    coh_num = coh_den = 0.0

    for h in sel:
        hb = np.array([int(h)], dtype=np.int64)
        kw = _slice_obs_for_na_v3(ctx["hist"], ctx["a_surf"], ctx["a_raob"], ctx["s_lo"], ctx["buoy_obs_38"], ctx["buoy_first"], hb, ctx["q_all"])
        goes_u8 = _slice_goes_u8(ctx["goes_tbl"], hb, ny, nx, use_goes=True)
        refl_u8 = _slice_sensor_u8(ctx["refl_tbl"], hb, 2, ny, nx, enabled=True)
        atms_u8 = _slice_sensor_u8(ctx["atms_tbl"], hb, 6, ny, nx, enabled=True)
        gf_u8 = _slice_goes_flow_u8(ctx["gf_tbl"], hb, ny, nx)

        s0, c_o = build_na_v3_inputs_from_arrays(an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw)
        ih_t = torch.from_numpy(hb).to(device)
        traj, aux = na3(s0, c_o, ih_t, ADVECT_LEADS_V4, short_1h_until=0, return_aux=True)
        drv = extract_synoptic_refl_driver(na3, traj, c_o, aux["wet_logit"], aux["sat700_logit"])
        gf_ctx = decode_goes_flow_ctx(gf_u8, device=device)

        r0_np, m0_np = _decode_refl_norm_mask(refl_u8)
        r0_t = torch.from_numpy(r0_np).to(device)
        m0_t = torch.from_numpy(m0_np).to(device)
        out = model(r0_t, m0_t, drv, gf_ctx, ih_t)
        r_pred = out["r_syn"][0, :, 0].cpu().numpy()
        p20 = (torch.sigmoid(out["p20_logit"][0, :, 0]).cpu().numpy() >= 0.35).astype(np.float32)
        p35 = (torch.sigmoid(out["p35_logit"][0, :, 0]).cpu().numpy() >= 0.25).astype(np.float32)
        r20 = (r_pred >= (20.0 / DBZ_SCALE)).astype(np.float32)
        wp = torch.sigmoid(aux["wet_logit"][0, 1:, 0]).cpu().numpy()
        pers20 = (r0_np[0, 0] >= (20.0 / DBZ_SCALE)).astype(np.float32)

        for si, ld in zip(SUPERVISED_IDX, SUPERVISED_LEADS):
            tu8 = ctx["refl_tbl"][int(h) + ld][None]
            tr_np, tm_np = _decode_refl_norm_mask(tu8)
            tr, tm = tr_np[0, 0], tm_np[0, 0]
            y20 = (tr >= (20.0 / DBZ_SCALE)).astype(np.float32)
            y35 = (tr >= (35.0 / DBZ_SCALE)).astype(np.float32)
            for rn, rm in regions.items():
                mm = tm * rm
                if mm.sum() < 200:
                    continue
                metrics[rn]["csi20"].append(_csi(p20[si], y20, mm))
                metrics[rn]["fss20"].append(_eval_fss_binary(p20[si], y20, mm, win=5))
                metrics[rn]["r_csi20"].append(_csi(r20[si], y20, mm))
                metrics[rn]["r_fss20"].append(_eval_fss_binary(r20[si], y20, mm, win=5))
                if int(((y35 > 0.5) & (mm > 0.5)).sum()) > 0:
                    metrics[rn]["csi35"].append(_csi(p35[si], y35, mm))
                    metrics[rn]["fss35"].append(_eval_fss_binary(p35[si], y35, mm, win=5))
                metrics[rn]["na3_csi20"].append(_csi((wp[si] >= 0.45).astype(np.float32), y20, mm))
                metrics[rn]["pers_csi20"].append(_csi(pers20, y20, mm))
        # Temporal coherence between adjacent 6h frames
        for a, b in zip(SUPERVISED_IDX[:-1], SUPERVISED_IDX[1:]):
            x, y = r_pred[a].ravel(), r_pred[b].ravel()
            coh_num += float(np.dot(x - x.mean(), y - y.mean()))
            coh_den += float(np.linalg.norm(x - x.mean()) * np.linalg.norm(y - y.mean()) + 1.0e-6)

    summary = {
        "n_cycles": int(len(sel)),
        "temporal_corr_6h": round(coh_num / max(coh_den, 1.0e-6), 4),
        "regions": {
            rn: {k: round(float(np.nanmean(v)), 4) if v else float("nan") for k, v in d.items()}
            for rn, d in metrics.items()
        },
    }
    return summary


def run_smoke(out_dir: Path, device: torch.device) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ny, nx = 240, 384
    syn = SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16, use_checkpoint=True).to(device)
    r0 = torch.rand(1, 1, ny, nx, device=device) * 0.4
    m0 = torch.ones(1, 1, ny, nx, device=device)
    drv = torch.randn(1, len(ADVECT_LEADS_V4), 18, ny, nx, device=device) * 0.2
    gf = torch.randn(1, GOES_FLOW_CTX_CH, ny, nx, device=device) * 0.2
    ih = torch.tensor([12], dtype=torch.long, device=device)
    out = syn(r0, m0, drv, gf, ih)
    tr = torch.rand(1, len(SUPERVISED_LEADS), 1, ny, nx, device=device) * 0.4
    tm = torch.ones_like(tr)
    loss = _synoptic_loss(out, tr, tm, torch.rand_like(tr))
    loss.backward()
    assert torch.isfinite(loss).item(), "Non-finite synoptic smoke loss"
    LOG.info("SMOKE Stage 1 SynopticReflRolloutV4 OK (loss=%.4f, params=%d)", float(loss.item()), sum(p.numel() for p in syn.parameters()))

    v2 = ReflSharpNetV2().to(device).eval()
    v4 = ReflDetailNetV4(padding_mode="zeros").to(device).eval()
    v4.warm_start_from_v2(v2.state_dict())
    cond2 = torch.rand(1, COND_V2_CH, TILE, TILE, device=device) * 0.5
    cond4 = torch.cat((cond2, torch.rand(1, SYN_EXTRA_CH, TILE, TILE, device=device)), dim=1)
    sc = torch.rand(1, 8, device=device)
    z0 = torch.randn(1, 1, TILE, TILE, device=device)
    with torch.inference_mode():
        diff = float((v4.sample(cond4, sc, z0=z0) - v2.sample(cond2, sc, z0=z0)).abs().max().item())
    assert diff < 1.0e-5, f"Warm-start parity diff too large: {diff}"
    v4_rep = ReflDetailNetV4(padding_mode="replicate").to(device)
    v4_rep.warm_start_from_v2(v2.state_dict())
    out_d = v4_rep(z0, cond4, sc)
    out_d.mean().backward()
    LOG.info("SMOKE Stage 2 ReflDetailNetV4 OK (warm_start_diff=%.2e, rep_fwd_bwd=OK, params=%d)", diff, sum(p.numel() for p in v4_rep.parameters()))


def run_synoptic(args: argparse.Namespace, device: torch.device) -> Path:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _load_runtime_context(args.na3_ckpt, device)
    na3 = ctx["na3_core"]
    an = ctx["an"]
    ny, nx = an.grid.ny, an.grid.nx

    tr_issues = _collect_valid_issues(ctx["refl_tbl"], 2020, 2025)
    dev_issues = _collect_valid_issues(ctx["refl_tbl"], 2025, 2026)
    test_issues = _collect_valid_issues(ctx["refl_tbl"], 2026, 2027)
    LOG.info("SynopticReflRolloutV4 splits: train=%d dev=%d test=%d", len(tr_issues), len(dev_issues), len(test_issues))
    if len(tr_issues) < 100 or len(dev_issues) < 20:
        raise RuntimeError("Insufficient valid f00_refl_v2 sequences for Stage 1 training")

    model = SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16, use_checkpoint=True).to(device)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.syn_lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.syn_steps, eta_min=args.syn_lr * 0.05)

    rng = np.random.default_rng(4041)
    best_score = -1.0e9
    best_path = out_dir / "synoptic_v4_best.pt"
    t0 = time.monotonic()

    for step in range(1, args.syn_steps + 1):
        t_step = time.monotonic()
        model.train()
        hb = rng.choice(tr_issues, size=args.syn_batch, replace=False)
        kw = _slice_obs_for_na_v3(ctx["hist"], ctx["a_surf"], ctx["a_raob"], ctx["s_lo"], ctx["buoy_obs_38"], ctx["buoy_first"], hb, ctx["q_all"])
        goes_u8 = _slice_goes_u8(ctx["goes_tbl"], hb, ny, nx, use_goes=True)
        refl_u8 = _slice_sensor_u8(ctx["refl_tbl"], hb, 2, ny, nx, enabled=True)
        atms_u8 = _slice_sensor_u8(ctx["atms_tbl"], hb, 6, ny, nx, enabled=True)
        gf_u8 = _slice_goes_flow_u8(ctx["gf_tbl"], hb, ny, nx)

        with torch.no_grad():
            s0, c_o = build_na_v3_inputs_from_arrays(an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw)
            ih_t = torch.from_numpy(hb.astype(np.int64)).to(device)
            traj, aux = na3(s0, c_o, ih_t, ADVECT_LEADS_V4, short_1h_until=0, return_aux=True)
            drv = extract_synoptic_refl_driver(na3, traj, c_o, aux["wet_logit"], aux["sat700_logit"])
            gf_ctx = decode_goes_flow_ctx(gf_u8, device=device)
            wp_sup = torch.sigmoid(aux["wet_logit"][:, [i + 1 for i in SUPERVISED_IDX]])

        r0_np, m0_np = _decode_refl_norm_mask(refl_u8)
        tr_list, tm_list = [], []
        for ld in SUPERVISED_LEADS:
            tu8 = np.stack([ctx["refl_tbl"][int(h) + ld] for h in hb], axis=0)
            rr, mm = _decode_refl_norm_mask(tu8)
            tr_list.append(rr)
            tm_list.append(mm)
        tr_t = torch.from_numpy(np.stack(tr_list, axis=1)).to(device)
        tm_t = torch.from_numpy(np.stack(tm_list, axis=1)).to(device)

        opt.zero_grad(set_to_none=True)
        out = model(torch.from_numpy(r0_np).to(device), torch.from_numpy(m0_np).to(device), drv, gf_ctx, ih_t)
        loss = _synoptic_loss(out, tr_t, tm_t, wp_sup)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        ema_decay = min(0.995, (step + 1) / (step + 10))
        _update_ema(ema, model, decay=ema_decay)
        thermal_backoff(time.monotonic() - t_step)

        if step == 1 or step % 50 == 0:
            LOG.info("SynopticV4 %d/%d loss=%.4f elapsed=%.0fs", step, args.syn_steps, float(loss.item()), time.monotonic() - t0)
        if step % 250 == 0 or step == args.syn_steps:
            ev = _eval_synoptic_split(ema, ctx, dev_issues, device, max_cycles=48)
            cr = ev["regions"]["conus"]
            sc = (
                float(np.nan_to_num(cr["fss20"], nan=0.0))
                + 0.5 * float(np.nan_to_num(cr["fss35"], nan=0.0))
                + 0.5 * float(np.nan_to_num(cr["csi20"], nan=0.0))
                + 0.5 * float(np.nan_to_num(cr["r_csi20"], nan=0.0))
            )
            LOG.info(
                "DEV 2025 step %d: fss20=%.4f fss35=%.4f csi20=%.4f r_csi20=%.4f (na3=%.4f pers=%.4f) coh6h=%.4f",
                step, cr["fss20"], cr["fss35"], cr["csi20"], cr["r_csi20"], cr["na3_csi20"], cr["pers_csi20"], ev["temporal_corr_6h"],
            )
            if sc > best_score:
                best_score = sc
                torch.save({"model": ema.state_dict(), "step": step, "dev": ev, "version": VERSION_V4}, best_path)

    ckpt = torch.load(best_path, map_location=device, weights_only=True)
    ema.load_state_dict(ckpt["model"], strict=True)
    test_ev = _eval_synoptic_split(ema, ctx, test_issues, device, max_cycles=120)
    (out_dir / "eval_synoptic_2026.json").write_text(json.dumps(test_ev, indent=2))
    LOG.info("TEST 2026 SynopticV4: %s", json.dumps(test_ev))
    return best_path


def _resolve_dataset_dir() -> Path:
    if (V3_DATASET_DIR / "test.npz").is_file() and (V3_DATASET_DIR / "train.npz").is_file():
        return V3_DATASET_DIR
    return V2_DATASET_DIR


def _reconstruct_tile_meta(ds_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    """Deterministically reconstruct exact `(issue_h, lead, day, clon, clat)` for `v2`/`v3` tile splits.

    Follows `train_refl_gen_v3.py`'s exact Cohort A & Cohort B selection order & RNG seed,
    then asserts bit-exact `day` and `lead` alignment against `train.npz`, `dev.npz`, `test.npz`.
    """
    with np.load(CTX_PATH, allow_pickle=False) as ctx:
        design = ctx["design"].astype(np.int64)
    ctx_idx = {int(d[0]): i for i, d in enumerate(design)}

    cohort_a_jobs = []
    for p in sorted(V1_DIR.glob("*.npz")):
        day = int(p.stem)
        yr = day // 10000
        sp = "train" if yr <= 2024 else ("dev" if yr == 2025 else "test")
        ci = ctx_idx.get(day)
        if ci is None:
            continue
        cohort_a_jobs.append((sp, day, ci, int(design[ci, 1]), p))

    rng = np.random.default_rng(20261229)
    cohort_b_raw = []
    for p in sorted(RADAR_DIR.glob("*.npz")):
        day = int(p.stem.split("_")[0])
        yr = day // 10000
        if yr <= 2024:
            sp = "train"
            if rng.random() > 0.78:
                continue
        elif yr == 2025:
            sp = "dev"
        else:
            sp = "test"
        lead = int(EXT_LEADS[int(rng.integers(len(EXT_LEADS)))])
        with np.load(p, allow_pickle=False) as z:
            t_arr = z["times"][:, 0]
            if len(t_arr) == 0:
                continue
            pick = int(rng.integers(len(t_arr)))
            valid_h = int(t_arr[pick] // 3600)
            issue_h = valid_h - lead
            if issue_h < 438300:
                continue
            clon, clat = float(z["coords"][0]), float(z["coords"][1])
            tgt = _crop_center_144_to_128(z["dbz"][pick].astype(np.float32))
        obs_ge20 = int((tgt >= 20.0).sum())
        if sp == "train" and obs_ge20 < 15 and rng.random() > 0.18:
            continue
        cohort_b_raw.append((sp, day, clon, clat, issue_h, lead))

    by_sp = {"train": [], "dev": [], "test": []}
    for j in cohort_b_raw:
        by_sp[j[0]].append(j)
    for sp, cap in (("dev", 320), ("test", 320)):
        if len(by_sp[sp]) > cap:
            idx = np.linspace(0, len(by_sp[sp]) - 1, cap, dtype=int)
            by_sp[sp] = [by_sp[sp][i] for i in idx]
    cohort_b_jobs = by_sp["train"] + by_sp["dev"] + by_sp["test"]

    all_issues = sorted({j[3] for j in cohort_a_jobs} | {j[4] for j in cohort_b_jobs})
    h_min = min(all_issues) - 72
    h_max = max(all_issues) + 72

    meta: dict[str, dict[str, list]] = {
        sp: {"issue_h": [], "lead": [], "day": [], "clon": [], "clat": []}
        for sp in ("train", "dev", "test")
    }

    # Exact Cohort A order
    for sp, day, _ci, issue_h, p in cohort_a_jobs:
        if issue_h - 12 < h_min or issue_h + 12 >= h_max:
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
                lead = int(m["lead"])
                rows = z["row"].astype(np.int32)
                cols = z["col"].astype(np.int32)
                lons = z["lon"].astype(np.float32)
                lats = z["lat"].astype(np.float32)
                tgt_c = z["target"][:, 0].astype(np.float32)
        except Exception:
            continue
        rr = rows - int(rows.min())
        cc = cols - int(cols.min())
        if int(rr.max()) + 1 > TILE or int(cc.max()) + 1 > TILE:
            continue
        rr = rr + (TILE - (int(rr.max()) + 1)) // 2
        cc = cc + (TILE - (int(cc.max()) + 1)) // 2
        tgt_grid = np.full((TILE, TILE), np.nan, dtype=np.float32)
        tgt_grid[rr, cc] = tgt_c
        valid = np.isfinite(tgt_grid)
        if int(valid.sum()) < 2500:
            continue
        if sp == "train" and int((valid & (tgt_grid >= 20.0)).sum()) < 20 and (day % 5 != 0):
            continue
        clon, clat = float(np.nanmedian(lons)), float(np.nanmedian(lats))
        meta[sp]["issue_h"].append(issue_h)
        meta[sp]["lead"].append(lead)
        meta[sp]["day"].append(day)
        meta[sp]["clon"].append(clon)
        meta[sp]["clat"].append(clat)

    # Exact Cohort B order (grouped by sorted lead, matching train_refl_gen_v3.py)
    by_lead: dict[int, list[tuple]] = {}
    for j in cohort_b_jobs:
        if j[4] - 48 >= h_min and j[4] < h_max:
            by_lead.setdefault(j[5], []).append(j)
    for lead in sorted(by_lead):
        for sp, day, clon, clat, issue_h, ld in by_lead[lead]:
            meta[sp]["issue_h"].append(issue_h)
            meta[sp]["lead"].append(ld)
            meta[sp]["day"].append(day)
            meta[sp]["clon"].append(clon)
            meta[sp]["clat"].append(clat)

    out: dict[str, dict[str, np.ndarray]] = {}
    for sp in ("train", "dev", "test"):
        d = {
            "issue_h": np.asarray(meta[sp]["issue_h"], dtype=np.int64),
            "lead": np.asarray(meta[sp]["lead"], dtype=np.int16),
            "day": np.asarray(meta[sp]["day"], dtype=np.int32),
            "clon": np.asarray(meta[sp]["clon"], dtype=np.float32),
            "clat": np.asarray(meta[sp]["clat"], dtype=np.float32),
        }
        with np.load(ds_dir / f"{sp}.npz", allow_pickle=False) as z:
            z_day = np.asarray(z["day"], dtype=np.int32)
            z_lead = np.asarray(z["lead"], dtype=np.int16)
        if not (np.array_equal(d["day"], z_day) and np.array_equal(d["lead"], z_lead)):
            raise AssertionError(
                f"Tile metadata mismatch for {sp}: recon=({len(d['day'])}) vs npz=({len(z_day)}) "
                f"day_eq={np.array_equal(d['day'], z_day)} lead_eq={np.array_equal(d['lead'], z_lead)}"
            )
        out[sp] = d
    LOG.info(
        "Reconstructed exact tile metadata for %s: train=%d dev=%d test=%d",
        ds_dir, len(out["train"]["day"]), len(out["dev"]["day"]), len(out["test"]["day"]),
    )
    return out


def _augment_v4(
    cond: np.ndarray, tgt: np.ndarray, valid: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflection-safe dihedral augmentation across all 31 channels + target + valid."""
    if rng.random() < 0.5:
        cond = cond[..., ::-1].copy()
        cond[10] = -cond[10]
        tgt = tgt[..., ::-1].copy()
        valid = valid[..., ::-1].copy()
    if rng.random() < 0.5:
        cond = cond[..., ::-1, :].copy()
        cond[11] = -cond[11]
        tgt = tgt[..., ::-1, :].copy()
        valid = valid[..., ::-1, :].copy()
    return cond, tgt, valid


@torch.inference_mode()
def _build_syn_tile_extras(
    split_name: str,
    tile_meta: dict[str, np.ndarray],
    syn_model: SynopticReflRolloutV4,
    ctx: dict,
    cache_path: Path,
    device: torch.device,
) -> np.ndarray:
    """Compute and cache `(N, 4, TILE, TILE)` float16 synoptic rollout features per tile."""
    if cache_path.is_file():
        arr = np.load(cache_path)
        if arr.shape[0] == len(tile_meta["issue_h"]):
            LOG.info("Reusing cached synoptic tile extras %s %s", cache_path.name, arr.shape)
            return arr

    issues = tile_meta["issue_h"]
    leads = tile_meta["lead"].astype(np.float32)
    clons = tile_meta["clon"]
    clats = tile_meta["clat"]
    n = len(issues)
    extras = np.zeros((n, SYN_EXTRA_CH, TILE, TILE), dtype=np.float16)
    na3 = ctx["na3_core"]
    an = ctx["an"]
    grid = an.grid
    ny, nx = grid.ny, grid.nx

    hist_start = int(ctx["hist"].start)
    hist_end = hist_start + len(ctx["hist"].surface)
    s_lo = int(ctx["s_lo"])
    by_issue: dict[int, list[tuple[int, int]]] = {}
    for i, ih in enumerate(issues):
        ih_i = int(ih)
        h_c = (ih_i // 6) * 6
        if h_c - 12 < hist_start:
            h_c = ih_i
        by_issue.setdefault(h_c, []).append((i, ih_i - h_c))

    syn_model.eval()
    for ci, (h_c, idxs) in enumerate(sorted(by_issue.items()), start=1):
        if h_c < s_lo + 48 or h_c >= hist_end:
            continue
        hb = np.array([h_c], dtype=np.int64)
        kw = _slice_obs_for_na_v3(ctx["hist"], ctx["a_surf"], ctx["a_raob"], ctx["s_lo"], ctx["buoy_obs_38"], ctx["buoy_first"], hb, ctx["q_all"])
        goes_u8 = _slice_goes_u8(ctx["goes_tbl"], hb, ny, nx, use_goes=True)
        refl_u8 = _slice_sensor_u8(ctx["refl_tbl"], hb, 2, ny, nx, enabled=True)
        atms_u8 = _slice_sensor_u8(ctx["atms_tbl"], hb, 6, ny, nx, enabled=True)
        gf_u8 = _slice_goes_flow_u8(ctx["gf_tbl"], hb, ny, nx)

        s0, c_o = build_na_v3_inputs_from_arrays(an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw)
        ih_t = torch.from_numpy(hb).to(device)
        traj, aux = na3(s0, c_o, ih_t, ADVECT_LEADS_V4, short_1h_until=0, return_aux=True)
        drv = extract_synoptic_refl_driver(na3, traj, c_o, aux["wet_logit"], aux["sat700_logit"])
        gf_ctx = decode_goes_flow_ctx(gf_u8, device=device)
        if refl_u8 is None:
            r0_np = np.zeros((1, 1, ny, nx), dtype=np.float32)
            m0_np = np.zeros((1, 1, ny, nx), dtype=np.float32)
        else:
            r0_np, m0_np = _decode_refl_norm_mask(refl_u8)
        out = syn_model(torch.from_numpy(r0_np).to(device), torch.from_numpy(m0_np).to(device), drv, gf_ctx, ih_t)
        r_traj = out["r_syn"][0, :, 0].cpu().numpy()
        p20_traj = out["p20_logit"][0, :, 0].cpu().numpy()
        p35_traj = out["p35_logit"][0, :, 0].cpu().numpy()
        n_k = len(r_traj)

        for idx, dh in idxs:
            h = float(leads[idx]) + float(dh)
            pos = max(0.0, min((h - 3.0) / 3.0, float(n_k - 1)))
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, n_k - 1)
            wi = pos - float(i0)
            r_k = (1.0 - wi) * r_traj[i0] + wi * r_traj[i1]
            p20_k = (1.0 - wi) * p20_traj[i0] + wi * p20_traj[i1]
            p35_k = (1.0 - wi) * p35_traj[i0] + wi * p35_traj[i1]

            tlon, tlat = _tile_lonlat(float(clons[idx]), float(clats[idx]))
            col, row = grid.project(tlon, tlat)
            mx = np.clip(col, 0.0, float(nx - 1)).astype(np.float32)
            my = np.clip(row, 0.0, float(ny - 1)).astype(np.float32)
            rk_t = cv2.remap(r_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            p20_t = cv2.remap(p20_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            p35_t = cv2.remap(p35_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            extras[idx] = build_synoptic_tile_features(rk_t, p20_t, p35_t).astype(np.float16)
        if ci % 100 == 0 or ci == len(by_issue):
            LOG.info("  syn-extras %s: %d/%d issues", split_name, ci, len(by_issue))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, extras)
    return extras


def run_detail(args: argparse.Namespace, device: torch.device) -> Path:
    out_dir: Path = args.out
    syn_ckpt = out_dir / "synoptic_v4_best.pt"
    if not syn_ckpt.is_file():
        raise FileNotFoundError(f"Missing Stage 1 checkpoint: {syn_ckpt}")
    ds_dir = _resolve_dataset_dir()
    LOG.info("Stage 2 ReflDetailNetV4 using matched tile dataset at %s", ds_dir)

    p_tr = out_dir / "syn_extra_train.npy"
    p_dv = out_dir / "syn_extra_dev.npy"
    p_te = out_dir / "syn_extra_test.npy"
    tile_meta = _reconstruct_tile_meta(ds_dir)
    caches_ok = (
        p_tr.is_file() and p_dv.is_file() and p_te.is_file()
        and np.load(p_tr, mmap_mode="r").shape[0] == len(tile_meta["train"]["issue_h"])
        and np.load(p_dv, mmap_mode="r").shape[0] == len(tile_meta["dev"]["issue_h"])
        and np.load(p_te, mmap_mode="r").shape[0] == len(tile_meta["test"]["issue_h"])
    )
    if caches_ok:
        LOG.info("All 3 synoptic tile caches present and aligned; skipping runtime context load")
        ex_tr = np.load(p_tr)
        ex_dev = np.load(p_dv)
    else:
        ctx = _load_runtime_context(args.na3_ckpt, device)
        syn = SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16).to(device).eval()
        syn.load_state_dict(torch.load(syn_ckpt, map_location=device, weights_only=True)["model"], strict=True)
        ex_tr = _build_syn_tile_extras("train", tile_meta["train"], syn, ctx, p_tr, device)
        ex_dev = _build_syn_tile_extras("dev", tile_meta["dev"], syn, ctx, p_dv, device)
        _build_syn_tile_extras("test", tile_meta["test"], syn, ctx, p_te, device)

    def _load_split(name: str, extra: np.ndarray):
        with np.load(ds_dir / f"{name}.npz", allow_pickle=False) as z:
            c2 = np.asarray(z["cond"], dtype=np.float32)
            sc = np.asarray(z["scalar"], dtype=np.float32)
            tg = np.asarray(z["target"], dtype=np.float32)
            vl = np.asarray(z["valid"], dtype=np.float32)
            ld = np.asarray(z["lead"], dtype=np.int16)
        c4 = np.concatenate((c2, extra.astype(np.float32)), axis=1)
        return c4, sc, tg, vl, ld

    c_tr, s_tr, t_tr, v_tr, _ = _load_split("train", ex_tr)
    c_dv, s_dv, t_dv, v_dv, l_dv = _load_split("dev", ex_dev)

    noise_scale = 0.60
    v2_ckpt = torch.load(args.v2_ckpt, map_location=device, weights_only=True)
    w_ref = tuple(int(v) for v in v2_ckpt.get("widths", (28, 56, 84, 112)))
    ns_ref = float(v2_ckpt.get("noise_scale", noise_scale))
    ref_m = ReflSharpNetV2(widths=w_ref).to(device).eval().requires_grad_(False)
    ref_m.load_state_dict(v2_ckpt["model"], strict=True)

    v2_dev_far20, v2_dev_fp1k = 0.75, 13.0
    v2_dev_path = V2_DATASET_DIR / "dev.npz"
    if v2_dev_path.is_file():
        with np.load(v2_dev_path, allow_pickle=False) as zv:
            c2_vd = np.asarray(zv["cond"], dtype=np.float32)
            s_vd = np.asarray(zv["scalar"], dtype=np.float32)
            t_vd = np.asarray(zv["target"], dtype=np.float32)
            v_vd = np.asarray(zv["valid"], dtype=np.float32)
            l_vd = np.asarray(zv["lead"], dtype=np.int16)
        p_ref = []
        with torch.inference_mode():
            for i in range(0, len(c2_vd), 32):
                cb_r = torch.from_numpy(c2_vd[i : i + 32]).to(device)
                sb_r = torch.from_numpy(s_vd[i : i + 32]).to(device)
                z_r = correlated_noise_torch((len(cb_r), 1, TILE, TILE), device, torch.float32)
                p_ref.append(norm_to_dbz(ref_m.sample(cb_r, sb_r, z0=z_r, noise_scale=ns_ref).squeeze(1).cpu().numpy()))
        ab_ref = eval_v2_gate_metrics(np.concatenate(p_ref, axis=0), t_vd, v_vd.astype(bool), c2_vd, l_vd)["bands"]["all"]
        v2_dev_far20 = float(ab_ref["far_20"])
        v2_dev_fp1k = float(ab_ref["false_per_1k_clear"])
        LOG.info(
            "V2 2025-dev baseline: fss20=%.4f fss35=%.4f bias20=%.3f bias35=%.3f far20=%.4f fp1k=%.2f dry=%.5f",
            float(ab_ref["ge20"]["fss"]["33km"] or 0.0),
            float(ab_ref["ge35"]["fss"]["33km"] or 0.0),
            float(ab_ref["ge20"]["bias"] or 0.0),
            float(ab_ref["ge35"]["bias"] or 0.0),
            v2_dev_far20, v2_dev_fp1k, float(ab_ref.get("dry_fpr20") or 0.0),
        )

    v4 = ReflDetailNetV4(padding_mode="replicate").to(device)
    v4.warm_start_from_v2(v2_ckpt["model"])
    ema = copy.deepcopy(v4).eval()
    stem_params = [p for n, p in v4.named_parameters() if n.startswith("stem.0.")]
    other_params = [p for n, p in v4.named_parameters() if not n.startswith("stem.0.")]
    opt = torch.optim.AdamW(
        [
            {"params": stem_params, "lr": 2.0 * args.detail_lr},
            {"params": other_params, "lr": args.detail_lr},
        ],
        weight_decay=1.0e-4,
    )
    warmup = min(200, max(1, args.detail_steps // 5))

    def _lr_mult(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.detail_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    n_tr = len(c_tr)
    wet_score = np.array([(t_tr[i] >= 20.0).sum() for i in range(n_tr)], dtype=np.float64)
    probs = np.where(wet_score >= 50, 2.0, np.where(wet_score >= 10, 1.3, 0.75))
    probs /= probs.sum()

    rng = np.random.default_rng(4042)
    best_sc = -1.0e9
    best_path = out_dir / "detail_v4_best.pt"
    t0 = time.monotonic()

    for step in range(1, args.detail_steps + 1):
        t_step = time.monotonic()
        v4.train()
        idx = rng.choice(n_tr, size=args.detail_batch, replace=True, p=probs)
        cb_l, tb_l, vb_l = [], [], []
        for k in idx:
            c_a, y_a, v_a = _augment_v4(c_tr[k], t_tr[k], v_tr[k], rng)
            cb_l.append(c_a)
            tb_l.append(y_a)
            vb_l.append(v_a)
        cb = torch.from_numpy(np.stack(cb_l)).to(device)
        sb = torch.from_numpy(s_tr[idx]).to(device)
        tb = dbz_to_norm_torch(torch.from_numpy(np.stack(tb_l)).to(device)).unsqueeze(1)
        vb = torch.from_numpy(np.stack(vb_l)).to(device).unsqueeze(1)
        zb = correlated_noise_torch((len(idx), 1, TILE, TILE), device, torch.float32)

        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            v2_pred = ref_m(zb, cb[:, :COND_V2_CH], sb, noise_scale=noise_scale)
        pred_raw = v4(zb, cb, sb, noise_scale=noise_scale)
        pred = apply_dry_guardrail_v2(pred_raw, cb[:, :COND_V2_CH])

        y20 = (tb >= (20.0 / DBZ_SCALE)).float()
        y35 = (tb >= (35.0 / DBZ_SCALE)).float()
        p20 = torch.sigmoid((pred - (20.0 / DBZ_SCALE)) * 18.0)
        p35 = torch.sigmoid((pred - (35.0 / DBZ_SCALE)) * 18.0)
        l_fss20 = (_soft_fss_loss(p20, y20, vb, win=5) + _soft_fss_loss(p20, y20, vb, win=11) + _soft_fss_loss(p20, y20, vb, win=21)) / 3.0
        l_fss35 = (_soft_fss_loss(p35, y35, vb, win=5) + _soft_fss_loss(p35, y35, vb, win=11) + _soft_fss_loss(p35, y35, vb, win=21)) / 3.0
        l_anchor = (torch.abs(pred_raw - v2_pred) * vb).sum() / vb.sum().clamp_min(1.0)
        l_psd = radial_psd_loss(pred, tb, vb)
        l_reg = regional_conservation_loss(pred, tb, vb)
        l_cov = coverage_calibration_loss(pred, tb, vb)
        l_far = false_alarm_penalty_loss(pred, tb, vb)
        obs_clear = (tb < (MIN_DBZ / DBZ_SCALE)).float() * vb
        l_clear20 = (p20 * obs_clear).sum() / obs_clear.sum().clamp_min(1.0)
        loss = (
            1.20 * l_fss20
            + 0.90 * l_fss35
            + args.anchor_w * l_anchor
            + 0.25 * l_psd
            + 0.30 * l_reg
            + args.cov_w * l_cov
            + args.far_w * l_far
            + args.clear_fp_w * l_clear20
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v4.parameters(), 2.0)
        opt.step()
        sched.step()
        ema_decay = min(0.995, (step + 1) / (step + 10))
        _update_ema(ema, v4, decay=ema_decay)
        thermal_backoff(time.monotonic() - t_step)

        if step == 1 or step % 250 == 0 or step == args.detail_steps:
            ema.eval()
            preds = []
            with torch.inference_mode():
                for i in range(0, len(c_dv), 32):
                    cb_d = torch.from_numpy(c_dv[i : i + 32]).to(device)
                    sb_d = torch.from_numpy(s_dv[i : i + 32]).to(device)
                    z_d = correlated_noise_torch((len(cb_d), 1, TILE, TILE), device, torch.float32)
                    out_d = ema.sample(cb_d, sb_d, z0=z_d, noise_scale=noise_scale).squeeze(1).cpu().numpy()
                    preds.append(norm_to_dbz(out_d))
            p_all = np.concatenate(preds, axis=0)
            m = eval_v2_gate_metrics(p_all, t_dv, v_dv.astype(bool), c_dv[:, :COND_V2_CH], l_dv)
            ab = m["bands"]["all"]
            fss20 = float(ab["ge20"]["fss"]["33km"] or 0.0)
            fss35 = float(ab["ge35"]["fss"]["33km"] or 0.0)
            bias20 = float(ab["ge20"]["bias"] or 0.0)
            bias35 = float(ab["ge35"]["bias"] or 0.0)
            far20 = float(ab["far_20"])
            fp1k = float(ab["false_per_1k_clear"])
            dry = float(ab.get("dry_fpr20") or 0.0)
            sc = (
                fss20
                + 0.85 * fss35
                - 1.50 * max(0.0, far20 - v2_dev_far20)
                - 0.25 * max(0.0, fp1k - (v2_dev_fp1k + 0.5))
                - 5.0 * max(0.0, dry - 0.001)
            )
            LOG.info(
                "DetailV4 %d/%d loss=%.4f dev fss20=%.4f fss35=%.4f bias20=%.3f bias35=%.3f far20=%.4f fp1k=%.2f dry=%.5f sc=%.4f (%.0fs)",
                step, args.detail_steps, float(loss.item()),
                fss20, fss35, bias20, bias35, far20, fp1k, dry, sc, time.monotonic() - t0,
            )
            if step >= 250 and sc > best_sc:
                best_sc = sc
                torch.save({"model": ema.state_dict(), "step": step, "dev": ab, "noise_scale": noise_scale, "padding_mode": "replicate", "version": VERSION_V4}, best_path)

    return best_path


@torch.inference_mode()
def run_verify(args: argparse.Namespace, device: torch.device) -> dict:
    out_dir: Path = args.out
    ds_dir = _resolve_dataset_dir()
    ex_te = np.load(out_dir / "syn_extra_test.npy").astype(np.float32)
    with np.load(ds_dir / "test.npz", allow_pickle=False) as z:
        c2_v4 = np.asarray(z["cond"], dtype=np.float32)
        sc = np.asarray(z["scalar"], dtype=np.float32)
        tg = np.asarray(z["target"], dtype=np.float32)
        vl = np.asarray(z["valid"], dtype=np.float32)
        ld = np.asarray(z["lead"], dtype=np.int16)
        day = np.asarray(z["day"], dtype=np.int32)
    with np.load(V2_DATASET_DIR / "test.npz", allow_pickle=False) as zv:
        c2_v2 = np.asarray(zv["cond"], dtype=np.float32)
        sc_v2 = np.asarray(zv["scalar"], dtype=np.float32)
        ld_v2 = np.asarray(zv["lead"], dtype=np.int16)
        day_v2 = np.asarray(zv["day"], dtype=np.int32)
    if not (np.array_equal(ld, ld_v2) and np.array_equal(day, day_v2)):
        raise ValueError(f"Tile mismatch vs v2 test set: v4={len(ld)} v2={len(ld_v2)}")
    c4 = np.concatenate((c2_v4, ex_te), axis=1)

    v2_ck = torch.load(args.v2_ckpt, map_location=device, weights_only=True)
    v4_ck = torch.load(out_dir / "detail_v4_best.pt", map_location=device, weights_only=True)
    ns_v2 = float(v2_ck.get("noise_scale", 0.60))
    ns_v4 = float(v4_ck.get("noise_scale", 0.60))
    w_v2 = tuple(int(v) for v in v2_ck.get("widths", (28, 56, 84, 112)))

    v2 = ReflSharpNetV2(widths=w_v2).to(device).eval()
    v2.load_state_dict(v2_ck["model"], strict=True)
    v4 = ReflDetailNetV4(padding_mode=str(v4_ck.get("padding_mode", "replicate"))).to(device).eval()
    v4.load_state_dict(v4_ck["model"], strict=True)

    c4_nosyn = np.concatenate((c2_v4, np.zeros_like(ex_te)), axis=1)
    p_v2, p_v4, p_nosyn = [], [], []
    for i in range(0, len(c2_v4), 32):
        bsz = min(32, len(c2_v4) - i)
        torch.manual_seed(202600 + i)
        z0 = correlated_noise_torch((bsz, 1, TILE, TILE), device, torch.float32)
        cb2 = torch.from_numpy(c2_v2[i : i + bsz]).to(device)
        sb2 = torch.from_numpy(sc_v2[i : i + bsz]).to(device)
        cb4 = torch.from_numpy(c4[i : i + bsz]).to(device)
        cbn = torch.from_numpy(c4_nosyn[i : i + bsz]).to(device)
        sb4 = torch.from_numpy(sc[i : i + bsz]).to(device)
        p_v2.append(norm_to_dbz(v2.sample(cb2, sb2, z0=z0, noise_scale=ns_v2).squeeze(1).cpu().numpy()))
        p_v4.append(norm_to_dbz(v4.sample(cb4, sb4, z0=z0, noise_scale=ns_v4).squeeze(1).cpu().numpy()))
        p_nosyn.append(norm_to_dbz(v4.sample(cbn, sb4, z0=z0, noise_scale=ns_v4).squeeze(1).cpu().numpy()))

    pv2 = np.concatenate(p_v2, axis=0)
    pv4 = np.concatenate(p_v4, axis=0)
    pns = np.concatenate(p_nosyn, axis=0)
    m_v2 = eval_v2_gate_metrics(pv2, tg, vl.astype(bool), c2_v2, ld)
    m_v4 = eval_v2_gate_metrics(pv4, tg, vl.astype(bool), c2_v4, ld, ref_preds=pv2)
    m_nosyn = eval_v2_gate_metrics(pns, tg, vl.astype(bool), c2_v4, ld, ref_preds=pv2)

    a2, a4 = m_v2["bands"]["all"], m_v4["bands"]["all"]
    v2_fss20 = float(a2["ge20"]["fss"]["33km"] or 0.0)
    v4_fss20 = float(a4["ge20"]["fss"]["33km"] or 0.0)
    v2_fss35 = float(a2["ge35"]["fss"]["33km"] or 0.0)
    v4_fss35 = float(a4["ge35"]["fss"]["33km"] or 0.0)
    gates = {
        "fss20_33km_gt_v2": bool(v4_fss20 > v2_fss20),
        "fss35_33km_ge_v2": bool(v4_fss35 >= v2_fss35),
        "far_20_ok": bool(float(a4["far_20"]) <= float(a2["far_20"]) + 0.005),
        "extra_false_le_1": bool(float(a4.get("extra_false_per_1k_clear", 99.0)) <= 1.0),
        "dry_fpr20_zero": bool((a4.get("dry_fpr20") or 0.0) == 0.0),
    }
    report = {
        "version": VERSION_V4,
        "approved": bool(all(gates.values())),
        "gates": gates,
        "v2_all": a2,
        "v4_all": a4,
        "v4_nosyn_all": m_nosyn["bands"]["all"],
        "v4_full": m_v4,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
    LOG.info("REFLFLOW-V4 TEST 2026 APPROVED=%s gates=%s", report["approved"], gates)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "synoptic", "detail", "verify", "all"), default="smoke")
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--na3-ckpt", type=Path, default=NA_V3_CKPT_DEFAULT)
    ap.add_argument("--v2-ckpt", type=Path, default=V2_CKPT_DEFAULT)
    ap.add_argument("--syn-steps", type=int, default=3000)
    ap.add_argument("--syn-batch", type=int, default=4)
    ap.add_argument("--syn-lr", type=float, default=1.5e-3)
    ap.add_argument("--detail-steps", type=int, default=3000)
    ap.add_argument("--detail-batch", type=int, default=16)
    ap.add_argument("--detail-lr", type=float, default=2.0e-4)
    ap.add_argument("--far-w", type=float, default=0.15)
    ap.add_argument("--cov-w", type=float, default=0.05)
    ap.add_argument("--clear-fp-w", type=float, default=15.0)
    ap.add_argument("--anchor-w", type=float, default=0.25)
    args = ap.parse_args()

    device = training_device()
    if args.stage == "smoke":
        run_smoke(args.out, device)
    elif args.stage == "synoptic":
        run_synoptic(args, device)
    elif args.stage == "detail":
        run_detail(args, device)
    elif args.stage == "verify":
        run_verify(args, device)
    elif args.stage == "all":
        run_synoptic(args, device)
        run_detail(args, device)
        run_verify(args, device)


if __name__ == "__main__":
    main()
