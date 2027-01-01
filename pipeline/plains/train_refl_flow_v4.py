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
    coverage_calibration_loss,
    dbz_to_norm_torch,
    norm_to_dbz,
    radial_psd_loss,
    regional_conservation_loss,
)
from .refl_gen_v2 import (
    COND_V2_CH,
    ReflSharpNetV2,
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
from .train_refl_gen import _tile_lonlat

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
    r_u8 = u8_2[:, 0:1].astype(np.float32)
    m_u8 = u8_2[:, 1:2]
    mask = (m_u8 != 0).astype(np.float32)
    dbz = np.where(r_u8 > 0.0, np.clip((r_u8 - 1.0) * (75.0 / 254.0) - 10.0, 0.0, 65.0), 0.0)
    r_norm = np.where((mask > 0.5) & (dbz >= MIN_DBZ), dbz / DBZ_SCALE, 0.0).astype(np.float32)
    return r_norm, mask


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
    l_hub = (F.smooth_l1_loss(rp, tr, beta=0.05, reduction="none") * tm).sum() / denom
    y20 = (tr >= (20.0 / DBZ_SCALE)).float()
    y35 = (tr >= (35.0 / DBZ_SCALE)).float()

    # Weighted BCE for imbalanced echo/storm cores
    bce20 = (F.binary_cross_entropy_with_logits(l20, y20, pos_weight=torch.tensor(4.0, device=rp.device), reduction="none") * tm).sum() / denom
    bce35 = (F.binary_cross_entropy_with_logits(l35, y35, pos_weight=torch.tensor(12.0, device=rp.device), reduction="none") * tm).sum() / denom
    fss20 = _soft_fss_loss(torch.sigmoid(l20), y20, tm, win=5)
    fss35 = _soft_fss_loss(torch.sigmoid(l35), y35, tm, win=5)
    sharp = _grad_sharp_loss(rp, tr, tm)

    # Offshore consistency outside radar mask with NeuralAtmos-v3 wet probability
    off = 1.0 - tm
    wp = wet_p_sup.reshape(bsz * n_s, 1, ny, nx)
    off_cons = (F.smooth_l1_loss(torch.sigmoid(l20), wp.clamp(0.0, 1.0), beta=0.1, reduction="none") * off).sum() / off.sum().clamp_min(1.0)
    return l_hub + 0.20 * bce20 + 0.12 * bce35 + 0.35 * fss20 + 0.20 * fss35 + 0.40 * sharp + 0.05 * off_cons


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
    return 1.0 - num / max(den, 1.0e-6)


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
        r: {"csi20": [], "csi35": [], "fss20": [], "fss35": [], "na3_csi20": [], "pers_csi20": []}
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
        p20 = (torch.sigmoid(out["p20_logit"][0, :, 0]).cpu().numpy() >= 0.45).astype(np.float32)
        p35 = (torch.sigmoid(out["p35_logit"][0, :, 0]).cpu().numpy() >= 0.35).astype(np.float32)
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
                metrics[rn]["csi35"].append(_csi(p35[si], y35, mm))
                metrics[rn]["fss20"].append(_eval_fss_binary(p20[si], y20, mm, win=5))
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
    v4 = ReflDetailNetV4().to(device).eval()
    v4.warm_start_from_v2(v2.state_dict())
    cond2 = torch.rand(1, COND_V2_CH, TILE, TILE, device=device) * 0.5
    cond4 = torch.cat((cond2, torch.rand(1, SYN_EXTRA_CH, TILE, TILE, device=device)), dim=1)
    sc = torch.rand(1, 8, device=device)
    z0 = torch.randn(1, 1, TILE, TILE, device=device)
    with torch.inference_mode():
        diff = float((v4.sample(cond4, sc, z0=z0) - v2.sample(cond2, sc, z0=z0)).abs().max().item())
    assert diff < 1.0e-5, f"Warm-start parity diff too large: {diff}"
    out_d = v4(z0, cond4, sc)
    out_d.mean().backward()
    LOG.info("SMOKE Stage 2 ReflDetailNetV4 OK (warm_start_diff=%.2e, params=%d)", diff, sum(p.numel() for p in v4.parameters()))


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
        _update_ema(ema, model, decay=0.995)
        thermal_backoff(time.monotonic() - t_step)

        if step == 1 or step % 50 == 0:
            LOG.info("SynopticV4 %d/%d loss=%.4f elapsed=%.0fs", step, args.syn_steps, float(loss.item()), time.monotonic() - t0)
        if step % 250 == 0 or step == args.syn_steps:
            ev = _eval_synoptic_split(ema, ctx, dev_issues, device, max_cycles=48)
            cr = ev["regions"]["conus"]
            sc = float(cr["fss20"]) + 0.5 * float(cr["fss35"])
            LOG.info(
                "DEV 2025 step %d: fss20=%.4f fss35=%.4f csi20=%.4f (na3=%.4f pers=%.4f) coh6h=%.4f",
                step, cr["fss20"], cr["fss35"], cr["csi20"], cr["na3_csi20"], cr["pers_csi20"], ev["temporal_corr_6h"],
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


@torch.inference_mode()
def _build_syn_tile_extras(
    split_path: Path,
    syn_model: SynopticReflRolloutV4,
    ctx: dict,
    cache_path: Path,
    device: torch.device,
) -> np.ndarray:
    """Compute and cache `(N, 4, TILE, TILE)` float16 synoptic rollout features per tile."""
    if cache_path.is_file():
        arr = np.load(cache_path)
        LOG.info("Reusing cached synoptic tile extras %s %s", cache_path.name, arr.shape)
        return arr

    with np.load(split_path) as z:
        issues = np.asarray(z["issues"], dtype=np.int64)
        leads = np.asarray(z["leads"], dtype=np.float32)
        lons = np.asarray(z["lons"], dtype=np.float32) if "lons" in z.files else None
        lats = np.asarray(z["lats"], dtype=np.float32) if "lats" in z.files else None
        if lons is None or lats is None:
            tile_lon = np.asarray(z["tile_lon"], dtype=np.float32) if "tile_lon" in z.files else None
            tile_lat = np.asarray(z["tile_lat"], dtype=np.float32) if "tile_lat" in z.files else None
        else:
            tile_lon, tile_lat = lons, lats

    n = len(issues)
    extras = np.zeros((n, SYN_EXTRA_CH, TILE, TILE), dtype=np.float16)
    na3 = ctx["na3_core"]
    an = ctx["an"]
    grid = an.grid
    ny, nx = grid.ny, grid.nx

    by_issue: dict[int, list[int]] = {}
    for i, ih in enumerate(issues):
        by_issue.setdefault(int(ih), []).append(i)

    syn_model.eval()
    for ci, (ih, idxs) in enumerate(sorted(by_issue.items()), start=1):
        hb = np.array([ih], dtype=np.int64)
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
        out = syn_model(torch.from_numpy(r0_np).to(device), torch.from_numpy(m0_np).to(device), drv, gf_ctx, ih_t)
        r_traj = out["r_syn"][0, :, 0].cpu().numpy()
        p20_traj = out["p20_logit"][0, :, 0].cpu().numpy()
        p35_traj = out["p35_logit"][0, :, 0].cpu().numpy()
        n_k = len(r_traj)

        for idx in idxs:
            h = float(leads[idx])
            pos = max(0.0, min((h - 3.0) / 3.0, float(n_k - 1)))
            i0 = int(math.floor(pos))
            i1 = min(i0 + 1, n_k - 1)
            wi = pos - float(i0)
            r_k = (1.0 - wi) * r_traj[i0] + wi * r_traj[i1]
            p20_k = (1.0 - wi) * p20_traj[i0] + wi * p20_traj[i1]
            p35_k = (1.0 - wi) * p35_traj[i0] + wi * p35_traj[i1]

            if tile_lon is not None and tile_lat is not None:
                if tile_lon.ndim == 3:
                    tlon, tlat = tile_lon[idx], tile_lat[idx]
                else:
                    tlon, tlat = _tile_lonlat(float(tile_lon[idx]), float(tile_lat[idx]))
                col, row = grid.project(tlon, tlat)
                mx = np.clip(col, 0.0, float(nx - 1)).astype(np.float32)
                my = np.clip(row, 0.0, float(ny - 1)).astype(np.float32)
                rk_t = cv2.remap(r_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                p20_t = cv2.remap(p20_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                p35_t = cv2.remap(p35_k, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                extras[idx] = build_synoptic_tile_features(rk_t, p20_t, p35_t).astype(np.float16)
        if ci % 100 == 0 or ci == len(by_issue):
            LOG.info("  syn-extras %s: %d/%d issues", split_path.name, ci, len(by_issue))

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

    ctx = _load_runtime_context(args.na3_ckpt, device)
    syn = SynopticReflRolloutV4(widths=(32, 48, 64, 96), latent_ch=16).to(device).eval()
    syn.load_state_dict(torch.load(syn_ckpt, map_location=device, weights_only=True)["model"], strict=True)

    ex_tr = _build_syn_tile_extras(ds_dir / "train.npz", syn, ctx, out_dir / "syn_extra_train.npy", device)
    ex_dev = _build_syn_tile_extras(ds_dir / "dev.npz", syn, ctx, out_dir / "syn_extra_dev.npy", device)
    _build_syn_tile_extras(ds_dir / "test.npz", syn, ctx, out_dir / "syn_extra_test.npy", device)

    def _load_split(name: str, extra: np.ndarray):
        with np.load(ds_dir / f"{name}.npz") as z:
            c2 = np.asarray(z["cond"], dtype=np.float32)
            sc = np.asarray(z["scalar"], dtype=np.float32)
            tg = np.asarray(z["target"], dtype=np.float32)
            vl = np.asarray(z["valid"], dtype=np.float32)
            ld = np.asarray(z["leads"], dtype=np.float32)
        c4 = np.concatenate((c2, extra.astype(np.float32)), axis=1)
        return c4, sc, tg, vl, ld

    c_tr, s_tr, t_tr, v_tr, _ = _load_split("train", ex_tr)
    c_dv, s_dv, t_dv, v_dv, l_dv = _load_split("dev", ex_dev)

    v2_ckpt = torch.load(args.v2_ckpt, map_location=device, weights_only=True)
    v4 = ReflDetailNetV4().to(device)
    v4.warm_start_from_v2(v2_ckpt["model"])
    ema = copy.deepcopy(v4).eval()
    opt = torch.optim.AdamW(v4.parameters(), lr=args.detail_lr, weight_decay=1.0e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.detail_steps, eta_min=args.detail_lr * 0.05)

    rng = np.random.default_rng(4042)
    best_sc = -1.0e9
    best_path = out_dir / "detail_v4_best.pt"
    t0 = time.monotonic()

    for step in range(1, args.detail_steps + 1):
        t_step = time.monotonic()
        v4.train()
        idx = rng.integers(0, len(c_tr), size=args.detail_batch)
        cb = torch.from_numpy(c_tr[idx]).to(device)
        sb = torch.from_numpy(s_tr[idx]).to(device)
        tb = dbz_to_norm_torch(torch.from_numpy(t_tr[idx]).to(device)).unsqueeze(1)
        vb = torch.from_numpy(v_tr[idx]).to(device).unsqueeze(1)
        zb = torch.randn((len(idx), 1, TILE, TILE), device=device)

        opt.zero_grad(set_to_none=True)
        pred = v4(zb, cb, sb)
        l_rec = (F.smooth_l1_loss(pred, tb, beta=0.06, reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
        l_far = false_alarm_penalty_loss(pred, tb, vb)
        l_cov = coverage_calibration_loss(pred, tb, vb)
        l_reg = regional_conservation_loss(pred, tb, vb)
        l_psd = radial_psd_loss(pred, tb, vb)
        loss = l_rec + 0.14 * l_far + 0.10 * l_cov + 0.08 * l_reg + 0.05 * l_psd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(v4.parameters(), 2.0)
        opt.step()
        sched.step()
        _update_ema(ema, v4, decay=0.995)
        thermal_backoff(time.monotonic() - t_step)

        if step == 1 or step % 500 == 0 or step == args.detail_steps:
            ema.eval()
            preds = []
            with torch.inference_mode():
                for i in range(0, len(c_dv), 32):
                    cb_d = torch.from_numpy(c_dv[i : i + 32]).to(device)
                    sb_d = torch.from_numpy(s_dv[i : i + 32]).to(device)
                    z_d = torch.zeros((len(cb_d), 1, TILE, TILE), device=device)
                    out_d = ema.sample(cb_d, sb_d, z0=z_d).squeeze(1).cpu().numpy()
                    preds.append(norm_to_dbz(out_d))
            p_all = np.concatenate(preds, axis=0)
            m = eval_v2_gate_metrics(p_all, t_dv, v_dv, c_dv[:, :COND_V2_CH], l_dv)
            ab = m["bands"]["all"]
            sc = float(ab["fss_20_33km"]) + float(ab["fss_35_33km"]) - 0.5 * float(ab["far_20"])
            LOG.info(
                "DetailV4 %d/%d loss=%.4f dev fss20=%.4f fss35=%.4f far20=%.4f dry=%.5f (%.0fs)",
                step, args.detail_steps, float(loss.item()),
                ab["fss_20_33km"], ab["fss_35_33km"], ab["far_20"], ab["dry_fpr20"], time.monotonic() - t0,
            )
            if sc > best_sc:
                best_sc = sc
                torch.save({"model": ema.state_dict(), "step": step, "dev": ab, "version": VERSION_V4}, best_path)

    return best_path


@torch.inference_mode()
def run_verify(args: argparse.Namespace, device: torch.device) -> dict:
    out_dir: Path = args.out
    ds_dir = _resolve_dataset_dir()
    ex_te = np.load(out_dir / "syn_extra_test.npy").astype(np.float32)
    with np.load(ds_dir / "test.npz") as z:
        c2 = np.asarray(z["cond"], dtype=np.float32)
        sc = np.asarray(z["scalar"], dtype=np.float32)
        tg = np.asarray(z["target"], dtype=np.float32)
        vl = np.asarray(z["valid"], dtype=np.float32)
        ld = np.asarray(z["leads"], dtype=np.float32)
    c4 = np.concatenate((c2, ex_te), axis=1)

    v2 = ReflSharpNetV2().to(device).eval()
    v2.load_state_dict(torch.load(args.v2_ckpt, map_location=device, weights_only=True)["model"], strict=True)
    v4 = ReflDetailNetV4().to(device).eval()
    v4.load_state_dict(torch.load(out_dir / "detail_v4_best.pt", map_location=device, weights_only=True)["model"], strict=True)

    p_v2, p_v4 = [], []
    for i in range(0, len(c2), 32):
        g = torch.Generator(device=device).manual_seed(202600 + i)
        z0 = torch.randn((min(32, len(c2) - i), 1, TILE, TILE), device=device, generator=g)
        cb2 = torch.from_numpy(c2[i : i + 32]).to(device)
        cb4 = torch.from_numpy(c4[i : i + 32]).to(device)
        sb = torch.from_numpy(sc[i : i + 32]).to(device)
        p_v2.append(norm_to_dbz(v2.sample(cb2, sb, z0=z0).squeeze(1).cpu().numpy()))
        p_v4.append(norm_to_dbz(v4.sample(cb4, sb, z0=z0).squeeze(1).cpu().numpy()))

    pv2 = np.concatenate(p_v2, axis=0)
    pv4 = np.concatenate(p_v4, axis=0)
    m_v2 = eval_v2_gate_metrics(pv2, tg, vl, c2, ld)
    m_v4 = eval_v2_gate_metrics(pv4, tg, vl, c2, ld, ref_preds=pv2)

    a2, a4 = m_v2["bands"]["all"], m_v4["bands"]["all"]
    gates = {
        "fss20_33km_gt_v2": bool(a4["fss_20_33km"] > a2["fss_20_33km"]),
        "fss35_33km_ge_v2": bool(a4["fss_35_33km"] >= a2["fss_35_33km"]),
        "far_20_ok": bool(a4["far_20"] <= a2["far_20"] + 0.005),
        "extra_false_le_1": bool(a4.get("extra_false_per_1k_clear", 99.0) <= 1.0),
        "dry_fpr20_zero": bool(a4["dry_fpr20"] == 0.0),
    }
    report = {
        "version": VERSION_V4,
        "approved": bool(all(gates.values())),
        "gates": gates,
        "v2_all": a2,
        "v4_all": a4,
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
    ap.add_argument("--detail-steps", type=int, default=4000)
    ap.add_argument("--detail-batch", type=int, default=16)
    ap.add_argument("--detail-lr", type=float, default=5.0e-4)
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
