"""Train & strictly verify Wave 3 Track 3B: F60-F120 5-day multi-sensor ensemble.

Trains a 3-member diverse `NeuralAtmosV3Core` synoptic ensemble at 42 km (`192x120`,
`widths=(48, 64, 96, 128, 160)`, pure 3h steps `F00 -> F120` = 40 steps) sized to
run cleanly inside M1 Pro's 16 GB unified memory with a hard `vm.swapusage` guard.

Diversity across members:
  - Member 1: seed 101, dropout 0.00, train 2014-2024
  - Member 2: seed 202, dropout 0.04, train 2016-2024
  - Member 3: seed 303, dropout 0.06, train 2019-2024 (satellite/radar-rich era)

Strict untouched-2026 verification (`eval_2026_long120.json`) scores every member,
the 3-member ensemble mean, persistence baseline, and ensemble spread-skill across
`F12-60`, `F60-84`, `F84-120`, and per-lead `F12..F120`.

100% observation-only. Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .atlantic_buoys import STATIONS as ATLANTIC_BUOY_STATIONS, available_years as atlantic_buoy_years
from .buoys import STATIONS as BUOY_STATIONS
from .neural_atmos import (
    KT_TO_MS,
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    sample_sites,
)
from .neural_atmos_v2 import NeuralAtmosV2Analyzer, NeuralAtmosV2Grid, T925_OFF, TD925_OFF
from .neural_atmos_v3 import NeuralAtmosV3Core, compute_loss_v3
from .records import coordinates, target_ids
from .train_neural_atmos import _build_station_pairs
from .train_neural_atmos_v3 import (
    ATMS_DIR,
    F00_REFL_DIR,
    GOES_DIR,
    _assemble_batch_v3,
    _load_split_ram_v3,
)

LOG = logging.getLogger(__name__)
LONG120_VERSION = "neural-atmos-long120-42km-ens3"
OUT_ROOT = ROOT / "training" / "wave3_long120_20261231"
EVAL_LEADS_120 = (12, 24, 36, 48, 60, 72, 84, 96, 108, 120)

MEMBER_SPECS = (
    {"id": 1, "seed": 101, "dropout": 0.00, "start_year": 2014},
    {"id": 2, "seed": 202, "dropout": 0.04, "start_year": 2016},
    {"id": 3, "seed": 303, "dropout": 0.06, "start_year": 2019},
)


def _macos_swap_used_mb() -> float | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True, timeout=5)
        m = re.search(r"used\s*=\s*([0-9.]+)([KMG]?)", out)
        if not m:
            return None
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "G":
            return val * 1024.0
        if unit == "K":
            return val / 1024.0
        return val
    except Exception:
        return None


def _valid_issues_120(split: dict, max_lead: int = 120) -> np.ndarray:
    s_hr = int(split["s_hr"])
    n_t = split["surf"].shape[0]
    iss = split["issues"]
    ok = (iss - s_hr + max_lead) < n_t
    return iss[ok]


def _update_ema(ema: NeuralAtmosV3Core, model: NeuralAtmosV3Core, decay: float) -> None:
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm, alpha=1.0 - decay)


@torch.inference_mode()
def evaluate_long120(
    models: list[NeuralAtmosV3Core],
    split: dict,
    an: NeuralAtmosV2Analyzer,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r: tuple[np.ndarray, ...],
    device: torch.device,
    *,
    batch_size: int = 2,
    max_cycles: int | None = None,
) -> dict:
    """Evaluate single model or multi-member ensemble mean + spread-skill across F12..F120."""
    for m in models:
        m.eval()
    z9_bg, z8_bg, z7_bg, z5_bg, z2_bg = bg_r
    issues = _valid_issues_120(split, 120)
    if max_cycles:
        issues = issues[:max_cycles]
    n_l = len(EVAL_LEADS_120)
    n_m = len(models)

    fields = ("mslp_hpa", "temp_f", "dew_f", "wind10_ms", "z850_m", "z500_m", "wind500_ms", "z250_m")
    mae_sum = {f: np.zeros(n_l, np.float64) for f in fields}
    sq_sum = {f: np.zeros(n_l, np.float64) for f in fields}
    sp2_sum = {f: np.zeros(n_l, np.float64) for f in fields}
    pers_sum = {f: np.zeros(n_l, np.float64) for f in fields}
    cnt = {f: np.zeros(n_l, np.int64) for f in fields}

    s_hr = int(split["s_hr"])
    surf = split["surf"]
    upper = split["upper"]

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        s0, ctx, ih, tg = _assemble_batch_v3(split, hb, an, EVAL_LEADS_120, device)
        ps_list, pr_list = [], []
        for net in models:
            out = net(s0, ctx, ih, EVAL_LEADS_120, short_1h_until=0, return_aux=False)
            ps_list.append(sample_sites(out[:, :, :6], s_cfg).cpu().numpy())
            pr_list.append(sample_sites(out[:, :, 6:], r_cfg).cpu().numpy())
        ps_arr = np.stack(ps_list, axis=0)  # (M, B, L, 6, S)
        pr_arr = np.stack(pr_list, axis=0)  # (M, B, L, 21, R)

        # Persistence baseline from analysis hour (F00)
        idx0 = hb - s_hr
        u0 = idx0 // 12
        p_pers = (surf[idx0, :, 1] - 1013.25)[:, None, :]
        t_pers = ((surf[idx0, :, 2] - 32.0) * (5.0 / 9.0) - T2M_OFF)[:, None, :] * 1.8
        td_pers = ((surf[idx0, :, 3] - 32.0) * (5.0 / 9.0) - TD2M_OFF)[:, None, :] * 1.8
        w10_pers = np.hypot(surf[idx0, :, 4], surf[idx0, :, 5])[:, None, :]
        z8_pers = (upper[u0, :, 1, 4] - z8_bg[None])[:, None, :]
        z5_pers = (upper[u0, :, 3, 4] - z5_bg[None])[:, None, :]
        w5_pers = (np.hypot(upper[u0, :, 3, 2], upper[u0, :, 3, 3]) * KT_TO_MS)[:, None, :]
        z2_pers = (upper[u0, :, 4, 4] - z2_bg[None])[:, None, :]

        up_t = tg["up_t"]
        items = (
            ("mslp_hpa", ps_arr[:, :, :, 0], tg["mslp_a"], p_pers),
            ("temp_f", ps_arr[:, :, :, 1] * 1.8, tg["t2m_a"] * 1.8, t_pers),
            ("dew_f", ps_arr[:, :, :, 2] * 1.8, tg["td2m_a"] * 1.8, td_pers),
            ("wind10_ms", np.hypot(ps_arr[:, :, :, 3], ps_arr[:, :, :, 4]), np.hypot(tg["u10_ms"], tg["v10_ms"]), w10_pers),
            ("z850_m", pr_arr[:, :, :, 5], up_t[..., 1, 4] - z8_bg[None, None], z8_pers),
            ("z500_m", pr_arr[:, :, :, 15], up_t[..., 3, 4] - z5_bg[None, None], z5_pers),
            ("wind500_ms", np.hypot(pr_arr[:, :, :, 16], pr_arr[:, :, :, 17]), np.hypot(up_t[..., 3, 2], up_t[..., 3, 3]) * KT_TO_MS, w5_pers),
            ("z250_m", pr_arr[:, :, :, 18], up_t[..., 4, 4] - z2_bg[None, None], z2_pers),
        )
        for key, preds_m, obs, pers in items:
            p_mean = preds_m.mean(axis=0)
            p_var = preds_m.var(axis=0, ddof=1) if n_m > 1 else np.zeros_like(p_mean)
            for li in range(n_l):
                ok = np.isfinite(obs[:, li]) & np.isfinite(p_mean[:, li])
                if ok.any():
                    err = p_mean[:, li][ok] - obs[:, li][ok]
                    mae_sum[key][li] += float(np.abs(err).sum())
                    sq_sum[key][li] += float((err * err).sum())
                    sp2_sum[key][li] += float(p_var[:, li][ok].sum())
                    if pers.shape[1] == 1:
                        pers_v = pers[:, 0][ok]
                        ok_p = np.isfinite(pers_v)
                        if ok_p.any():
                            pers_sum[key][li] += float(np.abs(pers_v[ok_p] - obs[:, li][ok][ok_p]).sum())
                    cnt[key][li] += int(ok.sum())
        if device.type == "mps" and (i // batch_size) % 20 == 0:
            torch.mps.empty_cache()

    def _band(idxs: list[int]) -> dict:
        out = {}
        for f in fields:
            c = int(cnt[f][idxs].sum())
            if c > 0:
                mae = float(mae_sum[f][idxs].sum() / c)
                rmse = float(np.sqrt(sq_sum[f][idxs].sum() / c))
                out[f] = round(mae, 4)
                if pers_sum[f][idxs].sum() > 0:
                    p_mae = float(pers_sum[f][idxs].sum() / c)
                    out[f"{f}_skill_vs_pers"] = round(1.0 - mae / max(p_mae, 1e-6), 4)
                if n_m > 1:
                    sp = float(np.sqrt(sp2_sum[f][idxs].sum() / c))
                    out[f"{f}_spread_rmse_ratio"] = round(sp / max(rmse, 1e-6), 4)
        return out

    b_12_60 = [i for i, h in enumerate(EVAL_LEADS_120) if 12 <= h <= 60]
    b_60_84 = [i for i, h in enumerate(EVAL_LEADS_120) if 60 <= h <= 84]
    b_84_120 = [i for i, h in enumerate(EVAL_LEADS_120) if 84 <= h <= 120]
    per_lead = {f"F{h:03d}": _band([i]) for i, h in enumerate(EVAL_LEADS_120)}
    return {
        "cycles": int(len(issues)),
        "members": int(n_m),
        "bands": {
            "F12_60": _band(b_12_60),
            "F60_84": _band(b_60_84),
            "F84_120": _band(b_84_120),
        },
        "per_lead": per_lead,
    }


def _train_member(
    spec: dict,
    args: argparse.Namespace,
    q_ids: np.ndarray,
    a_meta: dict,
    grid: NeuralAtmosV2Grid,
    an: NeuralAtmosV2Analyzer,
    s_cfg: dict[str, Tensor],
    r_cfg: dict[str, Tensor],
    bg_r: tuple[np.ndarray, ...],
    bg_r_t: tuple[Tensor, ...],
    pi_t: Tensor,
    pj_t: Tensor,
    dv: dict,
    use_atl: bool,
    device: torch.device,
) -> Path:
    mid = int(spec["id"])
    seed = int(spec["seed"])
    dropout = float(spec["dropout"])
    start_yr = max(int(spec["start_year"]), int(args.min_train_year))
    m_dir = args.out / f"member_{mid}"
    m_dir.mkdir(parents=True, exist_ok=True)
    best_ema_p = m_dir / "best_ema.pt"

    torch.manual_seed(seed)
    np.random.seed(seed)
    LOG.info("=== Member %d/%d: seed=%d dropout=%.2f train=%d-2024 ===", mid, args.members, seed, dropout, start_yr)

    tr = _load_split_ram_v3(
        start_yr, 2025, q_ids, stride_h=args.train_stride_h,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        low_ram=True, half_res=True, use_atlantic_buoys=use_atl,
    )
    tr_issues = _valid_issues_120(tr, 120)
    LOG.info("Member %d valid train issues (through F120): %d", mid, len(tr_issues))

    model = NeuralAtmosV3Core(
        grid=grid, widths=tuple(args.widths), dropout=dropout, use_checkpoint=True,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    stages = (
        ("A", args.steps_a, 1.5e-3, (6, 12, 24, 36, 48, 60), args.batch_a),
        ("B", args.steps_b, 7.0e-4, (12, 24, 48, 72, 84, 96), args.batch_bc),
        ("C", args.steps_c, 3.5e-4, (12, 36, 60, 72, 84, 96, 108, 120), args.batch_bc),
    )
    rng = np.random.default_rng(seed)
    t0 = last_t = time.monotonic()
    best_obj = best_ema_obj = float("inf")
    g_step = 0
    total_steps = sum(s[1] for s in stages)

    for sname, n_steps, lr, leads_cur, bsz in stages:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)
        LOG.info("m%d Stage %s: %d steps lr=%.1e B=%d maxF=%d", mid, sname, n_steps, lr, bsz, leads_cur[-1])
        for _ in range(1, n_steps + 1):
            g_step += 1
            model.train()
            hb = rng.choice(tr_issues, size=bsz, replace=False)
            s0, ctx, ih, tg = _assemble_batch_v3(
                tr, hb, an, leads_cur, device,
                arctic_raob_drop=0.45, sat_drop=0.20, refl_drop=0.20, atms_drop=0.25, rng=rng,
            )
            opt.zero_grad(set_to_none=True)
            out, aux = model(s0, ctx, ih, leads_cur, short_1h_until=0, return_aux=True)
            loss, parts = compute_loss_v3(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                LOG.warning("m%d skipping non-finite step %d", mid, g_step)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            _update_ema(ema, model, decay=0.995 if g_step > 200 else 0.96)
            loss_val = float(loss.item())
            del out, aux, loss, s0, ctx, ih, tg
            if device.type == "mps" and g_step % 10 == 0:
                torch.mps.empty_cache()

            if g_step % 50 == 0:
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()
                sw = _macos_swap_used_mb()
                if sw is not None and sw > args.swap_limit_mb:
                    LOG.warning("SWAP GUARD triggered (used=%.0f MB > %.0f MB)! Saving safety ckpt & exiting.", sw, args.swap_limit_mb)
                    torch.save({
                        "version": LONG120_VERSION, "member": mid, "step": g_step,
                        "state": {k: v.cpu() for k, v in ema.state_dict().items()},
                        "widths": tuple(args.widths), "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m},
                        "aborted_for_swap": True,
                    }, m_dir / "swap_abort_ema.pt")
                    raise SystemExit(2)

            if g_step in (1, 100) or g_step % 200 == 0 or g_step == total_steps:
                sw = _macos_swap_used_mb()
                sw_s = f" swap={sw:.0f}MB" if sw is not None else ""
                LOG.info("m%d[%s] step %d/%d maxF=%d loss=%.4f mslp=%.2f t2=%.2f z5=%.1f%s elapsed=%.1fs",
                         mid, sname, g_step, total_steps, leads_cur[-1], loss_val,
                         parts["mslp"], parts["t2_f"], parts["z500"], sw_s, time.monotonic() - t0)
                now_t = time.monotonic()
                thermal_backoff(now_t - last_t)
                last_t = now_t

            if g_step % args.eval_every == 0 or g_step == total_steps:
                for tag, net, is_ema in (("raw", model, False), ("ema", ema, True)):
                    rep = evaluate_long120([net], dv, an, s_cfg, r_cfg, bg_r, device, batch_size=args.eval_batch)
                    b60 = rep["bands"]["F60_84"]
                    b120 = rep["bands"]["F84_120"]
                    b_s = rep["bands"]["F12_60"]
                    # Emphasize Days 2.5–5 while keeping Days 0.5–2.5 sharp
                    obj = (
                        0.30 * (b_s["mslp_hpa"] + 0.05 * b_s["z500_m"] + 0.12 * b_s["temp_f"])
                        + 0.35 * (b60["mslp_hpa"] + 0.05 * b60["z500_m"] + 0.12 * b60["temp_f"])
                        + 0.35 * (b120["mslp_hpa"] + 0.05 * b120["z500_m"] + 0.12 * b120["temp_f"])
                    )
                    LOG.info(
                        "DEV 2025 m%d [%s] step %d: F12-60 P=%.2f Z5=%.1f | F60-84 P=%.2f Z5=%.1f (sk=%.2f) | "
                        "F84-120 P=%.2f Z5=%.1f (sk=%.2f) | obj=%.4f",
                        mid, tag, g_step,
                        b_s["mslp_hpa"], b_s["z500_m"],
                        b60["mslp_hpa"], b60["z500_m"], b60.get("z500_m_skill_vs_pers", 0),
                        b120["mslp_hpa"], b120["z500_m"], b120.get("z500_m_skill_vs_pers", 0),
                        obj,
                    )
                    if (not is_ema and obj < best_obj) or (is_ema and obj < best_ema_obj):
                        if is_ema:
                            best_ema_obj = obj
                        else:
                            best_obj = obj
                        fname = "best_ema.pt" if is_ema else "best.pt"
                        torch.save({
                            "version": LONG120_VERSION, "member": mid, "seed": seed,
                            "dropout": dropout, "train_start_year": start_yr,
                            "step": g_step, "params": n_params, "obj": obj,
                            "widths": tuple(args.widths),
                            "short_1h_until": 0,
                            "arctic_signature": a_meta["signature"],
                            "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m},
                            "state": {k: v.cpu() for k, v in net.state_dict().items()},
                            "dev_2025": rep,
                        }, m_dir / fname)
    del tr, model, ema
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    return best_ema_p


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("smoke", "all", "verify"), required=True)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    ap.add_argument("--refl-dir", type=Path, default=F00_REFL_DIR)
    ap.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    ap.add_argument("--widths", type=int, nargs=5, default=[48, 64, 96, 128, 160])
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--min-train-year", type=int, default=2014)
    ap.add_argument("--train-stride-h", type=int, default=6)
    ap.add_argument("--batch-a", type=int, default=4)
    ap.add_argument("--batch-bc", type=int, default=2)
    ap.add_argument("--steps-a", type=int, default=1200)
    ap.add_argument("--steps-b", type=int, default=900)
    ap.add_argument("--steps-c", type=int, default=900)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--swap-limit-mb", type=float, default=4500.0)
    ap.add_argument("--no-atlantic-buoys", action="store_true")
    args = ap.parse_args()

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
        LOG.info("Atlantic buoys ENABLED: %d total ocean buoys", len(b_coords))
    else:
        LOG.info("Atlantic buoys not present; using %d Pacific/Gulf buoys", len(b_coords))

    grid = NeuralAtmosV2Grid(nx=192, ny=120, dx_m=42000.0, dy_m=42000.0)
    topo = ROOT / "topography.tif"
    an = NeuralAtmosV2Analyzer(
        np.concatenate((s_conus, s_arctic), axis=0),
        np.concatenate((r_conus, r_arctic), axis=0),
        buoy_lonlat=b_coords, grid=grid, topo_path=topo if topo.is_file() else None,
    )
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(s_conus).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(r_conus).items()}
    bg_r = grid.background_heights(r_conus[:, 1])
    bg_r_t = tuple(torch.from_numpy(x).to(device) for x in bg_r)
    pairs = _build_station_pairs(s_conus)
    pi_t, pj_t = torch.from_numpy(pairs[0]).to(device), torch.from_numpy(pairs[1]).to(device)

    LOG.info("%s stage=%s device=%s grid=%dx%d widths=%s members=%d",
             LONG120_VERSION, args.stage, device, grid.nx, grid.ny, tuple(args.widths), args.members)

    if args.stage == "smoke":
        tr = _load_split_ram_v3(
            2024, 2025, q_ids, stride_h=24,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            low_ram=True, half_res=True, use_atlantic_buoys=use_atl,
        )
        tr_iss = _valid_issues_120(tr, 120)
        model = NeuralAtmosV3Core(grid=grid, widths=tuple(args.widths), use_checkpoint=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=2e-4)
        rng = np.random.default_rng(101)
        t0 = time.monotonic()
        for step, leads, bsz in ((1, (12, 24, 48, 60), args.batch_a), (2, (12, 36, 60, 84, 96, 120), args.batch_bc)):
            ts = time.monotonic()
            hb = rng.choice(tr_iss, size=min(bsz, len(tr_iss)), replace=False)
            s0, ctx, ih, tg = _assemble_batch_v3(tr, hb, an, leads, device, rng=rng)
            opt.zero_grad(set_to_none=True)
            out, aux = model(s0, ctx, ih, leads, short_1h_until=0, return_aux=True)
            loss, parts = compute_loss_v3(out, aux, tg, s_cfg, r_cfg, bg_r_t, pi_t, pj_t, device)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite long120 smoke loss step {step}: {parts}")
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            sw = _macos_swap_used_mb()
            LOG.info("SMOKE long120 step %d/2 B=%d maxF=%d loss=%.4f gnorm=%.3f swap=%sMB (step=%.2fs total=%.2fs)",
                     step, bsz, leads[-1], float(loss.item()), gnorm,
                     f"{sw:.0f}" if sw is not None else "n/a", time.monotonic() - ts, time.monotonic() - t0)
        rep = evaluate_long120([model], tr, an, s_cfg, r_cfg, bg_r, device, batch_size=2, max_cycles=4)
        LOG.info("SMOKE F84-120 eval: %s", rep["bands"]["F84_120"])
        return

    member_ckpts: list[Path] = []
    if args.stage == "all":
        dv = _load_split_ram_v3(
            2025, 2026, q_ids, stride_h=12,
            goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
            low_ram=True, half_res=True, use_atlantic_buoys=use_atl,
        )
        for spec in MEMBER_SPECS[: args.members]:
            p = _train_member(
                spec, args, q_ids, a_meta, grid, an, s_cfg, r_cfg, bg_r, bg_r_t, pi_t, pj_t, dv, use_atl, device,
            )
            member_ckpts.append(p)
    else:
        for spec in MEMBER_SPECS[: args.members]:
            p = out_dir / f"member_{spec['id']}" / "best_ema.pt"
            if p.is_file():
                member_ckpts.append(p)
        if not member_ckpts:
            raise FileNotFoundError(f"No trained member checkpoints found under {out_dir}")

    # Untouched 2026 verification: each member solo + full ensemble mean & spread-skill
    te = _load_split_ram_v3(
        2026, 2027, q_ids, stride_h=12,
        goes_dir=args.goes_dir, refl_dir=args.refl_dir, atms_dir=args.atms_dir,
        low_ram=True, half_res=True, use_atlantic_buoys=use_atl,
    )
    loaded: list[NeuralAtmosV3Core] = []
    solo_reports: dict[str, dict] = {}
    for p in member_ckpts:
        ck = torch.load(p, map_location=device, weights_only=False)
        net = NeuralAtmosV3Core(grid=grid, widths=tuple(ck["widths"]), use_checkpoint=False).to(device)
        net.load_state_dict(ck["state"])
        net.eval()
        loaded.append(net)
        mtag = f"member_{ck.get('member', len(loaded))}"
        rep_m = evaluate_long120([net], te, an, s_cfg, r_cfg, bg_r, device, batch_size=args.eval_batch)
        solo_reports[mtag] = rep_m
        LOG.info("TEST 2026 %s F60-84=%s | F84-120=%s", mtag, rep_m["bands"]["F60_84"], rep_m["bands"]["F84_120"])

    rep_ens = evaluate_long120(loaded, te, an, s_cfg, r_cfg, bg_r, device, batch_size=args.eval_batch)
    out_json = {
        "version": LONG120_VERSION,
        "members": len(loaded),
        "widths": list(args.widths),
        "grid": {"nx": grid.nx, "ny": grid.ny, "dx_m": grid.dx_m, "dy_m": grid.dy_m},
        "solo": solo_reports,
        "ensemble": rep_ens,
    }
    (out_dir / "eval_2026_long120.json").write_text(json.dumps(out_json, indent=2) + "\n")
    LOG.info("TEST 2026 ENS%d F12-60:  %s", len(loaded), rep_ens["bands"]["F12_60"])
    LOG.info("TEST 2026 ENS%d F60-84:  %s", len(loaded), rep_ens["bands"]["F60_84"])
    LOG.info("TEST 2026 ENS%d F84-120: %s", len(loaded), rep_ens["bands"]["F84_120"])


if __name__ == "__main__":
    main()
