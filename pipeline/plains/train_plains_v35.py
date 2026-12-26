"""Train & verify PlainsNet-v3.5 (explicit advection + synoptic physics priors + physics losses).

100% observation-only: combines 11-year (2014-2024) BuoyGraftedPlainsNet (bias_free=True,
GAUGE_QC, 2x F01-F24 lead emphasis) with:
  - Step 1A: Zero-initialized PhysicsPriorAdapter (F00 gradients, geostrophic/ageostrophic
             winds, thermal/moisture advection, divergence, vorticity, tendencies, and
             semi-Lagrangian back-trajectory advected priors).
  - Step 2 : Soft hydrostatic hypsometric upper-air loss (w=0.04) and surface Td<=T /
             vector-speed consistency loss (w=0.025) — zero extra inference cost!

Verifies strictly on untouched 2026 (288 starts, ALL ASOS + 128 independent rural USCRN +
radiosondes) head-to-head against v2a AND live fart-core9-v2!
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import train_plains_v32 as v32
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .conditions import blend_core_series
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .network import batch
from .physics_priors import (
    PhysicsPlainsNet,
    hydrostatic_hypsometric_loss,
    load_v35_checkpoint,
    save_v35_checkpoint,
    surface_consistency_loss,
)
from .records import History, coordinates, target_ids, training_surface, upper_history
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v34 import _blend_multi, _short_lead_sample
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import GAUGE_QC, build, components, event6, gauge_targets, parse_date, temperature_normals
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "physics_20261226" / "v35_plains_phys_bf"
V32_ROOT = ROOT / "training" / "priority_20261225" / "v32_plains_11yr_bf"
V34_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
CORE9_V2_BLEND = {
    "1-3": 0.25,
    "4-12": 0.60,
    "13-24": 0.75,
    "25-36": 0.75,
    "37-48": 0.75,
    "49-60": 0.75,
}
LEAD_BANDS = (
    ("1-3", (1, 3)),
    ("4-12", (4, 12)),
    ("13-24", (13, 24)),
    ("25-36", (25, 36)),
    ("37-48", (37, 48)),
    ("49-60", (49, 60)),
)

HYPSO_W = 0.04
SURF_CONS_W = 0.025

MEMBER_SPECS_V35 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 35101, "lr": 9.0e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 35202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 35303, "lr": 8.0e-4},
)


def _lw_from_map(w_map: dict[str, float]) -> np.ndarray:
    lw = np.zeros(len(EVAL_LEADS), dtype=np.float32)
    for bname, (lo, hi) in LEAD_BANDS:
        lw[(EVAL_LEADS >= lo) & (EVAL_LEADS <= hi)] = float(w_map[bname])
    return lw


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _validate_v35(model: PhysicsPlainsNet, hist: History, buoy_obs, buoy_first, val_hours: np.ndarray, q_all: np.ndarray, device: torch.device) -> dict:
    model.eval()
    qt = torch.from_numpy(q_all).to(device)
    losses, t_errs, p_errs = [], [], []
    with torch.inference_mode():
        for i in range(0, len(val_hours), 16):
            h = val_hours[i : i + 16]
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            leads_2d = np.broadcast_to(EVAL_LEADS[None, :], (len(h), len(EVAL_LEADS)))
            bat = _to_device(batch(win, EVAL_LEADS), device)
            truth_np, prof_np = hist.labels(h, EVAL_LEADS, q_all)
            w6_np = event6(hist, h, leads_2d, q_all)
            f, a = model(bat, bseq, qt)
            truth = torch.from_numpy(truth_np).to(device)
            prof = torch.from_numpy(prof_np).to(device)
            w6 = torch.from_numpy(w6_np).to(device)
            loss = components(f, truth, a, prof, w6, bat.leads).sum()
            losses.append(float(loss.item()))
            ft = f.cpu().numpy()
            ok_t = np.isfinite(truth_np[..., 0])
            ok_p = np.isfinite(truth_np[..., 6])
            t_errs.append((np.abs(ft[..., 0] - np.nan_to_num(truth_np[..., 0])) * ok_t).sum(axis=(0, 2)) / np.maximum(1, ok_t.sum(axis=(0, 2))))
            p_errs.append((np.abs(ft[..., 6] - np.nan_to_num(truth_np[..., 6])) * ok_p).sum(axis=(0, 2)) / np.maximum(1, ok_p.sum(axis=(0, 2))))
    return {
        "loss": float(np.mean(losses)),
        "temp_mae": [round(float(x), 4) for x in np.mean(t_errs, axis=0)],
        "pressure_mae": [round(float(x), 4) for x in np.mean(p_errs, axis=0)],
    }


def _update_ema(ema: PhysicsPlainsNet, model: PhysicsPlainsNet, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def train_member_v35(spec: dict, steps: int = 20000, batch_size: int = 12, queries: int = 80, ema_decay: float = 0.9985) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    member = int(spec["member"])
    ckpt = OUT_ROOT / f"member-{member}.pt"
    if ckpt.is_file():
        LOG.info("Skipping existing v3.5 member-%d (%s)", member, ckpt)
        return ckpt

    seed = int(spec["seed"])
    lr = float(spec["lr"])
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    sites = catalog()
    surf_sites = sites["surface"]
    coords = coordinates(surf_sites)
    radios = coordinates(sites["balloons"])
    q_all = target_ids(surf_sites)
    prob = np.array([2.4 if surf_sites[i]["asos"] else 1.0 for i in q_all], dtype=np.float64)
    prob /= prob.sum()

    start_h = parse_date("2014-01-05")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    hist = History(start_h - 72, training_surface(start_h - 72, end_h - 1), upper_history(start_h - 72, end_h - 1))
    tr_slice = hist.surface[72 : split_h - start_h + 72]
    normals = temperature_normals(tr_slice, start_h, coords)
    np.save(OUT_ROOT / "normals.npy", normals.astype(np.float32))
    qualified = gauge_targets(tr_slice, start_h)

    buoy_obs, buoy_first = _load_buoy_range(2014, 2025)
    tail = HORIZON + 24
    train_pool = np.arange(start_h, split_h - tail)
    coverage = np.isfinite(tr_slice[:, : min(72, tr_slice.shape[1]), 0]).sum(-1)
    n_pool = min(len(train_pool), len(coverage))
    train_pool = train_pool[:n_pool][coverage[:n_pool] >= 40]
    val_hours = np.linspace(split_h + 48, end_h - tail, 256, dtype=np.int64)

    base = build(
        normals,
        depth=int(spec["depth"]),
        dropout=float(spec["dropout"]),
        upstream=bool(spec["upstream"]),
        adaptive=bool(spec["adaptive"]),
        evolve=bool(spec["evolve"]),
    )
    model = PhysicsPlainsNet(base, coords, radios, buoy_dropout=0.15, bias_free=True)
    v32._init_nonzero_buoy_heads(model.graft)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info(
        "PlainsNet-v3.5 (physics priors + losses, 2x F01-F24) m%d init (params=%d, hypso=%.3f, surf=%.3f, device=%s)",
        member, n_params, HYPSO_W, SURF_CONS_W, device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    check_every = 2000
    t0 = time.time()
    last_s = 0.0

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        h = rng.choice(train_pool, size=batch_size, replace=False)
        q = rng.choice(q_all, size=min(queries, len(q_all)), replace=False, p=prob)
        leads = _short_lead_sample(rng, batch_size, k=8)
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, leads), device)
        qt = torch.from_numpy(q).to(device)
        truth_np, prof_np = hist.labels(h, leads, q)
        w6_np = event6(hist, h, leads, q)

        endpoint = h[:, None] + leads - start_h
        keep = qualified[endpoint[..., None], q]
        truth_np[..., 8][~keep] = np.nan
        prev_idx = np.maximum(0, endpoint - 5)
        w6_np[~keep | ~qualified[prev_idx[..., None], q] | (endpoint < 5)[..., None]] = np.nan

        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(w6_np).to(device)

        warm = min(1.0, step / max(1, steps // 14))
        cos = 0.03 + 0.485 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        f, a = model(bat, bseq, qt)
        base_loss = components(f, truth, a, prof, w6, bat.leads).sum()
        hy_loss = hydrostatic_hypsometric_loss(a)
        sc_loss = surface_consistency_loss(f)
        loss = base_loss + HYPSO_W * hy_loss + SURF_CONS_W * sc_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, ema_decay if step > 600 else 0.96)
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            v_raw = _validate_v35(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            v_ema = _validate_v35(ema, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 4),
                    "hypso": round(float(hy_loss.detach()), 4),
                    "surf_cons": round(float(sc_loss.detach()), 4),
                    "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                    "tag": tag, "temp_mae": cand_v["temp_mae"], "pressure_mae": cand_v["pressure_mae"],
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            new_best = cand_v["loss"] < best_loss
            LOG.info(
                "V35 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) hy=%.4f sc=%.4f T=%s (%.0fs)",
                member, step, steps, v_raw["loss"], v_ema["loss"],
                cand_v["loss"] if new_best else best_loss,
                step if new_best else best_step, tag,
                float(hy_loss.detach()), float(sc_loss.detach()),
                cand_v["temp_mae"][:4], time.time() - t0,
            )
            if new_best:
                best_loss, best_step, best_tag = cand_v["loss"], step, tag
                save_v35_checkpoint(cand_net, ckpt, {
                    **spec,
                    "params": n_params,
                    "bias_free": True,
                    "lead_emphasis": "2x_F01_F24",
                    "hypso_w": HYPSO_W,
                    "surf_cons_w": SURF_CONS_W,
                    "step": step,
                    "tag": tag,
                    "val_loss": best_loss,
                    "start": int(start_h),
                    "split": int(split_h),
                    "end": int(end_h),
                })
    return ckpt


def _predict_group(models: list, hist: History, buoy_obs, buoy_first, issues: np.ndarray, q_all: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    qt = torch.from_numpy(q_all).to(device)
    surf_out = []
    air_out = []
    with torch.inference_mode():
        for i in range(0, len(issues), 12):
            sl = slice(i, min(i + 12, len(issues)))
            h = issues[sl]
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            sf_list, af_list = [], []
            for m in models:
                sf, af = m(bat, bseq, qt)
                sf_list.append(sf.cpu().numpy())
                af_list.append(af.cpu().numpy())
            surf_out.append(_combine_ensemble(sf_list))
            air_out.append(np.mean(af_list, axis=0).astype(np.float32))
    return np.concatenate(surf_out, axis=0), np.concatenate(air_out, axis=0)


def verify_2026() -> Path:
    from .observations import LEVELS
    from .records import UPPER_STEPS
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])

    n35 = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    m35 = [load_v35_checkpoint(OUT_ROOT / f"member-{k}.pt", n35, coords, radios, device)[0] for k in (1, 2, 3)]
    n32 = np.load(V32_ROOT / "normals.npy", allow_pickle=False)
    m32 = [v32.load_v32_checkpoint(V32_ROOT / f"member-{k}.pt", n32, coords, radios, device)[0] for k in (1, 2, 3)]
    n34 = np.load(V34_ROOT / "normals.npy", allow_pickle=False)
    m34 = [v32.load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    p_v2a = np.empty((len(issues), len(EVAL_LEADS), len(q_all), 18), dtype=np.float32)
    a_v2a_list = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        sf, af = v2a.predict(hist.inputs(issues[sl]), EVAL_LEADS)
        p_v2a[sl] = sf
        a_v2a_list.append(af)
    a_v2a = np.concatenate(a_v2a_list, axis=0)

    p_v32, a_v32 = _predict_group(m32, hist, buoy_obs, buoy_first, issues, q_all, device)
    p_v34, a_v34 = _predict_group(m34, hist, buoy_obs, buoy_first, issues, q_all, device)
    p_v35, a_v35 = _predict_group(m35, hist, buoy_obs, buoy_first, issues, q_all, device)

    lw_c9 = _lw_from_map(CORE9_V2_BLEND)
    p_v32_34 = _blend_multi([(1.0, p_v32), (1.0, p_v34)])
    p_core9_live = blend_core_series(p_v2a, p_v32_34, lw_c9)
    a_core9_live = (1.0 - 0.641667) * a_v2a + 0.641667 * (0.5 * a_v32 + 0.5 * a_v34)

    p_v32_35 = _blend_multi([(1.0, p_v32), (1.0, p_v35)])
    p_core9_v35 = blend_core_series(p_v2a, p_v32_35, lw_c9)
    a_core9_v35 = (1.0 - 0.641667) * a_v2a + 0.641667 * (0.5 * a_v32 + 0.5 * a_v35)

    p_v34_35 = _blend_multi([(1.0, p_v34), (1.0, p_v35)])
    p_core9_34_35 = blend_core_series(p_v2a, p_v34_35, lw_c9)
    a_core9_34_35 = (1.0 - 0.641667) * a_v2a + 0.641667 * (0.5 * a_v34 + 0.5 * a_v35)

    p_v3_all = _blend_multi([(1.0, p_v32), (1.0, p_v34), (1.0, p_v35)])
    p_core12 = blend_core_series(p_v2a, p_v3_all, lw_c9)
    a_core12 = (1.0 - 0.641667) * a_v2a + 0.641667 * ((a_v32 + a_v34 + a_v35) / 3.0)

    variants = {
        "v2a": (p_v2a, a_v2a),
        "core9_live": (p_core9_live, a_core9_live),
        "v35": (p_v35, a_v35),
        "core9_v35": (p_core9_v35, a_core9_v35),
        "core9_34_35": (p_core9_34_35, a_core9_34_35),
        "core12_phys": (p_core12, a_core12),
    }

    n_i, n_l = len(issues), len(EVAL_LEADS)
    field_names = [k for k, _ in FIELDS_MAP]
    asos_err = {vn: {k: np.zeros((n_i, n_l), np.float64) for k in field_names} for vn in variants}
    asos_cnt = {k: np.zeros((n_i, n_l), np.int64) for k in field_names}
    uscrn_err = {vn: np.zeros((n_i, n_l), np.float64) for vn in variants}
    uscrn_cnt = np.zeros((n_i, n_l), np.int64)

    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    n_u = len(uscrn_sites)
    weeks = issues // 168

    def _proj_uscrn(arr: np.ndarray, h: np.ndarray) -> np.ndarray:
        valid = (h[:, None] + EVAL_LEADS).ravel()
        px = uscrn_grid.surface(arr.reshape(-1, len(v2a.ids), arr.shape[-1]), valid, terrain)
        return constrain(px.reshape(len(h), n_l, n_u, -1))

    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    ua_err = {vn: [0.0, 0] for vn in variants}

    for i in range(0, n_i, 12):
        sl = slice(i, min(i + 12, n_i))
        h = issues[sl]
        win = hist.inputs(h)
        truth_asos, _ = hist.labels(h, EVAL_LEADS, q_all)
        for li in range(n_l):
            for name, col in FIELDS_MAP:
                y = truth_asos[:, li, :, col]
                ok = np.isfinite(y)
                asos_cnt[name][sl, li] = ok.sum(axis=1)
                if ok.any():
                    y0 = np.nan_to_num(y)
                    for vn, (arr, _) in variants.items():
                        asos_err[vn][name][sl, li] = (np.abs(arr[sl, li, :, col] - y0) * ok).sum(axis=1)
        y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start]
        tg = y_u[:, :, :, 0]
        ok_u = np.isfinite(tg)
        uscrn_cnt[sl] = ok_u.sum(axis=2)
        if ok_u.any():
            tg0 = np.nan_to_num(tg)
            for vn, (arr, _) in variants.items():
                up = _proj_uscrn(arr[sl], h)
                uscrn_err[vn][sl] = (np.abs(up[:, :, :, 0] - tg0) * ok_u).sum(axis=2)
        # Upper-air T
        stamp = (h - hist.start - win.age) // 12
        valid_u = stamp[:, None] + UPPER_STEPS
        u_obs = hist.upper[valid_u][..., lvl_idx, 0]
        ok_ua = np.isfinite(u_obs)
        if ok_ua.any():
            c_ua = int(ok_ua.sum())
            u0 = np.nan_to_num(u_obs)
            for vn, (_, anc) in variants.items():
                ua_err[vn][0] += float((np.abs(anc[sl][..., lvl_idx, 0] - u0) * ok_ua).sum(dtype=np.float64))
                ua_err[vn][1] += c_ua

    def _summarize(l_idx: list[int]) -> dict:
        a_out: dict = {}
        for name in field_names:
            c = asos_cnt[name][:, l_idx].sum(axis=1)
            tot = max(1, int(c.sum()))
            row = {vn: round(float(asos_err[vn][name][:, l_idx].sum() / tot), 5) for vn in variants}
            for cand in ("core9_v35", "core9_34_35", "core12_phys"):
                diff = (asos_err[cand][name][:, l_idx] - asos_err["core9_live"][name][:, l_idx]).sum(axis=1)
                lo, hi = _bootstrap_mae_diff(diff, c, weeks)
                row[f"ci95_{cand}_minus_c9live"] = [round(lo, 5), round(hi, 5)]
            a_out[name] = row
        cu = uscrn_cnt[:, l_idx].sum(axis=1)
        totu = max(1, int(cu.sum()))
        u_out = {vn: round(float(uscrn_err[vn][:, l_idx].sum() / totu), 5) for vn in variants}
        for cand in ("core9_v35", "core9_34_35", "core12_phys"):
            diff = (uscrn_err[cand][:, l_idx] - uscrn_err["core9_live"][:, l_idx]).sum(axis=1)
            lo, hi = _bootstrap_mae_diff(diff, cu, weeks)
            u_out[f"ci95_{cand}_minus_c9live"] = [round(lo, 5), round(hi, 5)]
        return {"asos": a_out, "uscrn_temp_f": u_out}

    all_idx = list(range(n_l))
    short_idx = [li for li, h in enumerate(EVAL_LEADS.tolist()) if int(h) <= 24]
    overall = _summarize(all_idx)
    short = _summarize(short_idx)
    ua_t = {vn: round(ua_err[vn][0] / max(1, ua_err[vn][1]), 4) for vn in variants}

    # Strict promotion checks vs LIVE fart-core9-v2 for core12_phys
    c12_beats = (
        all(overall["asos"][k]["core12_phys"] < overall["asos"][k]["core9_live"] for k in field_names)
        and overall["uscrn_temp_f"]["core12_phys"] < overall["uscrn_temp_f"]["core9_live"]
        and ua_t["core12_phys"] <= ua_t["core9_live"]
        and all(overall["asos"][k]["ci95_core12_phys_minus_c9live"][1] <= 0.0 for k in field_names)
        and overall["uscrn_temp_f"]["ci95_core12_phys_minus_c9live"][1] <= 0.0
    )

    results = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "starts": int(len(issues)),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(len(uscrn_sites)),
        "hypso_w": HYPSO_W,
        "surf_cons_w": SURF_CONS_W,
        "core9_live_weights": CORE9_V2_BLEND,
        "core12_beats_core9_live": bool(c12_beats),
        "ua_T": ua_t,
        "overall_F01_F60": overall,
        "short_F01_F24": short,
    }
    out_path = OUT_ROOT / "verification_2026.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False))
    LOG.info("V35 core12_beats_core9_live=%s ua_T=%s", c12_beats, ua_t)
    LOG.info("V35 OVERALL ASOS: %s", json.dumps(overall["asos"]))
    LOG.info("V35 OVERALL USCRN: %s", json.dumps(overall["uscrn_temp_f"]))
    LOG.info("V35 SHORT ASOS: %s", json.dumps(short["asos"]))
    LOG.info("V35 SHORT USCRN: %s", json.dumps(short["uscrn_temp_f"]))
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("train", "verify", "all"))
    ap.add_argument("--steps", type=int, default=20000)
    args = ap.parse_args()
    if args.cmd in ("train", "all"):
        for spec in MEMBER_SPECS_V35:
            train_member_v35(spec, steps=args.steps)
    if args.cmd in ("verify", "all"):
        verify_2026()


if __name__ == "__main__":
    main()
