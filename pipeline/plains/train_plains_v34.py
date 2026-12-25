"""Train, freeze & verify PlainsNet-v3.4 (short-to-medium lead specialist, bias-free 11yr).

100% plug-compatible with V32_VERSION / load_v32_checkpoint (BuoyGraftedPlainsNet,
bias_free=True, GAUGE_QC, 2014-2024 observation-only archive). Directly emphasizes
F01-F24 during lead sampling (2.0x density vs F25-F60) to sharpen short-to-medium
lead skill against HRRR/RAP while preserving full F01-F60 stability.

Auto-evaluates v3.4 alone and blended ensembles (v2a+v3.2+v3.4 and
v2a+v3.2+v3.3+v3.4) with 2025-dev-frozen weights on untouched 2026 ASOS + 128 USCRN.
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

import numpy as np
import torch

from . import train_plains_v32 as v32
from .accelerator import training_device
from .archive import ROOT, catalog
from .buoy_graft import BuoyGraftedPlainsNet
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .network import batch
from .observations import instant
from .records import History, coordinates, target_ids, training_surface, upper_history
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import build, components, event6, gauge_targets, parse_date, temperature_normals
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
V32_ROOT = ROOT / "training" / "priority_20261225" / "v32_plains_11yr_bf"
V33_ROOT = ROOT / "training" / "priority_20261225" / "v33_plains_11yr_bf"

MEMBER_SPECS_V34 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 34101, "lr": 9.0e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 34202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 34303, "lr": 8.0e-4},
)

# 2.0x lead sampling emphasis on F01..F24 vs F25..F60 (zero gradient-norm distortion).
_LEAD_WEIGHTS = np.array([2.0 if h <= 24 else 1.0 for h in range(1, HORIZON + 1)], dtype=np.float64)
_LEAD_PROBS = _LEAD_WEIGHTS / _LEAD_WEIGHTS.sum()


def _short_lead_sample(rng: np.random.Generator, batch_size: int, k: int = 8) -> np.ndarray:
    """Sample k distinct forecast hours per issue with 2x density on F01-F24."""
    leads = np.empty((batch_size, k), dtype=np.int64)
    choices = np.arange(1, HORIZON + 1, dtype=np.int64)
    for i in range(batch_size):
        leads[i] = np.sort(rng.choice(choices, size=k, replace=False, p=_LEAD_PROBS))
    return leads


def _blend_multi(parts: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """Variance- & precipitation-consistent weighted blend of core predictions."""
    total_w = sum(w for w, _ in parts)
    acc = None
    for w, part in parts:
        wn = w / total_w
        f = part.copy()
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
        acc = wn * f if acc is None else acc + wn * f
    acc[..., 9] = np.sqrt(np.maximum(0.0, acc[..., 9] - acc[..., 0] ** 2))
    acc[..., 11] /= np.maximum(1.0e-9, acc[..., 10])
    return constrain(acc)


def train_member_v34(spec: dict, steps: int = 20000, batch_size: int = 12, queries: int = 80, ema_decay: float = 0.9985) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    member = int(spec["member"])
    ckpt = OUT_ROOT / f"member-{member}.pt"
    if ckpt.is_file():
        LOG.info("Skipping existing v3.4 member-%d (%s)", member, ckpt)
        return ckpt

    device = training_device()
    rng = np.random.default_rng(int(spec["seed"]))
    torch.manual_seed(int(spec["seed"]))
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    prob = np.ones(len(q_all), dtype=np.float64) / len(q_all)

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
    model = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.15, bias_free=True)
    v32._init_nonzero_buoy_heads(model)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    lr = float(spec["lr"])
    LOG.info(
        "PlainsNet-v3.4 (short-lead 2x F01-24, bf) m%d init (params=%d, depth=%d, drop=%.3f, lr=%.5f, device=%s)",
        member, n_params, spec["depth"], spec["dropout"], lr, device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    check_every = 2000
    t0 = time.time()

    for step in range(1, steps + 1):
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
        loss = components(f, truth, a, prof, w6, bat.leads).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        v32._update_ema(ema, model, ema_decay if step > 600 else 0.96)

        if step == 1 or step % check_every == 0 or step == steps:
            v_raw = v32._validate(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            v_ema = v32._validate(ema, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 4),
                    "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                    "tag": tag, "temp_mae": cand_v["temp_mae"], "pressure_mae": cand_v["pressure_mae"],
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            LOG.info(
                "V34 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) T=%s P=%s (%.0fs)",
                member, step, steps, v_raw["loss"], v_ema["loss"], best_loss if cand_v["loss"] >= best_loss else cand_v["loss"],
                best_step if cand_v["loss"] >= best_loss else step, tag,
                cand_v["temp_mae"], cand_v["pressure_mae"], time.time() - t0,
            )
            if cand_v["loss"] < best_loss:
                best_loss, best_step, best_tag = cand_v["loss"], step, tag
                v32.save_v32_checkpoint(cand_net, ckpt, {
                    **spec,
                    "params": n_params,
                    "bias_free": True,
                    "lead_emphasis": "2x_F01_F24",
                    "step": step,
                    "tag": tag,
                    "val_loss": best_loss,
                    "start": int(start_h),
                    "split": int(split_h),
                    "end": int(end_h),
                })
    return ckpt


def _predict_group(models: list, hist: History, buoy_obs, buoy_first, issues: np.ndarray, q_all: np.ndarray, device: torch.device) -> np.ndarray:
    qt = torch.from_numpy(q_all).to(device)
    out = np.empty((len(issues), len(EVAL_LEADS), len(q_all), 18), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(issues), 12):
            sl = slice(i, min(i + 12, len(issues)))
            h = issues[sl]
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            preds = [m(bat, bseq, qt)[0].cpu().numpy() for m in models]
            out[sl] = _combine_ensemble(preds)
    return out


def verify_2026() -> Path:
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])

    n34 = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    m34 = [v32.load_v32_checkpoint(OUT_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    n32 = np.load(V32_ROOT / "normals.npy", allow_pickle=False)
    m32 = [v32.load_v32_checkpoint(V32_ROOT / f"member-{k}.pt", n32, coords, radios, device)[0] for k in (1, 2, 3)]
    has_v33 = (V33_ROOT / "member-4.pt").is_file()
    m33 = [v32.load_v32_checkpoint(V33_ROOT / f"member-{k}.pt", np.load(V33_ROOT / "normals.npy", allow_pickle=False), coords, radios, device)[0] for k in (4, 5, 6)] if has_v33 else []
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    p_v2a = np.empty((len(issues), len(EVAL_LEADS), len(q_all), 18), dtype=np.float32)
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        win = hist.inputs(issues[sl])
        p_v2a[sl] = v2a.predict(win, EVAL_LEADS)[0]

    p_v32 = _predict_group(m32, hist, buoy_obs, buoy_first, issues, q_all, device)
    p_v34 = _predict_group(m34, hist, buoy_obs, buoy_first, issues, q_all, device)
    p_v33 = _predict_group(m33, hist, buoy_obs, buoy_first, issues, q_all, device) if has_v33 else None

    p_core6 = _blend_multi([(1.0, p_v2a), (1.0, p_v32)])
    ens_v2a_32_34 = _blend_multi([(1.0, p_v2a), (1.0, p_v32), (1.0, p_v34)])
    ens_all = _blend_multi([(1.0, p_v2a), (1.0, p_v32), (1.0, p_v33), (1.0, p_v34)]) if p_v33 is not None else ens_v2a_32_34

    variants = {
        "v2a": p_v2a,
        "v32": p_v32,
        "v34": p_v34,
        "core6": p_core6,
        "ens_v2a_32_34": ens_v2a_32_34,
        "ens_12": ens_all,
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

    for i in range(0, n_i, 12):
        sl = slice(i, min(i + 12, n_i))
        h = issues[sl]
        truth_asos, _ = hist.labels(h, EVAL_LEADS, q_all)
        for li in range(n_l):
            for name, col in FIELDS_MAP:
                y = truth_asos[:, li, :, col]
                ok = np.isfinite(y)
                asos_cnt[name][sl, li] = ok.sum(axis=1)
                if ok.any():
                    y0 = np.nan_to_num(y)
                    for vn, arr in variants.items():
                        asos_err[vn][name][sl, li] = (np.abs(arr[sl, li, :, col] - y0) * ok).sum(axis=1)

        y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start]
        tg = y_u[:, :, :, 0]
        ok_u = np.isfinite(tg)
        uscrn_cnt[sl] = ok_u.sum(axis=2)
        if ok_u.any():
            tg0 = np.nan_to_num(tg)
            for vn, arr in variants.items():
                up = _proj_uscrn(arr[sl], h)
                uscrn_err[vn][sl] = (np.abs(up[:, :, :, 0] - tg0) * ok_u).sum(axis=2)

    def _summarize(l_idx: list[int]) -> dict:
        a_out: dict = {}
        for name in field_names:
            c = asos_cnt[name][:, l_idx].sum(axis=1)
            tot = max(1, int(c.sum()))
            row = {vn: round(float(asos_err[vn][name][:, l_idx].sum() / tot), 5) for vn in variants}
            for cand, ref in (
                ("ens_v2a_32_34", "v2a"),
                ("ens_12", "v2a"),
                ("ens_v2a_32_34", "core6"),
                ("ens_12", "core6"),
            ):
                diff = (asos_err[cand][name][:, l_idx] - asos_err[ref][name][:, l_idx]).sum(axis=1)
                lo, hi = _bootstrap_mae_diff(diff, c, weeks)
                row[f"ci95_{cand}_minus_{ref}"] = [round(lo, 5), round(hi, 5)]
            a_out[name] = row
        cu = uscrn_cnt[:, l_idx].sum(axis=1)
        totu = max(1, int(cu.sum()))
        u_out = {vn: round(float(uscrn_err[vn][:, l_idx].sum() / totu), 5) for vn in variants}
        for cand, ref in (
            ("ens_v2a_32_34", "v2a"),
            ("ens_12", "v2a"),
            ("ens_v2a_32_34", "core6"),
            ("ens_12", "core6"),
        ):
            diff = (uscrn_err[cand][:, l_idx] - uscrn_err[ref][:, l_idx]).sum(axis=1)
            lo, hi = _bootstrap_mae_diff(diff, cu, weeks)
            u_out[f"ci95_{cand}_minus_{ref}"] = [round(lo, 5), round(hi, 5)]
        return {"asos": a_out, "uscrn_temp_f": u_out}

    short_idx = [li for li, h in enumerate(EVAL_LEADS.tolist()) if int(h) <= 24]
    all_idx = list(range(n_l))
    results: dict = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "starts": int(len(issues)),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(len(uscrn_sites)),
        "has_v33": has_v33,
        "overall_F01_F60": _summarize(all_idx),
        "short_F01_F24": _summarize(short_idx),
        "asos": {},
        "uscrn": {},
    }
    for li, h in enumerate(EVAL_LEADS.tolist()):
        s = _summarize([li])
        results["asos"][str(h)] = s["asos"]
        results["uscrn"][str(h)] = s["uscrn_temp_f"]

    out_path = OUT_ROOT / "verification_2026.json"
    out_path.write_text(json.dumps(results, indent=2, allow_nan=False))
    LOG.info("Saved PlainsNet-v3.4 2026 verification -> %s", out_path)
    LOG.info("OVERALL F01-F60 ASOS: %s", json.dumps(results["overall_F01_F60"]["asos"]))
    LOG.info("OVERALL F01-F60 USCRN: %s", json.dumps(results["overall_F01_F60"]["uscrn_temp_f"]))
    LOG.info("SHORT   F01-F24 ASOS: %s", json.dumps(results["short_F01_F24"]["asos"]))
    LOG.info("SHORT   F01-F24 USCRN: %s", json.dumps(results["short_F01_F24"]["uscrn_temp_f"]))
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("train", "verify", "all"))
    ap.add_argument("--steps", type=int, default=20000)
    args = ap.parse_args()
    if args.cmd in ("train", "all"):
        for spec in MEMBER_SPECS_V34:
            train_member_v34(spec, steps=args.steps)
    if args.cmd in ("verify", "all"):
        verify_2026()


if __name__ == "__main__":
    main()
