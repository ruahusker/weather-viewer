"""Train, calibrate, freeze, and independently verify SynopticPlainsNet vs v2a.

Strict chronology:
  - Train       : 2017-01-01 to 2025-01-01 (with NDBC buoys 2020-2024; NaN pre-2020)
  - Development : 2025-01-01 to 2026-01-01 (checkpoint selection & linear calibration)
  - Frozen gate : selection.json with SHA-256 digests of weights, calibration & code
  - Test (2026) : 1) Exact same 288 starts (1,080 ASOS) as fart-conus-v2a,
                     PLUS buoy-ablation check (buoys active vs buoys masked to NaN).
                  2) Independent NOAA USCRN stations (130+ cached rural sites).

No HRRR, NWP, or USCRN observations ever enter training, calibration, or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import buoys
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .coverage import HORIZON
from .forecast import constrain
from .interpolation import Analysis
from .observations import instant
from .records import History, coordinates, target_ids, temperature_normals
from .synoptic_net import (
    HUB_DIM,
    SynopticBatch,
    SynopticPlainsNet,
    extract_buoy_windows,
    load_checkpoint,
    make_synoptic_batch,
    save_checkpoint,
)
from .training import VALID_LEADS, components, event6, lead_sample, parse_date
from .verification import station_pixels

LOG = logging.getLogger(__name__)
DEFAULT_OUT = ROOT / "training" / "priority_20261225" / "p2_synoptic"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
BLEND_DIR = ROOT / "training" / "blend"
EVAL_LEADS = np.array([1, 6, 12, 24, 36, 48, 60], dtype=np.int64)
FIELDS_MAP = (("temp_f", 0), ("dew_f", 1), ("wind_mph", 4), ("pressure_hpa", 6))

MEMBER_SPECS = (
    # (member_id, seed, lr, dropout, spatial_drop)
    (1, 41234, 4.5e-4, 0.08, 0.15),
    (2, 52345, 4.0e-4, 0.11, 0.20),
    (3, 63456, 5.0e-4, 0.06, 0.10),
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_buoy_range(start_year: int, end_year: int) -> tuple[np.ndarray, int]:
    parts = []
    first = None
    for yr in range(start_year, end_year + 1):
        p = buoys.FOLDER / f"{yr}.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            obs = z["observations"].astype(np.float32)
            f0 = int(z["first"])
        if first is None:
            first = f0
        parts.append((f0, obs))
    if not parts:
        raise RuntimeError("No NDBC buoy archives found")
    end_h = max(f0 + len(o) for f0, o in parts)
    buf = np.full((end_h - first, buoys.SITES, buoys.CHANNELS), np.nan, dtype=np.float32)
    for f0, o in parts:
        buf[f0 - first : f0 - first + len(o)] = o
    return buf, first


def _to_device(b: SynopticBatch, device: torch.device) -> SynopticBatch:
    return SynopticBatch(*(t.to(device) for t in b))


@torch.inference_mode()
def _validate(
    net: SynopticPlainsNet,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    hours: np.ndarray,
    q: np.ndarray,
    device: torch.device,
    *,
    mask_buoys: bool = False,
) -> dict:
    net.eval()
    qt = torch.from_numpy(q).to(device)
    losses = []
    t_errs = np.zeros(len(VALID_LEADS), dtype=np.float64)
    t_cnts = np.zeros(len(VALID_LEADS), dtype=np.int64)
    p_errs = np.zeros(len(VALID_LEADS), dtype=np.float64)
    p_cnts = np.zeros(len(VALID_LEADS), dtype=np.int64)
    w_errs = np.zeros(len(VALID_LEADS), dtype=np.float64)
    w_cnts = np.zeros(len(VALID_LEADS), dtype=np.int64)

    for i in range(0, len(hours), 16):
        h = hours[i : i + 16]
        win = hist.inputs(h)
        bseq = extract_buoy_windows(buoy_obs, buoy_first, h)
        if mask_buoys:
            bseq[:] = np.nan
        batch = _to_device(make_synoptic_batch(win, bseq, VALID_LEADS), device)
        f, a = net(batch, qt)
        truth_np, prof_np = hist.labels(h, VALID_LEADS, q)
        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(event6(hist, h, VALID_LEADS[None, :], q)).to(device)
        comp = components(f, truth, a, prof, w6, batch.leads)
        losses.append(float(comp.sum()) * len(h))

        fn = f.cpu().numpy()
        tn = truth.cpu().numpy()
        for li in range(len(VALID_LEADS)):
            for idx, (es, cs) in ((0, (t_errs, t_cnts)), (4, (w_errs, w_cnts)), (6, (p_errs, p_cnts))):
                ok = np.isfinite(tn[:, li, :, idx])
                if ok.any():
                    es[li] += float(np.abs(fn[:, li, :, idx][ok] - tn[:, li, :, idx][ok]).sum())
                    cs[li] += int(ok.sum())

    return {
        "loss": sum(losses) / max(1, len(hours)),
        "temp_mae": [round(float(e / max(1, c)), 4) for e, c in zip(t_errs, t_cnts)],
        "wind_mae": [round(float(e / max(1, c)), 4) for e, c in zip(w_errs, w_cnts)],
        "pressure_mae": [round(float(e / max(1, c)), 4) for e, c in zip(p_errs, p_cnts)],
    }


def train_member(
    out_dir: Path,
    member: int,
    seed: int,
    hub_dim: int,
    depth: int,
    steps: int,
    lr: float,
    dropout: float,
    spatial_drop: float,
    batch_size: int = 8,
    queries: int = 64,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    start_h = parse_date("2017-01-01")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    LOG.info("Opening 2017-2025 History for member %d (steps=%d, split=2025-01-01)...", member, steps)
    hist = History.load(start_h, end_h - 1)
    buoy_obs, buoy_first = _load_buoy_range(2020, 2025)
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])

    # Fit climatological normals strictly inside the training split (2017-2024).
    normals = temperature_normals(hist.surface[: split_h - start_h], start_h, coords)
    net = SynopticPlainsNet(
        coords, radios, normals, depth=depth, hub_dim=hub_dim, dropout=dropout, spatial_drop=spatial_drop
    ).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    LOG.info(
        "SynopticPlainsNet m%d params=%d hub_dim=%d depth=%d lr=%.1e dropout=%.2f spatial_drop=%.2f",
        member, n_params, hub_dim, depth, lr, dropout, spatial_drop,
    )

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    train_pool = np.arange(start_h + 72, split_h - HORIZON - 24)
    val_hours = np.linspace(split_h + 48, end_h - HORIZON - 24, 192, dtype=np.int64)

    ckpt = out_dir / f"member-{member}.pt"
    log_path = out_dir / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(250, steps // 16)
    t0 = time.time()

    last_step_s = 0.0
    for step in range(1, steps + 1):
        thermal_backoff(last_step_s)
        t_step = time.time()
        # Slightly oversample 2020-2024 so buoy cross-attention sees rich active buoy batches.
        if rng.random() < 0.65:
            h_buoy_start = max(int(train_pool[0]), parse_date("2020-01-05"))
            h = rng.integers(h_buoy_start, int(train_pool[-1]) + 1, size=batch_size)
        else:
            h = rng.choice(train_pool, size=batch_size, replace=False)
        q = rng.choice(q_all, size=queries, replace=False)
        leads = lead_sample(rng, batch_size)
        win = hist.inputs(h)
        bseq = extract_buoy_windows(buoy_obs, buoy_first, h)
        batch = _to_device(make_synoptic_batch(win, bseq, leads), device)
        qt = torch.from_numpy(q).to(device)
        truth_np, prof_np = hist.labels(h, leads, q)
        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(event6(hist, h, leads, q)).to(device)

        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.08 + 0.46 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        net.train()
        opt.zero_grad(set_to_none=True)
        f, a = net(batch, qt)
        loss = components(f, truth, a, prof, w6, batch.leads).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5, error_if_nonfinite=True)
        opt.step()
        last_step_s = time.time() - t_step

        if step == 1 or step % check_every == 0 or step == steps:
            val = _validate(net, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            elapsed = time.time() - t0
            rec = {
                "member": member,
                "step": step,
                "steps": steps,
                "train_loss": round(float(loss), 4),
                "val_loss": round(val["loss"], 4),
                "temp_mae": val["temp_mae"],
                "pressure_mae": val["pressure_mae"],
                "elapsed_s": round(elapsed, 1),
            }
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if val["loss"] < best_loss:
                best_loss, best_step = val["loss"], step
                save_checkpoint(
                    net,
                    ckpt,
                    {
                        "member": member,
                        "seed": seed,
                        "hub_dim": hub_dim,
                        "depth": depth,
                        "dropout": dropout,
                        "spatial_drop": spatial_drop,
                        "params": n_params,
                        "best_step": best_step,
                        "steps": steps,
                        "best_val_loss": best_loss,
                        "val_temp_mae": val["temp_mae"],
                        "train_start": int(start_h),
                        "split": int(split_h),
                        "end": int(end_h),
                        "device": str(device),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    },
                )
            LOG.info(
                "synoptic m%d %d/%d train=%.3f val=%.3f best=%.3f@%d T1/T24/T48=%.2f/%.2f/%.2f (%.1fs)",
                member, step, steps, float(loss), val["loss"], best_loss, best_step,
                val["temp_mae"][0], val["temp_mae"][5], val["temp_mae"][9], elapsed,
            )
    return ckpt


def _fit_2025_linear_calibration(out_dir: Path, n_members: int) -> Path:
    """Fit bounded per-lead linear bias/scale correction strictly on 2025 ASOS dev."""
    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    syn_models = [
        load_checkpoint(out_dir / f"member-{i}.pt", coords, radios, device)[0]
        for i in range(1, n_members + 1)
    ]
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    cal_hours = np.linspace(split_h + 72, end_h - HORIZON - 24, 240, dtype=np.int64)
    hist = History.load(int(cal_hours.min()) - 72, int(cal_hours.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2024, 2025)

    # Accumulate sufficient statistics for OLS y ≈ a * x + b per (lead, field).
    n_l = len(EVAL_LEADS)
    n_f = len(FIELDS_MAP)
    sx = np.zeros((n_l, n_f), dtype=np.float64)
    sy = np.zeros((n_l, n_f), dtype=np.float64)
    sxx = np.zeros((n_l, n_f), dtype=np.float64)
    sxy = np.zeros((n_l, n_f), dtype=np.float64)
    cnt = np.zeros((n_l, n_f), dtype=np.int64)

    with torch.inference_mode():
        for i in range(0, len(cal_hours), 8):
            h = cal_hours[i : i + 8]
            win = hist.inputs(h)
            bseq = extract_buoy_windows(buoy_obs, buoy_first, h)
            batch = _to_device(make_synoptic_batch(win, bseq, EVAL_LEADS), device)
            pred = constrain(sum(m(batch, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models))
            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            for li in range(n_l):
                for fi, (_, col) in enumerate(FIELDS_MAP):
                    p = pred[:, li, :, col].astype(np.float64)
                    y = truth[:, li, :, col].astype(np.float64)
                    ok = np.isfinite(p) & np.isfinite(y)
                    if ok.any():
                        pv, yv = p[ok], y[ok]
                        sx[li, fi] += pv.sum()
                        sy[li, fi] += yv.sum()
                        sxx[li, fi] += (pv * pv).sum()
                        sxy[li, fi] += (pv * yv).sum()
                        cnt[li, fi] += len(pv)

    params: dict[str, dict[str, dict[str, float]]] = {}
    for li, lead in enumerate(EVAL_LEADS):
        row = {}
        for fi, (fname, _) in enumerate(FIELDS_MAP):
            n = max(1, int(cnt[li, fi]))
            mx, my = sx[li, fi] / n, sy[li, fi] / n
            vx = sxx[li, fi] / n - mx * mx
            cxy = sxy[li, fi] / n - mx * my
            # Mildly shrink slope toward 1.0 and clamp to keep extrapolation safe.
            slope = float(np.clip(cxy / max(vx, 1.0e-6), 0.90, 1.10))
            intercept = float(my - slope * mx)
            row[fname] = {"slope": round(slope, 6), "intercept": round(intercept, 6), "n": int(cnt[li, fi])}
        params[str(int(lead))] = row

    cal_path = out_dir / "calibration_2025.json"
    cal_path.write_text(json.dumps({
        "created_utc": datetime.now(UTC).isoformat(),
        "period": "2025-01-01..2026-01-01",
        "starts": int(len(cal_hours)),
        "leads": [int(x) for x in EVAL_LEADS],
        "params": params,
    }, indent=2))
    LOG.info("Fitted 2025 linear calibration across %d starts -> %s", len(cal_hours), cal_path)
    return cal_path


def _apply_cal(pred: np.ndarray, cal_params: dict, eval_leads: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for li, lead in enumerate(eval_leads):
        row = cal_params[str(int(lead))]
        for fname, col in FIELDS_MAP:
            c = row[fname]
            out[:, li, :, col] = out[:, li, :, col] * c["slope"] + c["intercept"]
    return constrain(out)


def freeze_selection(out_dir: Path, n_members: int) -> Path:
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    files = {}
    metas = []
    for i in range(1, n_members + 1):
        cp = out_dir / f"member-{i}.pt"
        _, m = load_checkpoint(cp, coords, radios, "cpu")
        assert m["split"] <= parse_date("2025-01-01")
        files[cp.name] = _sha(cp)
        metas.append(m)

    cal_path = _fit_2025_linear_calibration(out_dir, n_members)
    files[cal_path.name] = _sha(cal_path)

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SynopticPlainsNet-v1",
        "n_members": n_members,
        "files": files,
        "source_sha256": {
            "synoptic_net.py": _sha(Path(__file__).with_name("synoptic_net.py")),
            "train_synoptic.py": _sha(Path(__file__)),
        },
        "members": metas,
        "chronology": "train=2017-2024 (buoys 2020-2024), dev+linear-cal=2025, test=2026 ASOS+USCRN (untouched at freeze)",
    }
    sel_path = out_dir / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN %d-member selection.json SHA-256: %s", n_members, _sha(sel_path))
    return sel_path


def _bootstrap_mae_diff(diff_by_issue: np.ndarray, cnt_by_issue: np.ndarray, weeks: np.ndarray, n_boot: int = 1200) -> list[float]:
    uniq = np.unique(weeks)
    wd = np.array([diff_by_issue[weeks == w].sum() for w in uniq], dtype=np.float64)
    wc = np.array([cnt_by_issue[weeks == w].sum() for w in uniq], dtype=np.float64)
    rng = np.random.default_rng(20261225)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(uniq), size=len(uniq))
        vals.append(float(wd[idx].sum() / max(1.0, wc[idx].sum())))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def _verify_uscrn_2026(
    syn_models: list[SynopticPlainsNet],
    v2a,
    cal_params: dict,
    issues: np.ndarray,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    q_all: np.ndarray,
    device: torch.device,
) -> dict:
    """Evaluate 2026 forecasts at independent cached NOAA USCRN stations."""
    from .verify_reference import reference

    t_start = int(issues.min())
    t_end = int(issues.max()) + int(EVAL_LEADS.max()) + 1
    try:
        uscrn_sites, uscrn_obs = reference(t_start, t_end)
    except Exception as exc:
        LOG.warning("USCRN verification unavailable: %s", exc)
        return {"error": str(exc)}

    grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    # Use the station-pixel projection from q_all (1,080 ASOS) onto USCRN locations.
    qt = torch.from_numpy(q_all).to(device)
    n_i, n_l, n_s = len(issues), len(EVAL_LEADS), len(uscrn_sites)
    keys = ("temp_f", "pop_brier")

    def _blank() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {k: (np.zeros((n_i, n_l), dtype=np.float64), np.zeros((n_i, n_l), dtype=np.int64)) for k in keys}

    s_raw, s_cal, s_nb, s_v2a = _blank(), _blank(), _blank(), _blank()

    def _interp_to_uscrn(pred_q: np.ndarray, t_batch: np.ndarray) -> np.ndarray:
        # Place predictions for q_all into full catalog grid, then interpolate via Analysis.
        full = np.zeros((pred_q.shape[0], pred_q.shape[1], len(v2a.ids), pred_q.shape[3]), dtype=np.float32)
        # Note: v2a.ids corresponds to target_ids(surface). Verify length match.
        full[:, :, np.arange(len(v2a.ids))[: pred_q.shape[2]]] = pred_q
        valid = (t_batch[:, None] + EVAL_LEADS).ravel()
        px = grid.surface(full.reshape(-1, len(v2a.ids), full.shape[-1]), valid, terrain)
        return constrain(px.reshape(len(t_batch), n_l, n_s, -1))

    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = extract_buoy_windows(buoy_obs, buoy_first, h)
            b_off = np.full_like(b_on, np.nan)

            bat_on = _to_device(make_synoptic_batch(win, b_on, EVAL_LEADS), device)
            bat_off = _to_device(make_synoptic_batch(win, b_off, EVAL_LEADS), device)
            p_raw = constrain(sum(m(bat_on, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models))
            p_nb = constrain(sum(m(bat_off, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models))
            p_cal = _apply_cal(p_raw, cal_params, EVAL_LEADS)
            p_ref, _ = v2a.predict(win, EVAL_LEADS)

            # Check shapes match v2a.ids ordering before interpolating.
            if p_raw.shape[2] == len(v2a.ids) and np.array_equal(q_all, v2a.ids):
                u_raw = _interp_to_uscrn(p_raw, h)
                u_cal = _interp_to_uscrn(p_cal, h)
                u_nb = _interp_to_uscrn(p_nb, h)
                u_ref = _interp_to_uscrn(p_ref, h)
            else:
                # Explicit map from q_all to v2a.ids positions.
                pos = np.searchsorted(v2a.ids, q_all)
                def _proj(arr: np.ndarray) -> np.ndarray:
                    buf = np.zeros((arr.shape[0], arr.shape[1], len(v2a.ids), arr.shape[3]), dtype=np.float32)
                    buf[:, :, pos] = arr
                    valid = (h[:, None] + EVAL_LEADS).ravel()
                    px = grid.surface(buf.reshape(-1, len(v2a.ids), buf.shape[-1]), valid, terrain)
                    return constrain(px.reshape(len(h), n_l, n_s, -1))
                u_raw, u_cal, u_nb, u_ref = _proj(p_raw), _proj(p_cal), _proj(p_nb), _proj(p_ref)

            valid_t = h[:, None] + EVAL_LEADS - t_start
            y_obs = uscrn_obs[valid_t]  # (B, L, n_s, 2): [temp_f, rain_in]
            for store, u in ((s_raw, u_raw), (s_cal, u_cal), (s_nb, u_nb), (s_v2a, u_ref)):
                for li in range(n_l):
                    t_gt = y_obs[:, li, :, 0]
                    ok_t = np.isfinite(t_gt)
                    if ok_t.any():
                        err = np.abs(u[:, li, :, 0] - np.nan_to_num(t_gt)) * ok_t
                        store["temp_f"][0][sl, li] = err.sum(axis=-1)
                        store["temp_f"][1][sl, li] = ok_t.sum(axis=-1)
                    r_gt = y_obs[:, li, :, 1]
                    ok_r = np.isfinite(r_gt)
                    if ok_r.any():
                        yb = (np.nan_to_num(r_gt) >= 0.01).astype(np.float32)
                        br = (u[:, li, :, 10] - yb) ** 2 * ok_r
                        store["pop_brier"][0][sl, li] = br.sum(axis=-1)
                        store["pop_brier"][1][sl, li] = ok_r.sum(axis=-1)

    weeks = issues // 168
    by_lead = {}
    for li, lead in enumerate(EVAL_LEADS):
        row = {}
        for k in keys:
            er, cr = s_raw[k][0][:, li], s_raw[k][1][:, li]
            ec, cc = s_cal[k][0][:, li], s_cal[k][1][:, li]
            en, cn = s_nb[k][0][:, li], s_nb[k][1][:, li]
            ev, cv = s_v2a[k][0][:, li], s_v2a[k][1][:, li]
            row[k] = {
                "pairs": int(cr.sum()),
                "synoptic_raw": round(float(er.sum() / max(1, cr.sum())), 5),
                "synoptic_cal": round(float(ec.sum() / max(1, cc.sum())), 5),
                "synoptic_no_buoys": round(float(en.sum() / max(1, cn.sum())), 5),
                "v2a_core": round(float(ev.sum() / max(1, cv.sum())), 5),
                "ci95_cal_minus_v2a": _bootstrap_mae_diff(ec - ev, cc, weeks),
                "ci95_buoy_effect": _bootstrap_mae_diff(er - en, cr, weeks),
            }
        by_lead[str(int(lead))] = row

    LOG.info("USCRN 2026 verification complete (%d stations, %d starts)", n_s, n_i)
    for lead in ("1", "12", "24", "48", "60"):
        r = by_lead[lead]["temp_f"]
        LOG.info(
            "  USCRN F%02d T: raw=%.3f cal=%.3f nobuoy=%.3f v2a=%.3f (d=%.3f %s)",
            int(lead), r["synoptic_raw"], r["synoptic_cal"], r["synoptic_no_buoys"],
            r["v2a_core"], r["synoptic_cal"] - r["v2a_core"], r["ci95_cal_minus_v2a"],
        )
    return {
        "stations": n_s,
        "starts": n_i,
        "weeks": int(len(np.unique(weeks))),
        "note": "Independent NOAA USCRN stations (never seen in training, calibration, or selection).",
        "by_lead": by_lead,
    }


def verify_2026(out_dir: Path) -> Path:
    sel_path = out_dir / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, expected in receipt["files"].items():
        assert _sha(out_dir / fn) == expected, f"Frozen artifact changed: {fn}"
    n_members = int(receipt.get("n_members", 2))
    cal_params = json.loads((out_dir / "calibration_2025.json").read_text())["params"] if (out_dir / "calibration_2025.json").is_file() else None

    from .forecast import Forecaster

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    syn_models = [load_checkpoint(out_dir / f"member-{i}.pt", coords, radios, device)[0] for i in range(1, n_members + 1)]
    v2a = Forecaster([RELEASE_V2A / f"member-{i}.pt" for i in (1, 2, 3)])

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    start_h = int(issues.min()) - 72
    end_h = int(issues.max()) + HORIZON + 24
    hist = History.load(start_h, end_h - 1)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    n_i, n_l = len(issues), len(EVAL_LEADS)
    names = [k for k, _ in FIELDS_MAP] + ["pop_brier"]

    def _blank() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {k: (np.zeros((n_i, n_l), dtype=np.float64), np.zeros((n_i, n_l), dtype=np.int64)) for k in names}

    s_syn, s_cal, s_nobuoy, s_v2a = _blank(), _blank(), _blank(), _blank()
    t0 = time.time()

    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = extract_buoy_windows(buoy_obs, buoy_first, h)
            b_off = np.full_like(b_on, np.nan)
            truth, _ = hist.labels(h, EVAL_LEADS, q_all)

            bat_on = _to_device(make_synoptic_batch(win, b_on, EVAL_LEADS), device)
            bat_off = _to_device(make_synoptic_batch(win, b_off, EVAL_LEADS), device)
            p_on = constrain(sum(m(bat_on, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models))
            p_off = constrain(sum(m(bat_off, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models))
            p_cal = _apply_cal(p_on, cal_params, EVAL_LEADS) if cal_params is not None else p_on
            p_ref, _ = v2a.predict(win, EVAL_LEADS)

            for store, pred in ((s_syn, p_on), (s_cal, p_cal), (s_nobuoy, p_off), (s_v2a, p_ref)):
                for li in range(n_l):
                    for k, col in FIELDS_MAP:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            err = np.abs(pred[:, li, :, col] - np.nan_to_num(truth[:, li, :, col])) * ok
                            store[k][0][sl, li] = err.sum(axis=-1)
                            store[k][1][sl, li] = ok.sum(axis=-1)
                    r = truth[:, li, :, 8]
                    okr = np.isfinite(r)
                    if okr.any():
                        ybin = (np.nan_to_num(r) >= 0.01).astype(np.float32)
                        brier = (pred[:, li, :, 10] - ybin) ** 2 * okr
                        store["pop_brier"][0][sl, li] = brier.sum(axis=-1)
                        store["pop_brier"][1][sl, li] = okr.sum(axis=-1)
            if (i // 8) % 10 == 0:
                LOG.info("ASOS verified %d/%d 2026 starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weeks = issues // 168
    by_lead = {}
    for li, lead in enumerate(EVAL_LEADS):
        row = {}
        for k in names:
            es, cs = s_syn[k][0][:, li], s_syn[k][1][:, li]
            ec, cc = s_cal[k][0][:, li], s_cal[k][1][:, li]
            en, cn = s_nobuoy[k][0][:, li], s_nobuoy[k][1][:, li]
            er, cr = s_v2a[k][0][:, li], s_v2a[k][1][:, li]
            row[k] = {
                "pairs": int(cs.sum()),
                "synoptic": round(float(es.sum() / max(1, cs.sum())), 5),
                "synoptic_cal": round(float(ec.sum() / max(1, cc.sum())), 5),
                "synoptic_no_buoys": round(float(en.sum() / max(1, cn.sum())), 5),
                "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                "ci95_syn_minus_v2a": _bootstrap_mae_diff(es - er, cs, weeks),
                "ci95_cal_minus_v2a": _bootstrap_mae_diff(ec - er, cc, weeks),
                "ci95_buoy_effect": _bootstrap_mae_diff(es - en, cs, weeks),
            }
        by_lead[str(int(lead))] = row

    uscrn_report = {}
    if cal_params is not None:
        uscrn_report = _verify_uscrn_2026(syn_models, v2a, cal_params, issues, hist, buoy_obs, buoy_first, q_all, device)

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "n_members": n_members,
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "first_issue": instant(int(issues.min())).isoformat(),
        "last_issue": instant(int(issues.max())).isoformat(),
        "note": "Identical 288 2026 starts; ASOS (1,080 stations) + independent USCRN (130+ stations). Both raw and 2025-linear-calibrated scores reported vs uncalibrated v2a core.",
        "by_lead": by_lead,
        "uscrn": uscrn_report,
    }
    out = out_dir / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    for lead in ("1", "6", "12", "24", "36", "48", "60"):
        r = by_lead[lead]["temp_f"]
        p = by_lead[lead]["pressure_hpa"]
        LOG.info(
            "ASOS F%02d T: raw=%.3f cal=%.3f nobuoy=%.3f v2a=%.3f (d=%.3f %s) | P: raw=%.3f cal=%.3f v2a=%.3f",
            int(lead), r["synoptic"], r["synoptic_cal"], r["synoptic_no_buoys"], r["v2a_core"],
            r["synoptic_cal"] - r["v2a_core"], r["ci95_cal_minus_v2a"],
            p["synoptic"], p["synoptic_cal"], p["v2a_core"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--members", type=int, choices=(1, 2, 3), default=2)
    p_train.add_argument("--steps", type=int, default=4200)
    p_train.add_argument("--batch", type=int, default=8)
    p_train.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p_fr = sub.add_parser("freeze")
    p_fr.add_argument("--members", type=int, choices=(1, 2, 3), default=2)
    p_fr.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p_ve = sub.add_parser("verify")
    p_ve.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.cmd == "train":
        for m_id, seed, lr, drop, sdrop in MEMBER_SPECS[: args.members]:
            train_member(args.out, m_id, seed, HUB_DIM, 4, args.steps, lr, drop, sdrop, args.batch)
    elif args.cmd == "freeze":
        freeze_selection(args.out, args.members)
    elif args.cmd == "verify":
        verify_2026(args.out)


if __name__ == "__main__":
    main()
