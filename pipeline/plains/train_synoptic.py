"""Train, freeze, and independently verify SynopticPlainsNet vs frozen fart-conus-v2a.

Strict chronology:
  - Train       : 2017-01-01 to 2025-01-01 (with NDBC buoys 2020-2024; NaN pre-2020)
  - Development : 2025-01-01 to 2026-01-01 (checkpoint selection)
  - Frozen gate : selection.json with SHA-256 digests of weights & source code
  - Test (2026) : exact same 288 starts (2026-01-03..2026-12-15, stride 29) as
                  fart-conus-v2a (core_loss.npz), PLUS buoy-ablation check
                  (buoys active vs buoys masked to NaN).

No HRRR, NWP, or USCRN observations enter training or selection.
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
from .observations import hour, instant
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

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p2_synoptic"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
BLEND_DIR = ROOT / "training" / "blend"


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
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    start_h = parse_date("2017-01-01")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    LOG.info("Opening 2017-2025 History for member %d (split=2025-01-01)...", member)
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
    LOG.info("SynopticPlainsNet m%d params=%d hub_dim=%d depth=%d spatial_drop=%.2f", member, n_params, hub_dim, depth, spatial_drop)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    # Chronological train/dev issue hours (with safety margins for lags & horizon).
    train_pool = np.arange(start_h + 72, split_h - HORIZON - 24)
    val_hours = np.linspace(split_h + 48, end_h - HORIZON - 24, 192, dtype=np.int64)

    ckpt = OUT_ROOT / f"member-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(200, steps // 12)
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


def freeze_selection() -> Path:
    c1, c2 = OUT_ROOT / "member-1.pt", OUT_ROOT / "member-2.pt"
    sites = catalog()
    _, m1 = load_checkpoint(c1, coordinates(sites["surface"]), coordinates(sites["balloons"]), "cpu")
    _, m2 = load_checkpoint(c2, coordinates(sites["surface"]), coordinates(sites["balloons"]), "cpu")
    assert m1["split"] <= parse_date("2025-01-01")
    assert m2["split"] <= parse_date("2025-01-01")
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SynopticPlainsNet-v1",
        "files": {"member-1.pt": _sha(c1), "member-2.pt": _sha(c2)},
        "source_sha256": {
            "synoptic_net.py": _sha(Path(__file__).with_name("synoptic_net.py")),
            "train_synoptic.py": _sha(Path(__file__)),
        },
        "members": [m1, m2],
        "chronology": "train=2017-2024 (buoys 2020-2024), dev=2025, test=2026 (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN selection.json SHA-256: %s", _sha(sel_path))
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


def verify_2026() -> Path:
    """Head-to-head 2026 evaluation on exact 288 starts vs frozen fart-conus-v2a."""
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, expected in receipt["files"].items():
        assert _sha(OUT_ROOT / fn) == expected, f"Frozen artifact changed: {fn}"

    from .forecast import Forecaster

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    syn_models = [load_checkpoint(OUT_ROOT / f"member-{i}.pt", coords, radios, device)[0] for i in (1, 2)]
    v2a_paths = [RELEASE_V2A / f"member-{i}.pt" for i in (1, 2, 3)]
    v2a = Forecaster(v2a_paths)
    # Move v2a networks to CPU (exact reference path).
    eval_leads = np.array([1, 6, 12, 24, 36, 48, 60], dtype=np.int64)

    # Exact 288 starts from fart-conus-v2a core_loss.npz!
    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    start_h = int(issues.min()) - 72
    end_h = int(issues.max()) + HORIZON + 24
    hist = History.load(start_h, end_h - 1)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    # Track per-issue sums for weekly block bootstrap.
    n_i, n_l = len(issues), len(eval_leads)
    fields_map = (("temp_f", 0), ("dew_f", 1), ("wind_mph", 4), ("pressure_hpa", 6))
    names = [k for k, _ in fields_map] + ["pop_brier"]

    def _blank() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {k: (np.zeros((n_i, n_l), dtype=np.float64), np.zeros((n_i, n_l), dtype=np.int64)) for k in names}

    s_syn, s_nobuoy, s_v2a = _blank(), _blank(), _blank()
    t0 = time.time()

    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = extract_buoy_windows(buoy_obs, buoy_first, h)
            b_off = np.full_like(b_on, np.nan)
            truth, _ = hist.labels(h, eval_leads, q_all)

            # SynopticPlainsNet (with buoys & buoy-ablated)
            bat_on = _to_device(make_synoptic_batch(win, b_on, eval_leads), device)
            bat_off = _to_device(make_synoptic_batch(win, b_off, eval_leads), device)
            p_on = sum(m(bat_on, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models)
            p_off = sum(m(bat_off, qt)[0].cpu().numpy() for m in syn_models) / len(syn_models)
            p_on = constrain(p_on)
            p_off = constrain(p_off)

            # Frozen fart-conus-v2a uncalibrated core ensemble (expects 2D leads? No, 1D eval_leads)
            p_ref, _ = v2a.predict(win, eval_leads)

            for store, pred in ((s_syn, p_on), (s_nobuoy, p_off), (s_v2a, p_ref)):
                for li in range(n_l):
                    for k, col in fields_map:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            err = np.abs(pred[:, li, :, col] - np.nan_to_num(truth[:, li, :, col])) * ok
                            store[k][0][sl, li] = err.sum(axis=-1)
                            store[k][1][sl, li] = ok.sum(axis=-1)
                    # Hourly POP Brier (>= 0.01 in)
                    r = truth[:, li, :, 8]
                    okr = np.isfinite(r)
                    if okr.any():
                        ybin = (np.nan_to_num(r) >= 0.01).astype(np.float32)
                        brier = (pred[:, li, :, 10] - ybin) ** 2 * okr
                        store["pop_brier"][0][sl, li] = brier.sum(axis=-1)
                        store["pop_brier"][1][sl, li] = okr.sum(axis=-1)
            if (i // 8) % 10 == 0:
                LOG.info("Verified %d/%d 2026 starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weeks = issues // 168
    by_lead = {}
    for li, lead in enumerate(eval_leads):
        row = {}
        for k in names:
            es, cs = s_syn[k][0][:, li], s_syn[k][1][:, li]
            en, cn = s_nobuoy[k][0][:, li], s_nobuoy[k][1][:, li]
            er, cr = s_v2a[k][0][:, li], s_v2a[k][1][:, li]
            # Common pair counts are identical across models for every field.
            row[k] = {
                "pairs": int(cs.sum()),
                "synoptic": round(float(es.sum() / max(1, cs.sum())), 5),
                "synoptic_no_buoys": round(float(en.sum() / max(1, cn.sum())), 5),
                "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                "ci95_syn_minus_v2a": _bootstrap_mae_diff(es - er, cs, weeks),
                "ci95_buoy_effect": _bootstrap_mae_diff(es - en, cs, weeks),
            }
        by_lead[str(int(lead))] = row

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "first_issue": instant(int(issues.min())).isoformat(),
        "last_issue": instant(int(issues.max())).isoformat(),
        "note": "Uncalibrated raw ensemble comparison on identical 288 2026 starts and 1,080 stations (no post-hoc calibration bias).",
        "by_lead": by_lead,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    for lead in ("1", "6", "12", "24", "48", "60"):
        r = by_lead[lead]["temp_f"]
        p = by_lead[lead]["pressure_hpa"]
        LOG.info(
            "F%02d T: syn=%.3f nobuoy=%.3f v2a=%.3f (d=%.3f %s) | P: syn=%.3f v2a=%.3f",
            int(lead), r["synoptic"], r["synoptic_no_buoys"], r["v2a_core"],
            r["synoptic"] - r["v2a_core"], r["ci95_syn_minus_v2a"], p["synoptic"], p["v2a_core"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--steps", type=int, default=4200)
    p_train.add_argument("--batch", type=int, default=8)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.cmd == "train":
        train_member(1, 41234, HUB_DIM, 4, args.steps, 4.5e-4, 0.08, 0.15, args.batch)
        train_member(2, 52345, HUB_DIM, 4, args.steps, 4.0e-4, 0.11, 0.20, args.batch)
    elif args.cmd == "freeze":
        freeze_selection()
    elif args.cmd == "verify":
        verify_2026()


if __name__ == "__main__":
    main()
