"""Train, freeze & verify PlainsNet-v3.1 on ALL 11 years (2014-2024) + joint NDBC ocean buoys.

Motivation from v3_plains_joint (5-year 2020-2024):
  - Built-in buoy ON/OFF ablation proved NDBC ocean buoys reduce F12-F60 ASOS temperature
    error (F24: -0.009F, F36: -0.008F, F48: -0.013F, F60: -0.003F).
  - The 5-year model only trailed live fart-conus-v2a (+0.03F F01, +0.14F F24) because
    v2a trained on 11 years (2014-2024).
  - v3.1 scales PlainsNet-v3 to the FULL 11-year 2014-2024 archive (extract_buoy_windows
    cleanly emits NaN for pre-2020 buoys), larger batch=12, queries=80, 24,000 steps per
    member, EMA checkpointing, and exact 2026 ASOS (1,080) + independent rural USCRN (128)
    + buoy ablation verification vs live fart-conus-v2a.

Observation-only: zero HRRR/NWP/reanalysis/USCRN in training or selection.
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

from . import train_plains_v3 as v3
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoy_graft import BuoyGraftedPlainsNet
from .coverage import HORIZON
from .network import batch
from .records import History, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _to_device, _validate
from .train_synoptic import _load_buoy_range
from .training import (
    GAUGE_QC,
    build,
    components,
    event6,
    lead_sample,
    parse_date,
    temperature_normals,
    training_surface,
    upper_history,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v31_plains_11yr"


def train_member(
    spec: dict, steps: int = 24000, batch_size: int = 12, queries: int = 80, ema_decay: float = 0.999
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    member = int(spec["member"])
    seed = int(spec["seed"]) + 100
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

    # Load live NDBC buoy era (2020-2025); pre-2020 windows automatically become NaN.
    buoy_obs, buoy_first = _load_buoy_range(2020, 2025)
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
    model = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.15)
    v3._init_nonzero_buoy_heads(model)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info(
        "PlainsNet-v3.1 (11yr) m%d init (params=%d, depth=%d, adapt=%s, evolve=%s, starts=%d, device=%s)",
        member, n_params, spec["depth"], spec["adaptive"], spec["evolve"], len(train_pool), device,
    )

    # Bias sampling slightly toward 2020-2024 (live buoy era) while retaining full 2014-2024 climatology.
    buoy_era = train_pool >= parse_date("2020-01-01")
    h_prob = np.where(buoy_era, 1.35, 1.0).astype(np.float64)
    h_prob /= h_prob.sum()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
    ckpt = OUT_ROOT / f"member-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    check_every = max(1000, steps // 16)
    t0 = time.time()
    last_s = 0.0

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        h = rng.choice(train_pool, size=batch_size, replace=False, p=h_prob)
        q = rng.choice(q_all, size=min(queries, len(q_all)), replace=False, p=prob)
        leads = lead_sample(rng, batch_size)
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, leads), device)
        qt = torch.from_numpy(q).to(device)
        truth_np, prof_np = hist.labels(h, leads, q)
        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(event6(hist, h, leads, q)).to(device)

        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        f, a = model(bat, bseq, qt)
        loss = components(f, truth, a, prof, w6, bat.leads).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        v3._update_ema(ema, model, ema_decay if step > 600 else 0.96)
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            v_raw = _validate(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            v_ema = _validate(ema, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 4),
                    "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                    "tag": tag, "temp_mae": cand_v["temp_mae"], "pressure_mae": cand_v["pressure_mae"],
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            if cand_v["loss"] < best_loss:
                best_loss, best_step, best_tag = cand_v["loss"], step, tag
                v3.save_v3_checkpoint(cand_net, ckpt, {
                    **spec,
                    "params": n_params,
                    "gauge_qc": GAUGE_QC,
                    "best_step": best_step,
                    "best_tag": best_tag,
                    "steps": steps,
                    "best_val_loss": best_loss,
                    "best_val_temp": cand_v["temp_mae"],
                    "best_val_pressure": cand_v["pressure_mae"],
                    "start": int(start_h),
                    "split": int(split_h),
                    "end": int(end_h),
                    "trained_utc": datetime.now(UTC).isoformat(),
                })
            LOG.info(
                "v3.1 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) T24/48=%.3f/%.3f P24/48=%.3f/%.3f (%.1fs)",
                member, step, steps, v_raw["loss"], v_ema["loss"], best_loss, best_step, best_tag,
                cand_v["temp_mae"][5], cand_v["temp_mae"][9], cand_v["pressure_mae"][5], cand_v["pressure_mae"][9],
                time.time() - t0,
            )
    return ckpt


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=24000)
    pt.add_argument("--batch", type=int, default=12)
    pt.add_argument("--queries", type=int, default=80)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()

    orig = v3.OUT_ROOT
    v3.OUT_ROOT = OUT_ROOT
    try:
        if args.cmd == "train":
            for spec in v3.MEMBER_SPECS:
                train_member(spec, args.steps, args.batch, args.queries)
        elif args.cmd == "freeze":
            v3.freeze_selection()
        else:
            v3.verify_2026()
    finally:
        v3.OUT_ROOT = orig


if __name__ == "__main__":
    main()
