"""Train & verify 4-member AirNet-v3 with hydrostatic & thermal-wind physics losses.

Step 2 (zero extra inference cost): reuses exact AirNet architecture so weights
are 100% drop-in compatible with live AirEnsembleCompanion (kind="air_v2").
Adds two physics-consistency penalties during training only:
  1. hydrostatic_hypsometric_loss (weight=0.06) across all 7 adjacent pressure layers.
  2. thermal_wind_loss (weight=0.04) across nearby CONUS radiosonde pairs (850->500, 700->300 hPa).

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Train  : 2014-2024
  - Dev    : 2025 (freezes optimal channel weights over v2a+v3 and v2a+v2+v3)
  - Test   : 2026 (untouched, head-to-head vs BOTH v2a/air.pt AND live fart-air-v2)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .accelerator import portable, training_device
from .air import VERSION, AirNet
from .archive import ROOT, catalog
from .coverage import HORIZON
from .physics_priors import (
    build_radiosonde_pairs,
    hydrostatic_hypsometric_loss,
    thermal_wind_loss,
)
from .records import coordinates
from .train_air import (
    END,
    SPLIT,
    START,
    Examples,
    layer_errors,
    moisture_and_flow,
    objective,
    verify as dev_verify,
)
from .train_air_v2 import (
    BASE_AIR_PT,
    _detect_eval_end,
    _load_v2_members,
    _load_v2a_members,
    _predict_span,
    _radiosonde_errors,
    _score_pair,
)
from .training import TrainingBudget, site_signature

LOG = logging.getLogger(__name__)
OUT_DIR = ROOT / "training" / "physics_20261226" / "w15_air_v3"
V2_AIR_DIR = ROOT / "training" / "priority_20261225" / "w8_air_v2"
LIVE_AIR_V2_W = np.array([0.7, 0.7, 0.4, 0.4, 0.4], dtype=np.float32)

HYPSO_W = 0.06
TW_W = 0.04

MEMBERS: tuple[dict, ...] = (
    {"name": "m1", "width": 128, "dropout": 0.10, "rate": 0.0018, "seed": 83101, "steps": 14000, "size": 16, "interval": 1000},
    {"name": "m2", "width": 144, "dropout": 0.11, "rate": 0.0017, "seed": 83202, "steps": 14000, "size": 16, "interval": 1000},
    {"name": "m3", "width": 128, "dropout": 0.11, "rate": 0.0018, "seed": 83303, "steps": 14000, "size": 16, "interval": 1000},
    {"name": "m4", "width": 144, "dropout": 0.12, "rate": 0.0016, "seed": 83404, "steps": 14000, "size": 16, "interval": 1000},
)


def _train_member_v3(cfg: dict, out_dir: Path, device: str | None = None, resume: bool = False) -> None:
    folder = out_dir / cfg["name"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "best.pt").is_file() and not resume:
        LOG.info("Skipping completed member %s (%s)", cfg["name"], folder / "best.pt")
        return

    target = training_device(device)
    seed = int(cfg["seed"])
    steps = int(cfg["steps"])
    size = int(cfg["size"])
    width = int(cfg["width"])
    rate = float(cfg["rate"])
    dropout = float(cfg["dropout"])
    interval = int(cfg["interval"])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    budget = TrainingBudget()
    data = Examples(budget, gradients=True)
    checks = rng.choice(np.arange(SPLIT + 48, END - (HORIZON + 24)), 432, replace=False)

    radios_xyz = coordinates(catalog()["balloons"])
    pairs_np = build_radiosonde_pairs(radios_xyz, max_km=900.0, k=4)
    pairs = {k: torch.from_numpy(v).to(target) for k, v in pairs_np.items()}
    LOG.info("AirNet-v3 %s: %d radiosonde thermal-wind pairs, hypso_w=%.3f tw_w=%.3f", cfg["name"], len(pairs_np["i"]), HYPSO_W, TW_W)

    model = AirNet(width, dropout, gradients=True, steering=True).to(target)
    avg = deepcopy(model).requires_grad_(False).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.025)
    recipe = {
        "inventory": site_signature(),
        "version": VERSION,
        "start": START,
        "split": SPLIT,
        "end": END,
        "size": size,
        "width": width,
        "seed": seed,
        "dropout": dropout,
        "moisture": True,
        "gradients": True,
        "steering": True,
        "layers": True,
        "hypso_w": HYPSO_W,
        "tw_w": TW_W,
    }

    best = float("inf")
    record: list[dict] = []
    t0 = time.monotonic()
    losses_tot, losses_hy, losses_tw = [], [], []
    for i in range(1, steps + 1):
        budget.yield_capacity()
        opt.param_groups[0]["lr"] = (
            rate
            * min(1.0, (i + 10) / min(600, steps * 0.075))
            * (0.055 + 0.945 * (1.0 + math.cos(i * math.pi / steps)) * 0.5)
        )
        t = rng.integers(START + 48, SPLIT - (HORIZON + 24), size=size)
        x, y = data.batch(t, SPLIT)
        x, y = tuple(v.to(target) for v in x), y.to(target)
        opt.zero_grad(set_to_none=True)
        f = model(*x)
        base_loss = objective(f, y) + moisture_and_flow(f, y) + layer_errors(f, y)
        hy_loss = hydrostatic_hypsometric_loss(f)
        tw_loss = thermal_wind_loss(f, y, pairs)
        loss = base_loss + HYPSO_W * hy_loss + TW_W * tw_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        for dest, src in zip(avg.parameters(), model.parameters(), strict=True):
            dest.lerp_(src.detach(), max(0.008, 5.0 / (i + 4.0)))
        losses_tot.append(loss.item())
        losses_hy.append(hy_loss.item())
        losses_tw.append(tw_loss.item())
        if i in (1, 10, steps) or i % 200 == 0:
            LOG.info(
                "AirV3 %s %d/%d loss=%.5f hypso=%.4f tw=%.4f rate=%.1f starts/s",
                cfg["name"], i, steps, np.mean(losses_tot), np.mean(losses_hy), np.mean(losses_tw),
                i * size / max(1e-3, time.monotonic() - t0),
            )
            losses_tot, losses_hy, losses_tw = [], [], []
        if i % interval == 0 or i == steps:
            row = dev_verify(avg, data, checks)
            row["step"] = i
            row["device"] = target.type
            record.append(row)
            LOG.info("Development %s %s", cfg["name"], row)
            tmp_s = folder / "scores.tmp"
            tmp_s.write_text(json.dumps(record, indent=2, allow_nan=False))
            tmp_s.replace(folder / "scores.json")
            if row["score"] < best:
                best = row["score"]
                meta = dict(recipe, step=i, device=target.type)
                tmp = folder / "best.tmp"
                torch.save({"info": meta, "weights": portable(avg.state_dict())}, tmp)
                tmp.replace(folder / "best.pt")


def _fit_channel_weights(
    db: np.ndarray,
    dv: np.ndarray,
    dy: np.ndarray,
    dev_local: np.ndarray,
) -> tuple[np.ndarray, dict]:
    grid = np.linspace(0.0, 1.0, 11)
    heads = slice(None, HORIZON // 12 + 1)
    dev_err_b = _radiosonde_errors(db[:, heads][:, :, dev_local], dy[:, heads][:, :, dev_local])
    ch_groups = [("thermal", (0, 1), (0, 1)), ("wind", (2, 3), (3,)), ("height", (4,), (4,))]
    ch_weights = np.zeros(5, dtype=np.float32)
    ch_info: dict = {}
    for cname, var_idx, err_idx in ch_groups:
        bw, bsc = 0.0, float("inf")
        for w in grid:
            pc = db.copy()
            for vi in var_idx:
                pc[..., vi] = (1.0 - w) * db[..., vi] + w * dv[..., vi]
            ec = _radiosonde_errors(pc[:, heads][:, :, dev_local], dy[:, heads][:, :, dev_local])
            rel = float(np.mean([np.nanmean(ec[..., ei]) / max(np.nanmean(dev_err_b[..., ei]), 1e-6) for ei in err_idx]))
            if rel < bsc:
                bsc = rel
                bw = float(w)
        for vi in var_idx:
            ch_weights[vi] = bw
        ch_info[cname] = {"w": round(bw, 2), "rel_mae_2025": round(bsc, 6)}
    return ch_weights, ch_info


@torch.inference_mode()
def cmd_verify(args: argparse.Namespace) -> None:
    out_dir: Path = args.out
    v2a_m = _load_v2a_members(BASE_AIR_PT)
    v3_m, v3_metas = _load_v2_members(out_dir)
    has_v2 = all((V2_AIR_DIR / f"m{k}" / "best.pt").is_file() for k in range(1, 5))
    v2_m = _load_v2_members(V2_AIR_DIR)[0] if has_v2 else []

    # 1. Strictly 2025 dev selection
    dev_cycles, dev_local, db_v2a, dv3, dy = _predict_span(v2a_m, v3_m, SPLIT, END)
    w_v3_vs_v2a, info_v3 = _fit_channel_weights(db_v2a, dv3, dy, dev_local)
    sel: dict = {
        "dev_start": int(SPLIT),
        "dev_end": int(END),
        "dev_cycles": int(len(dev_cycles)),
        "has_v2": has_v2,
        "v3_channel_weights": [round(float(x), 2) for x in w_v3_vs_v2a.tolist()],
        "v3_channel_dev_2025": info_v3,
    }
    if has_v2:
        _, _, _, dv2, _ = _predict_span(v2a_m, v2_m, SPLIT, END)
        d_pool = (0.5 * dv2 + 0.5 * dv3).astype(np.float32)
        w_p12, info_p12 = _fit_channel_weights(db_v2a, d_pool, dy, dev_local)
        sel["pool12_channel_weights"] = [round(float(x), 2) for x in w_p12.tolist()]
        sel["pool12_channel_dev_2025"] = info_p12

    sel_text = json.dumps(sel, indent=2, allow_nan=False)
    (out_dir / "selection_2025.json").write_text(sel_text)
    sel_sha = hashlib.sha256(sel_text.encode()).hexdigest()
    LOG.info("Frozen 2025 AirNet-v3 selection (SHA %s): %s", sel_sha[:12], sel)

    # 2. Untouched 2026 verification vs v2a/air.pt AND live fart-air-v2
    eval_start = END
    eval_end = _detect_eval_end(eval_start)
    cycles, local, p_v2a, p_v3, y_all = _predict_span(v2a_m, v3_m, eval_start, eval_end)
    p_v2 = _predict_span(v2a_m, v2_m, eval_start, eval_end)[3] if has_v2 else None
    p_live_air2 = (p_v2a * (1.0 - LIVE_AIR_V2_W) + p_v2 * LIVE_AIR_V2_W).astype(np.float32) if p_v2 is not None else None

    res_v3_standalone = _score_pair(cycles, local, p_v2a, p_v3, y_all, eval_start, eval_end, {"mode": "v3_standalone"})
    p_blend8 = (p_v2a * (1.0 - w_v3_vs_v2a) + p_v3 * w_v3_vs_v2a).astype(np.float32)
    res_blend8_vs_v2a = _score_pair(cycles, local, p_v2a, p_blend8, y_all, eval_start, eval_end, {"mode": "blend8_v2a_v3_vs_v2a"})

    report: dict = {
        "selection_sha256": sel_sha,
        "selection_2025": sel,
        "members": v3_metas,
        "v3_standalone_vs_v2a": res_v3_standalone,
        "blend8_v2a_v3_vs_v2a": res_blend8_vs_v2a,
    }
    if p_live_air2 is not None:
        report["blend8_v2a_v3_vs_live_air_v2"] = _score_pair(
            cycles, local, p_live_air2, p_blend8, y_all, eval_start, eval_end, {"mode": "blend8_v2a_v3_vs_live_air_v2"}
        )
        p_pool12 = (p_v2a * (1.0 - w_p12) + 0.5 * (p_v2 + p_v3) * w_p12).astype(np.float32)
        report["pool12_vs_v2a"] = _score_pair(cycles, local, p_v2a, p_pool12, y_all, eval_start, eval_end, {"mode": "pool12_vs_v2a"})
        report["pool12_vs_live_air_v2"] = _score_pair(
            cycles, local, p_live_air2, p_pool12, y_all, eval_start, eval_end, {"mode": "pool12_vs_live_air_v2"}
        )

    out_path = out_dir / "verification_2026.json"
    out_path.write_text(json.dumps(report, indent=2, allow_nan=False))
    for k in ("v3_standalone_vs_v2a", "blend8_v2a_v3_vs_v2a", "blend8_v2a_v3_vs_live_air_v2", "pool12_vs_v2a", "pool12_vs_live_air_v2"):
        if k in report:
            r = report[k]
            LOG.info(
                "AIR-V3[%s] APPROVED=%s weighted=%.6f->%.6f conus=%.6f->%.6f checks=%s",
                k, r["APPROVED"], r["objective"]["weighted_base"], r["objective"]["weighted_v2"],
                r["objective"]["conus_base"], r["objective"]["conus_v2"], r["checks"],
            )
            LOG.info("AIR-V3[%s] overall=%s", k, json.dumps(r["overall"]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--out", type=Path, default=OUT_DIR)
    pt.add_argument("--device", choices=("cpu", "mps"), default=None)
    pt.add_argument("--resume", action="store_true")
    pv = sub.add_parser("verify")
    pv.add_argument("--out", type=Path, default=OUT_DIR)
    pa = sub.add_parser("all")
    pa.add_argument("--out", type=Path, default=OUT_DIR)
    pa.add_argument("--device", choices=("cpu", "mps"), default=None)
    pa.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.cmd in ("train", "all"):
        for cfg in MEMBERS:
            _train_member_v3(cfg, args.out, args.device, args.resume)
    if args.cmd in ("verify", "all"):
        cmd_verify(args)


if __name__ == "__main__":
    main()
