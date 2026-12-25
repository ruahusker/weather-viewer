"""Train and verify a 4-member physics-complete AirNet-v2 upper-air ensemble.

Every member enables all four physics upgrades (moisture, gradients, steering,
layers) across the 11-year (2014-2024) archive with 2025 development selection,
keeping 2026 untouched for paired radiosonde verification against v2a/air.pt.
100% observation-only inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from .air import HOURS, VERSION, AirNet, summarize, tensors
from .archive import ROOT, catalog
from .coverage import HORIZON
from .domain import pixel
from .observations import BALLOON_LAG
from .records import PROCESSED, UPPER_LAGS, UPPER_STEPS, surface_history, upper_history
from .train_air import END, SPLIT, START, objective, train as train_member
from .training import parse_date, site_signature

LOG = logging.getLogger(__name__)

OUT_DIR = ROOT / "training" / "priority_20261225" / "w8_air_v2"
BASE_AIR_PT = ROOT / "releases" / "fart-conus-v2a" / "air.pt"

GROUPS: tuple[tuple[str, slice], ...] = (
    ("low", slice(0, 2)),
    ("middle", slice(2, 5)),
    ("high", slice(5, 8)),
)
MEASURES = ("temp_c", "dew_c", "speed_kt", "vector_kt", "height_m")

MEMBERS: tuple[dict, ...] = (
    {
        "name": "m1",
        "width": 128,
        "dropout": 0.10,
        "rate": 0.0018,
        "seed": 81101,
        "steps": 14000,
        "size": 16,
        "interval": 1000,
    },
    {
        "name": "m2",
        "width": 144,
        "dropout": 0.11,
        "rate": 0.0017,
        "seed": 81202,
        "steps": 14000,
        "size": 16,
        "interval": 1000,
    },
    {
        "name": "m3",
        "width": 128,
        "dropout": 0.11,
        "rate": 0.0018,
        "seed": 81303,
        "steps": 14000,
        "size": 16,
        "interval": 1000,
    },
    {
        "name": "m4",
        "width": 144,
        "dropout": 0.12,
        "rate": 0.0016,
        "seed": 81404,
        "steps": 14000,
        "size": 16,
        "interval": 1000,
    },
)


def _detect_eval_end(eval_start: int) -> int:
    """Find the latest common upper-air archive hour in 2026 across CONUS stations."""
    peaks: list[int] = []
    for site in catalog()["balloons"][:25]:
        path = PROCESSED / f"{site['id']}.npz"
        if not path.is_file():
            continue
        with np.load(path) as arc:
            hrs = arc["hours"]
            if len(hrs):
                peaks.append(int(hrs.max()))
    if not peaks:
        raise FileNotFoundError("No radiosonde archives found for 2026 evaluation")
    # Use the median peak minus safety margin so stations are well populated.
    cap = int(np.median(peaks))
    # Cap at 2026-12-20 or available data, aligned down to 12 h.
    end = min(cap, parse_date("2026-12-25"))
    end = (end // 12) * 12
    if end <= eval_start + HORIZON + 48:
        raise ValueError(f"Insufficient 2026 upper-air data: start={eval_start} end={end}")
    return end


def _load_v2a_members(path: Path) -> list[AirNet]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    members: list[AirNet] = []
    for item in state["members"]:
        info = item["info"]
        if info["inventory"] != site_signature() or info["version"] != VERSION:
            raise ValueError("Incompatible baseline v2a/air.pt")
        model = AirNet(
            info["width"],
            info["dropout"],
            info.get("gradients", False),
            info.get("steering", False),
        )
        model.load_state_dict(item["weights"])
        members.append(model.eval())
    return members


def _load_v2_members(out_dir: Path) -> tuple[list[AirNet], list[dict]]:
    members: list[AirNet] = []
    metas: list[dict] = []
    for cfg in MEMBERS:
        ckpt_path = out_dir / cfg["name"] / "best.pt"
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        info = saved["info"]
        if info["inventory"] != site_signature() or info["version"] != VERSION:
            raise ValueError(f"Incompatible checkpoint {ckpt_path}")
        if not (info.get("moisture") and info.get("gradients") and info.get("steering") and info.get("layers")):
            raise ValueError(f"Checkpoint {ckpt_path} missing physics flags: {info}")
        model = AirNet(
            info["width"],
            info["dropout"],
            gradients=True,
            steering=True,
        )
        model.load_state_dict(saved["weights"])
        members.append(model.eval())
        metas.append(info)
    return members, metas


def _radiosonde_errors(pred: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Compute (N, S, H, L, 5) absolute errors: temp_c, dew_c, speed_kt, vector_kt, height_m."""
    t, d, u, v, z = np.moveaxis(pred, -1, 0)
    t0, d0, u0, v0, z0 = np.moveaxis(obs, -1, 0)
    return np.stack(
        (
            np.abs(t - t0),
            np.abs(d - d0),
            np.abs(np.hypot(u, v) - np.hypot(u0, v0)),
            np.hypot(u - u0, v - v0),
            np.abs(z - z0),
        ),
        axis=-1,
    ).astype(np.float64)


def _block_bootstrap_ci(
    diff_by_cycle: np.ndarray,
    weeks: np.ndarray,
    n_boot: int = 2000,
    seed: int = 20261225,
) -> tuple[float, float, float]:
    """Weekly block-bootstrap 95% CI for mean(v2 - base); negative is better."""
    valid = np.isfinite(diff_by_cycle)
    d = diff_by_cycle[valid]
    w = weeks[valid]
    if len(d) == 0:
        return (float("nan"), float("nan"), float("nan"))
    uniq = np.unique(w)
    block_sums = np.array([d[w == u].sum() for u in uniq], dtype=np.float64)
    block_cnts = np.array([(w == u).sum() for u in uniq], dtype=np.float64)
    mean_est = float(block_sums.sum() / block_cnts.sum())
    if len(uniq) < 2:
        return (mean_est, mean_est, mean_est)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = block_sums[idx].sum(axis=1) / np.maximum(block_cnts[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (mean_est, float(lo), float(hi))


def cmd_train(args: argparse.Namespace) -> None:
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in MEMBERS:
        folder = out_dir / cfg["name"]
        best = folder / "best.pt"
        if best.is_file() and not args.resume:
            LOG.info("Skipping completed member %s (%s)", cfg["name"], best)
            continue
        if best.is_file() and args.resume:
            scores = json.loads((folder / "scores.json").read_text()) if (folder / "scores.json").is_file() else []
            last_step = max((int(r["step"]) for r in scores), default=0)
            if last_step >= cfg["steps"]:
                LOG.info("Member %s already at %d/%d", cfg["name"], last_step, cfg["steps"])
                continue
        LOG.info(
            "=== Training AirNet-v2 %s (width=%d dropout=%.3f rate=%.5f seed=%d steps=%d) ===",
            cfg["name"],
            cfg["width"],
            cfg["dropout"],
            cfg["rate"],
            cfg["seed"],
            cfg["steps"],
        )
        train_member(
            folder=folder,
            steps=cfg["steps"],
            size=cfg["size"],
            seed=cfg["seed"],
            width=cfg["width"],
            rate=cfg["rate"],
            interval=cfg["interval"],
            dropout=cfg["dropout"],
            moisture=True,
            gradients=True,
            steering=True,
            layers=True,
            continue_run=(folder / "best.pt").is_file(),
            device=args.device,
        )


@torch.inference_mode()
def cmd_verify(args: argparse.Namespace) -> None:
    out_dir: Path = args.out
    base_members = _load_v2a_members(BASE_AIR_PT)
    v2_members, v2_metas = _load_v2_members(out_dir)

    eval_start = END  # 2026-01-01 00Z (strictly untouched by training & 2025 dev)
    eval_end = _detect_eval_end(eval_start)
    surf_start = eval_start - 48
    surf_end = eval_end - 1
    LOG.info("2026 verification window: %d..%d (surface %d..%d)", eval_start, eval_end, surf_start, surf_end)

    raw_surf = surface_history(surf_start, surf_end)
    LOG.info("Computing surface gradient summaries for %d hours...", len(raw_surf))
    surf_chunks: list[np.ndarray] = []
    for i in range(0, len(raw_surf), 256):
        surf_chunks.append(summarize(raw_surf[i : i + 256], gradients=True))
    surf_grad = np.concatenate(surf_chunks, axis=0)
    # Match upper history span starting at eval_start - 48
    upper = upper_history(surf_start, surf_end)

    cycles = np.arange(eval_start + 48, eval_end - (HORIZON + 24), 12, dtype=np.int64)
    local = np.array(
        [i for i, s in enumerate(catalog()["balloons"]) if pixel(s["lat"], s["lon"]) is not None],
        dtype=np.int64,
    )
    heads = slice(None, HORIZON // 12 + 1)

    preds_base: list[np.ndarray] = []
    preds_v2: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for batch in np.array_split(cycles, max(1, len(cycles) // 24)):
        age = (batch - BALLOON_LAG) % 12 + BALLOON_LAG
        stamp = (batch - surf_start - age) // 12
        valid = stamp[:, None] + UPPER_STEPS
        obs = upper[stamp[:, None] - UPPER_LAGS]
        lower = surf_grad[(batch - surf_start)[:, None] - HOURS]
        x = tensors(batch, age, obs, lower)
        y = upper[valid]
        b_out = np.mean([m(*x).numpy() for m in base_members], axis=0)
        v_out = np.mean([m(*x).numpy() for m in v2_members], axis=0)
        preds_base.append(b_out)
        preds_v2.append(v_out)
        targets.append(y)

    p_base = np.concatenate(preds_base, axis=0)
    p_v2 = np.concatenate(preds_v2, axis=0)
    y_all = np.concatenate(targets, axis=0)
    if not (np.isfinite(p_base).all() and np.isfinite(p_v2).all()):
        raise ValueError("Non-finite predictions in 2026 verification")

    # CPU-only objective scores (avoid MPS float64)
    y_t = torch.from_numpy(y_all)
    obj_base_all = float(objective(torch.from_numpy(p_base), y_t).item())
    obj_v2_all = float(objective(torch.from_numpy(p_v2), y_t).item())
    obj_base_conus = float(objective(torch.from_numpy(p_base[:, :, local]), y_t[:, :, local]).item())
    obj_v2_conus = float(objective(torch.from_numpy(p_v2[:, :, local]), y_t[:, :, local]).item())

    err_base = _radiosonde_errors(p_base[:, heads][:, :, local], y_all[:, heads][:, :, local])
    err_v2 = _radiosonde_errors(p_v2[:, heads][:, :, local], y_all[:, heads][:, :, local])
    weeks = (cycles - eval_start) // (24 * 7)

    results: dict = {
        "eval_start": int(eval_start),
        "eval_end": int(eval_end),
        "cycles": int(len(cycles)),
        "conus_stations": int(len(local)),
        "objective": {
            "all_base": round(obj_base_all, 6),
            "all_v2": round(obj_v2_all, 6),
            "conus_base": round(obj_base_conus, 6),
            "conus_v2": round(obj_v2_conus, 6),
            "weighted_base": round(0.4 * obj_base_all + 0.6 * obj_base_conus, 6),
            "weighted_v2": round(0.4 * obj_v2_all + 0.6 * obj_v2_conus, 6),
        },
        "members": v2_metas,
        "groups": {},
        "overall": {},
    }

    any_regression = False
    for gname, gslice in GROUPS:
        g_entry: dict = {}
        eb_g = err_base[..., gslice, :]
        ev_g = err_v2[..., gslice, :]
        for j, mname in enumerate(MEASURES):
            base_mae = float(np.nanmean(eb_g[..., j]))
            v2_mae = float(np.nanmean(ev_g[..., j]))
            diff_cyc = np.nanmean(ev_g[..., j] - eb_g[..., j], axis=(1, 2, 3))
            mean_d, lo, hi = _block_bootstrap_ci(diff_cyc, weeks)
            g_entry[mname] = {
                "base": round(base_mae, 4),
                "v2": round(v2_mae, 4),
                "diff": round(mean_d, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
            }
        results["groups"][gname] = g_entry

    for j, mname in enumerate(MEASURES):
        base_mae = float(np.nanmean(err_base[..., j]))
        v2_mae = float(np.nanmean(err_v2[..., j]))
        diff_cyc = np.nanmean(err_v2[..., j] - err_base[..., j], axis=(1, 2, 3))
        mean_d, lo, hi = _block_bootstrap_ci(diff_cyc, weeks)
        if lo > 0:
            any_regression = True
        results["overall"][mname] = {
            "base": round(base_mae, 4),
            "v2": round(v2_mae, 4),
            "diff": round(mean_d, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
        }

    w_base = results["objective"]["weighted_base"]
    w_v2 = results["objective"]["weighted_v2"]
    checks = {
        "weighted_objective_lower": w_v2 < w_base,
        "conus_objective_lower": obj_v2_conus < obj_base_conus,
        "no_overall_ci95_regression": not any_regression,
        "temp_and_vector_lower": (
            results["overall"]["temp_c"]["v2"] < results["overall"]["temp_c"]["base"]
            and results["overall"]["vector_kt"]["v2"] < results["overall"]["vector_kt"]["base"]
        ),
    }
    approved = all(checks.values())
    results["checks"] = checks
    results["APPROVED"] = approved

    # Also record training metadata for quick audit
    report_path = out_dir / "verification_2026.json"
    report_path.write_text(json.dumps(results, indent=2, allow_nan=False))
    LOG.info(
        "AIR-V2 APPROVED=%s weighted=%.6f->%.6f conus=%.6f->%.6f checks=%s",
        approved,
        w_base,
        w_v2,
        obj_base_conus,
        obj_v2_conus,
        checks,
    )
    LOG.info("Overall 2026: %s", json.dumps(results["overall"]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_train = sub.add_parser("train")
    p_train.add_argument("--out", type=Path, default=OUT_DIR)
    p_train.add_argument("--device", choices=("cpu", "mps"), default=None)
    p_train.add_argument("--resume", action="store_true")
    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cmd == "train":
        cmd_train(args)
    else:
        cmd_verify(args)


if __name__ == "__main__":
    main()
