"""Train, freeze & verify RangesNet-v2 (3-seed residual MLP + EMA central 80% intervals).

Improves on fart-conus-v2a's single 2-layer tanh Ranges network by:
  1. Training a 3-seed pre-LayerNorm residual ensemble with EMA weights and cosine LR.
  2. Optimizing the exact smoothed 90th-percentile pinball loss over all 6 lower/upper
     multiplicative distances for (temp_2m, dewpoint_2m, wind_speed).
  3. Fitting bounded per-field multiplicative gain strictly on 2025 dev (blend/ranges.npy)
     and verifying on untouched 2026 holdout (generated once from blend/test_replay).

Observation-only: zero HRRR, NWP, reanalysis, or USCRN inputs.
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
from torch import Tensor, nn
from torch.nn.functional import softplus

from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .range_samples import gather, load
from .ranges import (
    COLUMNS,
    FIELDS,
    SHAPES,
    Ranges,
    interval_score,
    limits,
    scale,
)
from .train_ranges import distances, infer, inputs, score, training_rows
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w5_ranges_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
V2_VERSION = "ranges-res-v2-1"
SEEDS = (7101, 7202, 7303)
IN_DIM = SHAPES[0][0]
OUT_DIM = SHAPES[-1][0]
FORECAST_BANDS = ((1, 3), (4, 12), (13, 24), (25, 48), (49, 60))
ALL_BANDS = (*FORECAST_BANDS, (1, 60))


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, h: Tensor) -> Tensor:
        return h + self.block(h)


class RangesResNet(nn.Module):
    """Pre-LayerNorm residual network predicting positive multiplicative interval scales."""

    def __init__(self, in_dim: int = IN_DIM, dim: int = 128, blocks: int = 3, dropout: float = 0.10) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.blocks = blocks
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.proj = nn.Linear(in_dim, dim)
        self.res = nn.ModuleList(_ResBlock(dim, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, OUT_DIM), nn.Tanh())

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj(((x - self.center) / self.scale).clamp(-5.0, 5.0))
        for blk in self.res:
            h = blk(h)
        return torch.exp(1.1 * self.head(h))


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _save_member(model: RangesResNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V2_VERSION,
            "in_dim": model.in_dim,
            "dim": model.dim,
            "blocks": model.blocks,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def _load_member(path: Path, device: torch.device) -> tuple[RangesResNet, dict]:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != V2_VERSION:
        raise ValueError(f"Unexpected RangesResNet version: {obj.get('version')}")
    model = RangesResNet(in_dim=obj["in_dim"], dim=obj["dim"], blocks=obj["blocks"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


@torch.inference_mode()
def _predict_distances(model: RangesResNet, rows: np.ndarray, device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(rows), 2, 3), dtype=np.float32)
    for i in range(0, len(rows), batch_size):
        sl = slice(i, min(i + batch_size, len(rows)))
        part = rows[sl]
        xt = torch.from_numpy(inputs(part)).to(device)
        mult = model(xt).cpu().numpy().reshape(-1, 2, 3)
        out[sl] = scale(part["base"], part["lead"])[:, None, :] * mult
    return out


def _ensemble_distances(models: list[RangesResNet], rows: np.ndarray, device: torch.device) -> np.ndarray:
    acc = np.zeros((len(rows), 2, 3), dtype=np.float64)
    for m in models:
        acc += _predict_distances(m, rows, device)
    return (acc / len(models)).astype(np.float32)


def _apply_gain_limits(rows: np.ndarray, dist: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return limits(rows["base"], dist * gain[None, None, :])


def _dev_rel_score(model: RangesResNet, check: np.ndarray, ref_mean: np.ndarray, device: torch.device) -> tuple[float, list[float]]:
    bounds = limits(check["base"], _predict_distances(model, check, device))
    cand = score(check, bounds).mean(0, dtype=np.float64)
    ratio = cand / np.maximum(ref_mean, 1e-12)
    return float(ratio.mean()), [round(float(x), 5) for x in ratio]


def _data_paths() -> tuple[Path, Path, Path]:
    base = ROOT / "training"
    return (
        base / "strict18" / "ranges.npy",
        base / "blend" / "ranges.npy",
        OUT_ROOT / "ranges-test-2026.npy",
    )


def train_all(steps: int = 18000, batch_size: int = 1024, ema_decay: float = 0.998) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, _ = _data_paths()
    tr_rows, tr_meta = load(train_path, False)
    dv_rows, dv_meta = load(dev_path, True)
    if tr_rows["valid"].max() >= np.min(dv_rows["valid"] - dv_rows["lead"]):
        raise ValueError("Overlapping forecast range training and selection")

    device = training_device()
    budget = TrainingBudget()
    rng_init = np.random.default_rng(7001)
    check = dv_rows[rng_init.integers(len(dv_rows), size=min(len(dv_rows), 64000))]
    ref_mean = score(check, limits(check["base"], distances(check))).mean(0, dtype=np.float64)
    sample = inputs(tr_rows[rng_init.integers(len(tr_rows), size=min(len(tr_rows), 70000))])
    center_np = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    width_np = sample.std(axis=0, dtype=np.float64).clip(1e-3).astype(np.float32)
    packed = training_rows(tr_rows, center_np, width_np, device, budget)
    # Undo pre-scaling for raw input? Instead feed already-standardized tensors cleanly!
    center_t = torch.from_numpy(center_np).to(device)
    width_t = torch.from_numpy(width_np).to(device)
    x_raw_packed = packed[:, :IN_DIM] * width_t + center_t
    y_packed = packed[:, IN_DIM:]
    del packed

    check_every = 1500
    log_path = OUT_ROOT / "scores.jsonl"
    for mi, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = RangesResNet(IN_DIM, dim=128, blocks=3, dropout=0.10)
        model.center.copy_(torch.from_numpy(center_np))
        model.scale.copy_(torch.from_numpy(width_np))
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=0.02, eps=1e-7)

        best_ratio, best_step, best_tag = float("inf"), 0, "raw"
        ckpt = OUT_ROOT / f"ranges-{mi}.pt"
        t0 = time.time()
        last_s = 0.0
        losses = []

        for step in range(1, steps + 1):
            budget.yield_capacity()
            thermal_backoff(last_s)
            ts = time.time()
            idx = torch.from_numpy(rng.integers(len(tr_rows), size=batch_size).astype(np.int32)).to(device)
            xb = x_raw_packed.index_select(0, idx)
            yb = y_packed.index_select(0, idx)

            warm = min(1.0, step / 300.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(1.6e-3 * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            diff = model(xb) - yb
            loss = (softplus(22.0 * diff) / 22.0 - 0.9 * diff).sum() / len(xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, ema_decay if step > 400 else 0.96)
            losses.append(float(loss.detach()))
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                rr, rat_r = _dev_rel_score(model, check, ref_mean, device)
                re, rat_e = _dev_rel_score(ema, check, ref_mean, device)
                best_c, rat_c, net, tag = (re, rat_e, ema, "ema") if re <= rr else (rr, rat_r, model, "raw")
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mi, "seed": seed, "step": step,
                        "train_loss": round(float(np.mean(losses)), 5),
                        "dev_raw": round(rr, 6), "dev_ema": round(re, 6),
                        "ratios": rat_c, "tag": tag, "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                if best_c < best_ratio:
                    best_ratio, best_step, best_tag = best_c, step, tag
                    _save_member(net, ckpt, {
                        "member": mi, "seed": seed, "steps": steps,
                        "best_step": best_step, "best_tag": best_tag,
                        "best_dev_ratio": best_ratio, "ratios": rat_c,
                        "train": tr_meta, "dev": dv_meta,
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "RangesNet-v2 m%d %d/%d loss=%.4f raw=%.5f ema=%.5f best=%.5f@%d(%s) ratios=%s (%.1fs)",
                    mi, step, steps, float(np.mean(losses)), rr, re, best_ratio, best_step, best_tag,
                    rat_c, time.time() - t0,
                )
                losses = []


def _summarize_bands(rows: np.ndarray, bounds: np.ndarray) -> dict:
    leads = rows["lead"]
    truth = rows["truth"].astype(np.float32)
    out = {}
    for lo, hi in ALL_BANDS:
        m = (leads >= lo) & (leads <= hi)
        key = f"{lo}-{hi}"
        b = {}
        for j, name in enumerate(FIELDS):
            lo_b, hi_b, y = bounds[m, 0, j], bounds[m, 1, j], truth[m, j]
            isc = interval_score(lo_b, hi_b, y).mean(dtype=np.float64)
            cov = ((lo_b <= y) & (hi_b >= y)).mean()
            wid = (hi_b - lo_b).mean(dtype=np.float64)
            b[name] = {
                "n": int(m.sum()),
                "score": round(float(isc), 5),
                "coverage": round(float(cov), 5),
                "width": round(float(wid), 5),
            }
        out[key] = b
    return out


def _bootstrap_diff(a: np.ndarray, b: np.ndarray, weeks: np.ndarray, reps: int = 800, seed: int = 2026) -> list[float]:
    uniq = np.unique(weeks)
    if len(uniq) < 4:
        return [0.0, 0.0]
    wmap = np.searchsorted(uniq, weeks)
    n_w = len(uniq)
    da = np.bincount(wmap, weights=(a - b).astype(np.float64), minlength=n_w)
    cnt = np.bincount(wmap, minlength=n_w).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_w, size=(reps, n_w))
    means = da[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def freeze_selection() -> Path:
    _, dev_path, _ = _data_paths()
    dv_rows, _ = load(dev_path, True)
    device = training_device()
    models, metas, files = [], [], {}
    for mi in range(1, len(SEEDS) + 1):
        p = OUT_ROOT / f"ranges-{mi}.pt"
        m, meta = _load_member(p, device)
        models.append(m)
        metas.append(meta)
        files[p.name] = _sha(p)

    dist_v2 = _ensemble_distances(models, dv_rows, device)
    gain = np.ones(3, dtype=np.float32)
    grid = np.linspace(0.85, 1.15, 31, dtype=np.float32)
    truth = dv_rows["truth"].astype(np.float32)
    for j, name in enumerate(FIELDS):
        best_s = float("inf")
        best_g = 1.0
        for g in grid:
            trial = gain.copy()
            trial[j] = float(g)
            b = _apply_gain_limits(dv_rows, dist_v2, trial)
            lo_b, hi_b, y = b[:, 0, j], b[:, 1, j], truth[:, j]
            cov = float(((lo_b <= y) & (hi_b >= y)).mean())
            if abs(cov - 0.80) > 0.02:
                continue
            sc = float(interval_score(lo_b, hi_b, y).mean(dtype=np.float64))
            if sc < best_s:
                best_s, best_g = sc, float(g)
        gain[j] = best_g
        LOG.info("2025 dev %s chosen gain=%.3f score=%.5f", name, best_g, best_s)

    gain_path = OUT_ROOT / "gain.npy"
    np.save(gain_path, gain)
    files["gain.npy"] = _sha(gain_path)

    v2a = Ranges.load(RELEASE_V2A / "ranges.npz")
    dev_v2 = _summarize_bands(dv_rows, _apply_gain_limits(dv_rows, dist_v2, gain))
    dev_v2a = _summarize_bands(dv_rows, limits(dv_rows["base"], infer(v2a, dv_rows)))

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "RangesResNet-v2-3seed-EMA",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "source_sha256": {
            "train_ranges_v2.py": _sha(Path(__file__)),
            "ranges.py": _sha(Path(__file__).with_name("ranges.py")),
        },
        "members": metas,
        "gain": gain.tolist(),
        "dev_v2": dev_v2["1-60"],
        "dev_v2a": dev_v2a["1-60"],
        "chronology": "train=2020-2024, dev=2025, test=2026 (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN RangesNet-v2 selection.json SHA-256: %s (gain=%s)", _sha(sel_path), gain.tolist())
    return sel_path


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen RangesNet-v2 artifact changed: {fn}")

    _, _, test_path = _data_paths()
    if not test_path.is_file():
        LOG.info("Generating 2026 test ranges sample at %s...", test_path)
        gather(ROOT / "training" / "blend" / "test_replay", test_path, selection=False)
    te_rows, te_meta = load(test_path, False)

    device = training_device()
    models = [_load_member(OUT_ROOT / f"ranges-{mi}.pt", device)[0] for mi in range(1, len(SEEDS) + 1)]
    gain = np.load(OUT_ROOT / "gain.npy", allow_pickle=False).astype(np.float32)
    v2a = Ranges.load(RELEASE_V2A / "ranges.npz")

    bounds_v2 = _apply_gain_limits(te_rows, _ensemble_distances(models, te_rows, device), gain)
    bounds_v2a = limits(te_rows["base"], infer(v2a, te_rows))

    sc_v2 = _summarize_bands(te_rows, bounds_v2)
    sc_v2a = _summarize_bands(te_rows, bounds_v2a)
    weeks = te_rows["valid"] // 168
    is_v2 = score(te_rows, bounds_v2)
    is_v2a = score(te_rows, bounds_v2a)
    ci_overall = {
        name: _bootstrap_diff(is_v2[:, j], is_v2a[:, j], weeks)
        for j, name in enumerate(FIELDS)
    }

    band_keys = [f"{lo}-{hi}" for lo, hi in ALL_BANDS]
    gate_checks = {
        "interval_score_lower_all_3_fields_overall": all(
            sc_v2["1-60"][name]["score"] < sc_v2a["1-60"][name]["score"] for name in FIELDS
        ),
        "coverage_within_3pct_of_80_all_3_fields": all(
            abs(sc_v2["1-60"][name]["coverage"] - 0.80) <= 0.03 for name in FIELDS
        ),
        "no_band_regression_gt_05pct": all(
            sc_v2[k][name]["score"] <= sc_v2a[k][name]["score"] * 1.005
            for k in band_keys
            for name in FIELDS
        ),
    }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(te_rows["valid"].max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": receipt["files"],
        "selection_sha256": _sha(sel_path),
        "rows": int(len(te_rows)),
        "weeks": int(len(np.unique(weeks))),
        "source": te_meta,
        "gain": gain.tolist(),
        "gate_checks": gate_checks,
        "ci95_overall_v2_minus_v2a": ci_overall,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for out_name in ("verification_2026.json", "verification.json"):
        (OUT_ROOT / out_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", OUT_ROOT / "verification_2026.json", report["approved"], gate_checks)
    for name in FIELDS:
        g2, ga = sc_v2["1-60"][name], sc_v2a["1-60"][name]
        LOG.info(
            "Overall %-12s score %.4f->%.4f (ci=%s) cov %.4f->%.4f width %.3f->%.3f",
            name, ga["score"], g2["score"], ci_overall[name], ga["coverage"], g2["coverage"], ga["width"], g2["width"],
        )
    return OUT_ROOT / "verification_2026.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=18000)
    pt.add_argument("--batch", type=int, default=1024)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        train_all(args.steps, args.batch)
    elif args.cmd == "freeze":
        freeze_selection()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
