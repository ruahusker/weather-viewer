"""Train, freeze & verify SurfaceResponse-v2 (3-seed residual MLP + EMA surface error corrector).

Improves on fart-conus-v2a's single 2-layer SurfaceNet (stride=7) by:
  1. Using ~2.3x more observation-only training pairs (strict18/hydro, stride=3, 2020-2024).
  2. Adding 6 finite-clamped physical wind/moisture/pressure-gradient features (99 total inputs).
  3. Training a 3-seed pre-LayerNorm residual ensemble with EMA weights and cosine LR.
  4. Freezing gain.npy strictly on 2025 dev (blend/hydro) before touching 2026 holdout.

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

from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .coverage import HORIZON
from .forecast import constrain
from .local_bias import locations
from .precip import GROUPS
from .precip_cases import LEADS, WIDTH, Cases
from .records import surface_history
from .surface_response import (
    CAP,
    CHANNELS,
    NAMES,
    SCALE,
    SurfaceResponse,
    features,
)
from .train_response import examples, select
from .training import TrainingBudget, parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w4_surface_response_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
V2_VERSION = "surface-res-v2-1"
SEEDS = (5101, 5202, 5303)
BASE_FEATURES = 93
EXTRA_FEATURES = 6
IN_DIM = BASE_FEATURES + EXTRA_FEATURES
CORE_CHANNELS = (0, 1, 4, 6)  # temperature, dew_point, speed, pressure
CORE5_CHANNELS = (0, 1, 4, 5, 6)  # temperature, dew_point, speed, peak, pressure


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def aug_features(x: np.ndarray) -> np.ndarray:
    """Append 6 deterministic physical features onto surface_response.features(x)."""
    base = features(x)
    xf = np.asarray(x, dtype=np.float32)
    sqrt_lead = np.sqrt(np.maximum(xf[:, 25], 1.0))
    log_lead = np.log1p(np.maximum(xf[:, 25], 0.0))
    dew_dep = np.clip(xf[:, 0] - xf[:, 1], -20.0, 80.0)
    wind_mag = np.clip(np.hypot(xf[:, 2], xf[:, 3]), 0.0, 100.0)
    gust_excess = np.clip(xf[:, 5] - xf[:, 4], -20.0, 80.0)
    p_grad_mag = np.clip(np.hypot(xf[:, 48], xf[:, 43]), 0.0, 50.0)
    return np.column_stack((base, sqrt_lead, log_lead, dew_dep, wind_mag, gust_excess, p_grad_mag)).astype(np.float32)


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.12) -> None:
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


class SurfaceResNet(nn.Module):
    """Bounded pre-LayerNorm residual network predicting adjustments in physical units."""

    def __init__(self, in_dim: int = IN_DIM, dim: int = 128, blocks: int = 3, dropout: float = 0.12) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.blocks = blocks
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.register_buffer("cap", torch.from_numpy(CAP.copy()))
        self.proj = nn.Linear(in_dim, dim)
        self.res = nn.ModuleList(_ResBlock(dim, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, len(CAP)), nn.Tanh())

    def forward(self, z: Tensor) -> Tensor:
        h = self.proj(((z - self.center) / self.scale).clamp(-5.0, 5.0))
        for blk in self.res:
            h = blk(h)
        return self.head(h) * self.cap


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _save_member(model: SurfaceResNet, path: Path, meta: dict) -> None:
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


def _load_member(path: Path, device: torch.device) -> tuple[SurfaceResNet, dict]:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != V2_VERSION:
        raise ValueError(f"Unexpected SurfaceResNet version: {obj.get('version')}")
    model = SurfaceResNet(in_dim=obj["in_dim"], dim=obj["dim"], blocks=obj["blocks"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


@torch.inference_mode()
def _predict_delta(model: SurfaceResNet, x: np.ndarray, device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    out = np.empty((len(x), len(CAP)), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, min(i + batch_size, len(x)))
        z = torch.from_numpy(aug_features(x[sl])).to(device)
        out[sl] = model(z).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("Non-finite SurfaceResNet prediction")
    return out


def _ensemble_delta(models: list[SurfaceResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    acc = np.zeros((len(x), len(CAP)), dtype=np.float64)
    for m in models:
        acc += _predict_delta(m, x, device)
    return (acc / len(models)).astype(np.float32)


@torch.inference_mode()
def _dev_loss(model: SurfaceResNet, x: np.ndarray, y: np.ndarray, device: torch.device) -> float:
    scale = torch.from_numpy(SCALE.copy()).to(device)
    num = np.zeros(len(CAP), dtype=np.float64)
    den = np.zeros(len(CAP), dtype=np.float64)
    for i in range(0, len(x), 16384):
        sl = slice(i, min(i + 16384, len(x)))
        z = torch.from_numpy(aug_features(x[sl])).to(device)
        obs = torch.from_numpy(y[sl]).to(device)
        known = torch.isfinite(obs)
        diff = (obs.nan_to_num() - z[:, : len(CAP)] - model(z)) / scale
        sq = diff.square()
        err = torch.sqrt(0.12 + sq) + 0.075 * sq.clamp_max(36.0)
        num += (err * known).sum(dim=0).cpu().numpy().astype(np.float64)
        den += known.sum(dim=0).cpu().numpy().astype(np.float64)
    return float((num / np.maximum(den, 1.0)).mean())


def _data_paths() -> tuple[Path, Path, Path]:
    base = ROOT / "training"
    return (
        base / "strict18" / "hydro",
        base / "blend" / "hydro",
        base / "blend" / "test_hydro",
    )


def _load_test_2026(path: Path) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    cases = Cases(path, selection=False)
    meta = cases.source
    start, end = meta["start"], meta["end"]
    if start < parse_date("2026-01-01"):
        raise ValueError("Test surface period must start in 2026 or later")
    ids, _ = locations()
    issue = np.arange(start, end - LEADS[-1], cases.meta["stride"])
    length = len(ids) * len(LEADS)
    if not np.array_equal(ids, meta["ids"]) or len(issue) * length != len(cases.rows):
        raise ValueError("Ineligible 2026 test surface sample")
    n_all = len(cases.rows)
    x = np.empty((n_all, WIDTH), np.float16)
    y = np.empty((n_all, len(CAP)), np.float32)
    valid = np.empty(n_all, np.int32)
    budget = TrainingBudget()
    for i in range(0, len(issue), 130):
        stop = min(len(issue), i + 130)
        a_row, b_row = i * length, stop * length
        block = cases.rows[a_row:b_row]
        t = issue[np.arange(i, stop)].repeat(length)
        lead = np.tile(np.repeat(LEADS, len(ids)), stop - i)
        if (
            not np.array_equal(block["start"], t)
            or not np.array_equal(block["lead"], lead)
            or not np.array_equal(block["x"][:, 25], lead)
            or not np.isfinite(block["x"]).all()
        ):
            raise ValueError("Misaligned 2026 test surface examples")
        a = int(issue[i])
        measured = surface_history(a, int(issue[stop - 1] + LEADS[-1]))
        v = t + lead
        valid[a_row:b_row] = v
        x[a_row:b_row] = block["x"]
        site_idx = np.tile(ids, (stop - i) * len(LEADS))
        y[a_row:b_row] = measured[v - a, site_idx][:, CHANNELS]
        del measured
        budget.yield_capacity()
    LOG.info("Loaded 2026 test surface %d pairs (%d..%d)", len(valid), int(valid.min()), int(valid.max()))
    return meta, x, y, valid


def train_all(steps: int = 18000, batch_size: int = 1536, ema_decay: float = 0.998) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, _ = _data_paths()
    meta_tr, x_tr, y_tr, _ = examples(train_path, False, 3)
    meta_dv, x_dv, y_dv, _ = examples(dev_path, True, 1)
    if meta_dv["start"] < meta_tr["end"] or meta_dv["end"] > parse_date("2026-01-01"):
        raise ValueError("Chronology overlap between train and dev")

    device = training_device()
    scale = torch.from_numpy(SCALE.copy()).to(device)
    budget = TrainingBudget()
    check_every = 1500
    log_path = OUT_ROOT / "scores.jsonl"

    for mi, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = SurfaceResNet(IN_DIM, dim=128, blocks=3, dropout=0.12)
        subset = torch.from_numpy(aug_features(x_tr[::32]))
        model.center.copy_(subset.mean(0))
        model.scale.copy_(subset.std(0).clamp_min(0.05))
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.015)

        best_loss, best_step, best_tag = float("inf"), 0, "raw"
        ckpt = OUT_ROOT / f"resp-{mi}.pt"
        t0 = time.time()
        last_s = 0.0
        losses = []

        for step in range(1, steps + 1):
            budget.yield_capacity()
            thermal_backoff(last_s)
            ts = time.time()
            k = rng.integers(0, len(x_tr), size=batch_size)
            z = torch.from_numpy(aug_features(x_tr[k])).to(device)
            obs = torch.from_numpy(y_tr[k]).to(device)
            known = torch.isfinite(obs)

            warm = min(1.0, step / 400.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            diff = (obs.nan_to_num() - z[:, : len(CAP)] - model(z)) / scale
            sq = diff.square()
            err = torch.sqrt(0.12 + sq) + 0.075 * sq.clamp_max(36.0)
            loss = ((err * known).sum(0) / known.sum(0).clamp_min(4)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, ema_decay if step > 400 else 0.96)
            losses.append(float(loss.detach()))
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                l_raw = _dev_loss(model, x_dv, y_dv, device)
                l_ema = _dev_loss(ema, x_dv, y_dv, device)
                l_best, net, tag = (l_ema, ema, "ema") if l_ema <= l_raw else (l_raw, model, "raw")
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mi, "seed": seed, "step": step,
                        "train_loss": round(float(np.mean(losses)), 6),
                        "dev_raw": round(l_raw, 6), "dev_ema": round(l_ema, 6),
                        "tag": tag, "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                if l_best < best_loss:
                    best_loss, best_step, best_tag = l_best, step, tag
                    _save_member(net, ckpt, {
                        "member": mi,
                        "seed": seed,
                        "steps": steps,
                        "best_step": best_step,
                        "best_tag": best_tag,
                        "best_dev_loss": best_loss,
                        "train": meta_tr,
                        "dev": meta_dv,
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "SurfaceResNet-v2 m%d %d/%d loss=%.5f raw=%.5f ema=%.5f best=%.5f@%d(%s) (%.1fs)",
                    mi, step, steps, float(np.mean(losses)), l_raw, l_ema, best_loss, best_step, best_tag,
                    time.time() - t0,
                )
                losses = []


def _apply_gain_constrained(x: np.ndarray, delta: np.ndarray, gain: np.ndarray) -> np.ndarray:
    leads = x[:, 25].astype(np.int64)
    base = x[:, :18].astype(np.float32).copy()
    base[:, 9:] = 0.0
    base[:, : len(CAP)] += delta * gain[leads]
    return constrain(base)[:, : len(CAP)]


def _score_band(pred: np.ndarray, truth: np.ndarray) -> dict:
    err = truth - pred
    mae = np.nanmean(np.abs(err), axis=0, dtype=np.float64)
    rmse = np.sqrt(np.nanmean(err * err, axis=0, dtype=np.float64))
    bias = np.nanmean(err, axis=0, dtype=np.float64)
    cnt = np.isfinite(err).sum(axis=0)
    return {
        name: {
            "n": int(cnt[j]),
            "mae": round(float(mae[j]), 5),
            "rmse": round(float(rmse[j]), 5),
            "bias": round(float(bias[j]), 5),
        }
        for j, name in enumerate(NAMES)
    }


def _bootstrap_mae_diff(err_a: np.ndarray, err_b: np.ndarray, weeks: np.ndarray, reps: int = 800, seed: int = 2026) -> list[float]:
    ok = np.isfinite(err_a) & np.isfinite(err_b)
    if ok.sum() < 100:
        return [0.0, 0.0]
    w = weeks[ok]
    d = np.abs(err_a[ok]) - np.abs(err_b[ok])
    uniq = np.unique(w)
    if len(uniq) < 4:
        return [0.0, 0.0]
    wmap = np.searchsorted(uniq, w)
    n_w = len(uniq)
    da = np.bincount(wmap, weights=d.astype(np.float64), minlength=n_w)
    cnt = np.bincount(wmap, minlength=n_w).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_w, size=(reps, n_w))
    means = da[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 5), round(float(hi), 5)]


def freeze_selection() -> Path:
    _, dev_path, _ = _data_paths()
    meta_dv, x_dv, y_dv, valid_dv = examples(dev_path, True, 1)
    if meta_dv["end"] > parse_date("2026-01-01"):
        raise ValueError("Invalid dev period for freeze")

    device = training_device()
    models, metas, files = [], [], {}
    for mi in range(1, len(SEEDS) + 1):
        p = OUT_ROOT / f"resp-{mi}.pt"
        m, meta = _load_member(p, device)
        models.append(m)
        metas.append(meta)
        files[p.name] = _sha(p)

    delta_v2 = _ensemble_delta(models, x_dv, device)
    gain, report = select(x_dv, y_dv, valid_dv, delta_v2)
    gain_path = OUT_ROOT / "gain.npy"
    np.save(gain_path, gain.astype(np.float32))
    files["gain.npy"] = _sha(gain_path)

    # Also evaluate live v2a residual on 2025 dev for reference.
    v2a = SurfaceResponse.load(RELEASE_V2A / "residual.pt")
    pred_v2a = _apply_gain_constrained(x_dv, v2a.predict(x_dv), v2a.gain)
    pred_v2 = _apply_gain_constrained(x_dv, delta_v2, gain)
    dev_summary = {
        "v2a_live": _score_band(pred_v2a, y_dv),
        "v2_candidate": _score_band(pred_v2, y_dv),
    }

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SurfaceResNet-v2-3seed-EMA",
        "files": files,
        "source_sha256": {
            "train_response_v2.py": _sha(Path(__file__)),
            "surface_response.py": _sha(Path(__file__).with_name("surface_response.py")),
        },
        "members": metas,
        "scores_2025": report,
        "dev_summary": dev_summary,
        "chronology": "train=2020-2024 (stride=3), dev=2025, test=2026 (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN SurfaceResponse-v2 selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen SurfaceResponse-v2 artifact changed: {fn}")

    _, _, test_path = _data_paths()
    meta_te, x_te, y_te, valid_te = _load_test_2026(test_path)

    device = training_device()
    models = [_load_member(OUT_ROOT / f"resp-{mi}.pt", device)[0] for mi in range(1, len(SEEDS) + 1)]
    gain = np.load(OUT_ROOT / "gain.npy", allow_pickle=False).astype(np.float32)
    delta_v2 = _ensemble_delta(models, x_te, device)

    v2a = SurfaceResponse.load(RELEASE_V2A / "residual.pt")
    delta_v2a = v2a.predict(x_te)

    zero_gain = np.zeros((HORIZON + 1, len(CAP)), dtype=np.float32)
    pred_base = _apply_gain_constrained(x_te, np.zeros_like(delta_v2), zero_gain)
    pred_v2a = _apply_gain_constrained(x_te, delta_v2a, v2a.gain)
    pred_v2 = _apply_gain_constrained(x_te, delta_v2, gain)

    leads = x_te[:, 25]
    weeks = valid_te // 168
    bands = list(GROUPS) + [(1, HORIZON)]
    scores = {}
    for lo, hi in bands:
        mask = (leads >= lo) & (leads <= hi)
        key = f"{lo}-{hi}"
        scores[key] = {
            "raw_base": _score_band(pred_base[mask], y_te[mask]),
            "v2a_live": _score_band(pred_v2a[mask], y_te[mask]),
            "v2_candidate": _score_band(pred_v2[mask], y_te[mask]),
        }

    overall = scores[f"1-{HORIZON}"]
    ci_overall = {
        NAMES[j]: _bootstrap_mae_diff(y_te[:, j] - pred_v2[:, j], y_te[:, j] - pred_v2a[:, j], weeks)
        for j in range(len(CAP))
    }

    mae_base = np.array([overall["raw_base"][n]["mae"] for n in NAMES])
    mae_v2a = np.array([overall["v2a_live"][n]["mae"] for n in NAMES])
    mae_v2 = np.array([overall["v2_candidate"][n]["mae"] for n in NAMES])
    rmse_v2a = np.array([overall["v2a_live"][n]["rmse"] for n in NAMES])
    rmse_v2 = np.array([overall["v2_candidate"][n]["rmse"] for n in NAMES])

    gate_checks = {
        "overall_mae_no_regression_any_channel": bool(np.all(mae_v2 <= mae_v2a + 0.002 * mae_base)),
        "core_temp_dew_wind_mslp_mean_mae_better": bool(
            np.mean(mae_v2[list(CORE_CHANNELS)] / mae_base[list(CORE_CHANNELS)])
            < np.mean(mae_v2a[list(CORE_CHANNELS)] / mae_base[list(CORE_CHANNELS)])
        ),
        "no_rmse_regression_gt_02pct": bool(np.all(rmse_v2 <= rmse_v2a * 1.002)),
        "at_least_3_core_channels_improved": bool(
            int(np.sum(mae_v2[list(CORE5_CHANNELS)] < mae_v2a[list(CORE5_CHANNELS)])) >= 3
        ),
    }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(valid_te.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": receipt["files"],
        "selection_sha256": _sha(sel_path),
        "source": meta_te,
        "pairs": int(len(valid_te)),
        "weeks": int(len(np.unique(weeks))),
        "gate_checks": gate_checks,
        "ci95_overall_v2_minus_v2a": ci_overall,
        "scores": scores,
    }
    for out_name in ("verification_2026.json", "verification.json"):
        (OUT_ROOT / out_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    out = OUT_ROOT / "verification_2026.json"
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", out, report["approved"], gate_checks)
    for n in NAMES:
        LOG.info(
            "Overall %-12s base=%.4f v2a=%.4f v2=%.4f (ci=%s) rmse %.4f->%.4f",
            n,
            overall["raw_base"][n]["mae"],
            overall["v2a_live"][n]["mae"],
            overall["v2_candidate"][n]["mae"],
            ci_overall[n],
            overall["v2a_live"][n]["rmse"],
            overall["v2_candidate"][n]["rmse"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=18000)
    pt.add_argument("--batch", type=int, default=1536)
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
