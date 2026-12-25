"""Train, freeze & verify PhaseNet-v2 (3-seed residual MLP + EMA precipitation phase).

Improves on fart-conus-v2a's single 2-layer SiLU precipitation-phase network by:
  1. Keeping the exact same observation-only regularized logistic baseline (wet, mix,
     pure snow) fitted strictly on 2020-2024 strict18/hydro.
  2. Training a 3-seed pre-LayerNorm residual ensemble with EMA weights and cosine LR
     predicting bounded [-3, 3] residual logit deltas over the logistic baseline.
  3. Fitting per-component gain in [0, 1] strictly on 2025 dev (blend/hydro) before
     verifying on untouched 2026 holdout (blend/test_hydro) vs v2a phase.npz base.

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
from scipy.special import expit
from torch import Tensor, nn
from torch.nn import functional as F

from . import freezing
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .evaluation import brier
from .phase import NAMES, Phase, encode, probabilities
from .precip_cases import Cases
from .train_phase import CONTROL, Examples, calculate, months
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w6_phase_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
V2_VERSION = "phase-res-v2-1"
SEEDS = (8101, 8202, 8303)
IN_DIM = freezing.WIDTH
FORECAST_BANDS = ((1, 3), (4, 12), (13, 24), (25, 48), (49, 60))
ALL_BANDS = (*FORECAST_BANDS, (1, 60))


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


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


class PhaseResNet(nn.Module):
    """Pre-LayerNorm residual network predicting bounded [-3, 3] logit deltas for (wet, mix, snow)."""

    def __init__(self, in_dim: int = IN_DIM, dim: int = 128, blocks: int = 3, dropout: float = 0.12) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.blocks = blocks
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.proj = nn.Linear(in_dim, dim)
        self.res = nn.ModuleList(_ResBlock(dim, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3))

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj(((x - self.center) / self.scale).clamp(-6.0, 6.0))
        for blk in self.res:
            h = blk(h)
        return 3.0 * torch.tanh(self.head(h) / 3.0)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _save_member(model: PhaseResNet, path: Path, meta: dict) -> None:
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


def _load_member(path: Path, device: torch.device) -> tuple[PhaseResNet, dict]:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != V2_VERSION:
        raise ValueError(f"Unexpected PhaseResNet version: {obj.get('version')}")
    model = PhaseResNet(in_dim=obj["in_dim"], dim=obj["dim"], blocks=obj["blocks"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


def _data_paths() -> tuple[Path, Path, Path]:
    base = ROOT / "training"
    return (
        base / "strict18" / "hydro",
        base / "blend" / "hydro",
        base / "blend" / "test_hydro",
    )


def _fit_baseline(sample: Examples, budget: TrainingBudget) -> np.ndarray:
    x, y = sample.x, sample.target
    if min(np.bincount(y, minlength=4)) < 1000:
        raise ValueError("Insufficient precipitation type reports")
    wet = y > 0
    mix = y == 3
    pure = (y == 1) | (y == 2)
    rows = np.ones(len(y), bool)
    labels = np.column_stack((wet, mix, y == 2)).astype(np.float32)
    regression = []
    for j, (ok, penalty) in enumerate(((rows, 0.001), (wet, 0.006), (pure, 0.001))):
        budget.yield_capacity()
        regression.append(freezing.coefficients(x[ok], labels[ok, j], penalty, CONTROL if j == 0 else 1))
    return np.stack(regression).astype(np.float32)


def _targets_and_weights(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wet = y > 0
    mix = y == 3
    pure = (y == 1) | (y == 2)
    labels = np.column_stack((wet, mix, y == 2)).astype(np.float32)
    weights = np.column_stack((np.where(wet, 1.0, float(CONTROL)), 10.0 * wet, 4.0 * pure)).astype(np.float32)
    return labels, weights


@torch.inference_mode()
def _predict_delta(model: PhaseResNet, x: np.ndarray, device: torch.device, batch_size: int = 32768) -> np.ndarray:
    model.eval()
    out = np.empty((len(x), 3), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, min(i + batch_size, len(x)))
        xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32)).to(device)
        out[sl] = model(xb).cpu().numpy()
    return out


def _ensemble_delta(models: list[PhaseResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    acc = np.zeros((len(x), 3), dtype=np.float64)
    for m in models:
        acc += _predict_delta(m, x, device)
    return (acc / len(models)).astype(np.float32)


def _dev_weighted_logloss(
    model: PhaseResNet, x: np.ndarray, prior: np.ndarray, labels: np.ndarray, weights: np.ndarray, device: torch.device
) -> tuple[float, list[float]]:
    # Accumulate float64 strictly on CPU/NumPy (MPS does not support float64).
    logits = (prior + _predict_delta(model, x, device)).astype(np.float64)
    y = labels.astype(np.float64)
    w = weights.astype(np.float64)
    bce = np.logaddexp(0.0, logits) - y * logits
    num = (bce * w).sum(axis=0)
    den = np.maximum(w.sum(axis=0), 1.0)
    per_head = num / den
    return float((bce * w).sum() / max(w.sum(), 1.0)), [round(float(v), 6) for v in per_head]


def train_all(steps: int = 16000, batch_size: int = 2048, ema_decay: float = 0.998) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, _ = _data_paths()
    historical = Cases(train_path)
    dev = Cases(dev_path, selection=True)
    if historical.source["end"] > dev.source["start"]:
        raise ValueError("Overlapping training and selection reports")

    budget = TrainingBudget()
    tr = Examples.load(historical, fit=True)
    dv = Examples.load(dev, fit=False)
    baseline = _fit_baseline(tr, budget)
    np.save(OUT_ROOT / "baseline.npy", baseline)

    prior_tr = (tr.x @ baseline[:, 1:].T + baseline[:, 0]).astype(np.float32)
    labels_tr, weights_tr = _targets_and_weights(tr.target)
    prior_dv = (dv.x @ baseline[:, 1:].T + baseline[:, 0]).astype(np.float32)
    labels_dv, weights_dv = _targets_and_weights(dv.target)

    # Fixed 200k-row stratified/random dev subsample for fast intermediate monitoring.
    rng_dv = np.random.default_rng(8001)
    n_sub = min(len(dv.x), 200000)
    sub_idx = rng_dv.choice(len(dv.x), size=n_sub, replace=False) if len(dv.x) > n_sub else np.arange(len(dv.x))
    x_dv_sub = dv.x[sub_idx]
    prior_dv_sub = prior_dv[sub_idx]
    labels_dv_sub = labels_dv[sub_idx]
    weights_dv_sub = weights_dv[sub_idx]

    device = training_device()
    x_tr_t = torch.from_numpy(tr.x).to(device)
    prior_tr_t = torch.from_numpy(prior_tr).to(device)
    labels_tr_t = torch.from_numpy(labels_tr).to(device)
    weights_tr_t = torch.from_numpy(weights_tr).to(device)

    center_np = tr.x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale_np = tr.x.std(axis=0, dtype=np.float64).clip(min=1e-4).astype(np.float32)
    LOG.info(
        "PhaseNet-v2 train=%d dev=%d (sub=%d) in_dim=%d device=%s",
        len(tr.x), len(dv.x), len(sub_idx), IN_DIM, device.type,
    )

    check_every = 1500
    log_path = OUT_ROOT / "scores.jsonl"

    for mi, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = PhaseResNet(in_dim=IN_DIM, dim=128, blocks=3, dropout=0.12)
        model.center.copy_(torch.from_numpy(center_np))
        model.scale.copy_(torch.from_numpy(scale_np))
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.025)

        best_loss, best_step, best_tag = float("inf"), 0, "raw"
        ckpt = OUT_ROOT / f"phase-{mi}.pt"
        t0 = time.time()
        last_s = 0.0
        losses = []

        for step in range(1, steps + 1):
            budget.yield_capacity()
            thermal_backoff(last_s)
            ts = time.time()
            idx = torch.from_numpy(rng.integers(0, len(tr.x), size=batch_size, dtype=np.int32)).to(device)
            xb = x_tr_t.index_select(0, idx)
            pb = prior_tr_t.index_select(0, idx)
            yb = labels_tr_t.index_select(0, idx)
            wb = weights_tr_t.index_select(0, idx)

            warm = min(1.0, step / 300.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            delta = model(xb)
            loss = (
                F.binary_cross_entropy_with_logits(pb + delta, yb, weight=wb)
                + 0.002 * delta.square().mean()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, ema_decay if step > 400 else 0.96)
            losses.append(float(loss.detach()))
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                lr_val, heads_r = _dev_weighted_logloss(
                    model, x_dv_sub, prior_dv_sub, labels_dv_sub, weights_dv_sub, device
                )
                le_val, heads_e = _dev_weighted_logloss(
                    ema, x_dv_sub, prior_dv_sub, labels_dv_sub, weights_dv_sub, device
                )
                val, heads, net, tag = (
                    (le_val, heads_e, ema, "ema") if le_val <= lr_val else (lr_val, heads_r, model, "raw")
                )
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mi, "seed": seed, "step": step,
                        "train_loss": round(float(np.mean(losses)), 5),
                        "dev_raw": round(lr_val, 6), "dev_ema": round(le_val, 6),
                        "heads": heads, "tag": tag, "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                if val < best_loss:
                    best_loss, best_step, best_tag = val, step, tag
                    _save_member(net, ckpt, {
                        "member": mi, "seed": seed, "steps": steps,
                        "best_step": best_step, "best_tag": best_tag,
                        "best_dev_loss": best_loss, "heads": heads,
                        "train_rows": int(len(tr.x)), "dev_rows": int(len(dv.x)),
                        "train_source": historical.source, "dev_source": dev.source,
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "PhaseNet-v2 m%d %d/%d loss=%.4f raw=%.5f ema=%.5f best=%.5f@%d(%s) heads=%s (%.1fs)",
                    mi, step, steps, float(np.mean(losses)), lr_val, le_val, best_loss, best_step, best_tag,
                    heads, time.time() - t0,
                )
                losses = []


def _summarize_bands(probs: np.ndarray, sample: Examples, seasonal: np.ndarray) -> dict:
    packed = encode(probs)
    p = packed.astype(np.float64) / 1000.0
    truth = sample.target
    reference = seasonal[months(sample.valid), sample.site]
    out = {}
    for lo, hi in ALL_BANDS:
        m = (sample.lead >= lo) & (sample.lead <= hi)
        key = f"{lo}-{hi}"
        pm = p[m]
        ref = reference[m]
        val = sample.valid[m]
        y = truth[m]
        active = y > 0
        mode = pm.argmax(1) + 1
        detail = {name: brier(pm[:, j], y == j + 1, ref[:, j], val) for j, name in enumerate(NAMES)}
        reported = int(active.sum())
        correct = int((active & (mode == y)).sum())
        out[key] = {
            **detail,
            "any": brier(pm.sum(1), active, ref.sum(1), val),
            "reported": reported,
            "correct": correct,
            "accuracy": round(float(correct / max(reported, 1)), 6),
        }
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
    return [round(float(lo), 8), round(float(hi), 8)]


def freeze_selection() -> Path:
    _, dev_path, _ = _data_paths()
    dv = Examples.load(Cases(dev_path, selection=True), fit=False)
    baseline = np.load(OUT_ROOT / "baseline.npy", allow_pickle=False).astype(np.float32)
    device = training_device()
    models, metas, files = [], [], {}
    for mi in range(1, len(SEEDS) + 1):
        p = OUT_ROOT / f"phase-{mi}.pt"
        m, meta = _load_member(p, device)
        models.append(m)
        metas.append(meta)
        files[p.name] = _sha(p)
    files["baseline.npy"] = _sha(OUT_ROOT / "baseline.npy")

    prior_dv = (dv.x @ baseline[:, 1:].T + baseline[:, 0]).astype(np.float64)
    delta_dv = _ensemble_delta(models, dv.x, device).astype(np.float64)
    y = dv.target
    events = (y > 0, y == 3, y == 2)
    masks = (np.ones(len(y), bool), y > 0, (y == 1) | (y == 2))
    grid = np.linspace(0.0, 1.0, 21)
    gain = np.zeros(3, dtype=np.float32)
    for j, (event, keep) in enumerate(zip(events, masks, strict=True)):
        truth = event[keep].astype(np.float64)
        base_l = prior_dv[keep, j]
        chg_l = delta_dv[keep, j]
        ref_brier = float(np.mean((expit(base_l) - truth) ** 2))
        best_ll = float(np.mean(np.logaddexp(0.0, base_l) - truth * base_l))
        best_g = 0.0
        for g in grid:
            cand = base_l + g * chg_l
            ll = float(np.mean(np.logaddexp(0.0, cand) - truth * cand))
            br = float(np.mean((expit(cand) - truth) ** 2))
            if ll < best_ll and br < ref_brier:
                best_ll = ll
                best_g = float(g)
        gain[j] = best_g
        LOG.info("2025 dev head %d chosen gain=%.2f logloss=%.6f", j, best_g, best_ll)

    gain_path = OUT_ROOT / "gain.npy"
    np.save(gain_path, gain)
    files["gain.npy"] = _sha(gain_path)

    v2a = Phase.load(RELEASE_V2A / "phase.npz")
    seasonal = np.asarray(v2a.info["seasonal"], dtype=np.float64)
    p_v2 = probabilities((prior_dv + gain[None, :].astype(np.float64) * delta_dv).astype(np.float32))
    b_a, c_a = calculate(v2a, dv)
    p_v2a = probabilities(b_a + v2a.arrays[-1] * c_a)

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "PhaseResNet-v2-3seed-EMA",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "source_sha256": {
            "train_phase_v2.py": _sha(Path(__file__)),
            "phase.py": _sha(Path(__file__).with_name("phase.py")),
            "freezing.py": _sha(Path(__file__).with_name("freezing.py")),
        },
        "members": metas,
        "gain": gain.tolist(),
        "dev_v2": _summarize_bands(p_v2, dv, seasonal)["1-60"],
        "dev_v2a": _summarize_bands(p_v2a, dv, seasonal)["1-60"],
        "chronology": "train=2020-2024 (strict18/hydro), dev=2025 (blend/hydro), test=2026 (blend/test_hydro, untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN PhaseNet-v2 selection.json SHA-256: %s (gain=%s)", _sha(sel_path), gain.tolist())
    return sel_path


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen PhaseNet-v2 artifact changed: {fn}")

    _, dev_path, test_path = _data_paths()
    dev_cases = Cases(dev_path, selection=True)
    te_cases = Cases(test_path, selection=False)
    if dev_cases.source["end"] > te_cases.source["start"]:
        raise ValueError("Overlapping dev and 2026 test periods")

    te = Examples.load(te_cases, fit=False)
    baseline = np.load(OUT_ROOT / "baseline.npy", allow_pickle=False).astype(np.float32)
    gain = np.load(OUT_ROOT / "gain.npy", allow_pickle=False).astype(np.float32)
    device = training_device()
    models = [_load_member(OUT_ROOT / f"phase-{mi}.pt", device)[0] for mi in range(1, len(SEEDS) + 1)]
    v2a = Phase.load(RELEASE_V2A / "phase.npz")
    seasonal = np.asarray(v2a.info["seasonal"], dtype=np.float64)

    prior_te = (te.x @ baseline[:, 1:].T + baseline[:, 0]).astype(np.float64)
    delta_te = _ensemble_delta(models, te.x, device).astype(np.float64)
    p_v2 = probabilities((prior_te + gain[None, :].astype(np.float64) * delta_te).astype(np.float32))
    b_a, c_a = calculate(v2a, te)
    p_v2a = probabilities(b_a + v2a.arrays[-1] * c_a)

    sc_v2 = _summarize_bands(p_v2, te, seasonal)
    sc_v2a = _summarize_bands(p_v2a, te, seasonal)

    # Weekly block-bootstrap CIs on encoded probabilities matching _summarize_bands.
    q_v2 = encode(p_v2).astype(np.float64) / 1000.0
    q_v2a = encode(p_v2a).astype(np.float64) / 1000.0
    f_mask = te.lead >= 1
    weeks = te.valid[f_mask] // 168
    y = te.target[f_mask]
    ci_overall = {}
    for j, name in enumerate(NAMES):
        yt = (y == j + 1).astype(np.float64)
        ci_overall[name] = _bootstrap_diff(
            (q_v2[f_mask, j] - yt) ** 2,
            (q_v2a[f_mask, j] - yt) ** 2,
            weeks,
        )
    y_any = (y > 0).astype(np.float64)
    ci_overall["any"] = _bootstrap_diff(
        (q_v2[f_mask].sum(1) - y_any) ** 2,
        (q_v2a[f_mask].sum(1) - y_any) ** 2,
        weeks,
    )

    fcst_keys = [f"{lo}-{hi}" for lo, hi in FORECAST_BANDS]
    gate_checks = {
        "any_brier_lower_overall": (
            sc_v2["1-60"]["any"]["brier"] < sc_v2a["1-60"]["any"]["brier"]
            and ci_overall["any"][1] < 0.0
        ),
        "rain_and_snow_brier_lower_overall": (
            sc_v2["1-60"]["rain"]["brier"] < sc_v2a["1-60"]["rain"]["brier"]
            and sc_v2["1-60"]["snow"]["brier"] < sc_v2a["1-60"]["snow"]["brier"]
        ),
        "mix_brier_and_accuracy_preserved": (
            sc_v2["1-60"]["mix"]["brier"] <= sc_v2a["1-60"]["mix"]["brier"] * 1.005
            and sc_v2["1-60"]["accuracy"] >= sc_v2a["1-60"]["accuracy"] - 0.001
        ),
        "no_band_any_regression": all(
            sc_v2[k]["any"]["brier"] <= sc_v2a[k]["any"]["brier"] * 1.002 for k in fcst_keys
        ),
    }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(te.valid.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": receipt["files"],
        "selection_sha256": _sha(sel_path),
        "rows": int(len(te.x)),
        "weeks": int(len(np.unique(weeks))),
        "gain": gain.tolist(),
        "gate_checks": gate_checks,
        "ci95_overall_v2_minus_v2a": ci_overall,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for out_name in ("verification_2026.json", "verification.json"):
        (OUT_ROOT / out_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", OUT_ROOT / "verification_2026.json", report["approved"], gate_checks)
    for key in ("rain", "snow", "mix", "any"):
        g2, ga = sc_v2["1-60"][key], sc_v2a["1-60"][key]
        LOG.info(
            "Overall %-4s brier %.6f->%.6f skill %.4f->%.4f ci=%s",
            key, ga["brier"], g2["brier"], ga["skill"], g2["skill"], ci_overall[key],
        )
    LOG.info("Overall accuracy %.5f->%.5f", sc_v2a["1-60"]["accuracy"], sc_v2["1-60"]["accuracy"])
    return OUT_ROOT / "verification_2026.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=16000)
    pt.add_argument("--batch", type=int, default=2048)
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
