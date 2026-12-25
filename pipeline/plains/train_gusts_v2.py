"""Train, freeze & verify GustNet-v2 (3-seed residual MLP + EMA hourly peak gust ensemble).

Uses the exact same observation-only strict18/hydro (2020-2024) train, blend/hydro (2025)
dev, and blend/test_hydro (2026) holdout + ASOS 1-minute verified maxima as train_gusts.py.
Zero HRRR, NWP, reanalysis, or USCRN inputs.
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
from torch.nn import functional as F

from . import seasonal
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .coverage import HORIZON
from .gusts import (
    BINS,
    CUTOFFS,
    IDENTITY,
    PRODUCTS,
    THRESHOLDS,
    GustModel,
    fields,
    redistribute,
)
from .observations import KT_MPH
from .precip_cases import WIDTH
from .train_gusts import (
    BANDS,
    SPLIT,
    TEST,
    Observed,
    compare,
    eligible,
    examples,
    reference,
    tune_tails,
)
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w3_gusts_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
V2_VERSION = "gust-res-v2-1"
SEEDS = (4101, 4202, 4303)
EXTRA_FEATURES = 8


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def augment_features(x: np.ndarray) -> np.ndarray:
    """Append 8 deterministic physical wind/lead features derived strictly from x."""
    xf = np.asarray(x, dtype=np.float32)
    speed = xf[:, 4]
    gust = xf[:, 5]
    lead = xf[:, 25]
    gust_excess = np.clip(gust - speed, -30.0, 80.0)
    speed_sq = np.clip((speed * speed) / 100.0, 0.0, 100.0)
    sqrt_lead = np.sqrt(np.maximum(lead, 1.0))
    log_lead = np.log1p(np.maximum(lead, 0.0))
    dew_dep = np.clip(xf[:, 0] - xf[:, 1], -20.0, 80.0)
    vec_mag = np.clip(np.hypot(xf[:, 2], xf[:, 3]), 0.0, 100.0)
    gust_ratio = np.clip(gust / np.maximum(speed, 1.0), 0.0, 5.0)
    p_anom = np.clip(xf[:, 6] - xf[:, 34], -40.0, 40.0)
    return np.column_stack((xf, gust_excess, speed_sq, sqrt_lead, log_lead, dew_dep, vec_mag, gust_ratio, p_anom)).astype(np.float32)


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


class GustResNet(nn.Module):
    """Pre-LayerNorm residual network predicting corrections to the heavy-tailed gust prior."""

    def __init__(self, raw_inputs: int = WIDTH, dim: int = 128, blocks: int = 3, dropout: float = 0.10) -> None:
        super().__init__()
        self.raw_inputs = raw_inputs
        self.in_dim = raw_inputs + EXTRA_FEATURES
        self.dim = dim
        self.blocks = blocks
        self.register_buffer("center", torch.zeros(self.in_dim))
        self.register_buffer("scale", torch.ones(self.in_dim))
        self.register_buffer("bins", torch.arange(BINS, dtype=torch.float32), persistent=False)
        self.proj = nn.Linear(self.in_dim, dim)
        self.res = nn.ModuleList(_ResBlock(dim, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, BINS))

    def _prior(self, raw_x: Tensor) -> Tensor:
        center = (1.02 * raw_x[:, 4] + 0.41 * raw_x[:, 5] + 1.8) / KT_MPH
        width = 1.5 + 0.061 * center + 0.75 * torch.sqrt(raw_x[:, 25].clamp_min(1.0))
        r = (self.bins - center[:, None]) / width[:, None]
        return -2.5 * torch.log1p(0.25 * r.square())

    def forward(self, raw_x: Tensor, aug_x: Tensor) -> Tensor:
        h = self.proj(((aug_x - self.center) / self.scale).clamp(-6.0, 6.0))
        for blk in self.res:
            h = blk(h)
        return self.head(h) + self._prior(raw_x)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


@torch.inference_mode()
def _predict_pdf(model: GustResNet, x: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    pdf = np.empty((len(x), BINS), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, i + batch_size)
        raw_np = x[sl].astype(np.float32, copy=False)
        aug_np = augment_features(raw_np)
        logits = model(torch.from_numpy(raw_np).to(device), torch.from_numpy(aug_np).to(device))
        pdf[sl] = logits.softmax(dim=1).cpu().numpy()
    return pdf


@torch.inference_mode()
def _dev_objective(model: GustResNet, dev: Observed, device: torch.device) -> tuple[float, float, float]:
    """Compute ordinal CRPS + 40/50 mph tail Brier objective strictly on 2025 dev."""
    pdf = _predict_pdf(model, dev.x, device)
    cdf = pdf.cumsum(axis=1)
    truth = np.rint(dev.peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    err = cdf - (np.arange(BINS)[None, :] >= truth[:, None]).astype(np.float32)
    crps = float(np.square(err).sum(axis=1).mean(dtype=np.float64))
    tails = float(np.square(err[:, [c - 1 for c in CUTOFFS]]).sum(axis=1).mean(dtype=np.float64))
    return crps + 5.0 * tails, crps, tails


def _save_member(model: GustResNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V2_VERSION,
            "raw_inputs": model.raw_inputs,
            "dim": model.dim,
            "blocks": model.blocks,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def _load_member(path: Path, device: torch.device) -> tuple[GustResNet, dict]:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != V2_VERSION:
        raise ValueError(f"Unexpected GustResNet version: {obj.get('version')}")
    model = GustResNet(raw_inputs=obj["raw_inputs"], dim=obj["dim"], blocks=obj["blocks"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


def _data_paths() -> tuple[Path, Path, Path]:
    base = ROOT / "training"
    return (
        base / "strict18" / "hydro",
        base / "blend" / "hydro",
        base / "blend" / "test_hydro",
    )


def train_all(steps: int = 18000, batch_size: int = 1024, ema_decay: float = 0.998) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, _ = _data_paths()
    train_data, _ = examples(train_path)
    if train_data.source["end"] > SPLIT:
        raise ValueError("Training data overlap development")
    dev_data, _ = examples(dev_path, selection=True)
    if dev_data.source["start"] < SPLIT or dev_data.source["end"] > TEST:
        raise ValueError("Unexpected development period")

    device = training_device()
    budget = TrainingBudget()
    y_all = np.rint(train_data.peak / KT_MPH).astype(np.int64).clip(0, BINS - 1)
    ordinal = torch.arange(BINS, device=device)
    tail_idx = [c - 1 for c in CUTOFFS]
    check_every = 1500
    log_path = OUT_ROOT / "scores.jsonl"

    for mi, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = GustResNet(WIDTH, dim=128, blocks=3, dropout=0.10)
        sample_raw = train_data.x[rng.choice(len(train_data.x), size=min(50000, len(train_data.x)))]
        sample_aug = torch.from_numpy(augment_features(sample_raw))
        model.center.copy_(sample_aug.mean(0))
        model.scale.copy_(sample_aug.std(0).clamp_min(0.01))
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.02)

        best_obj, best_step, best_tag = float("inf"), 0, "raw"
        ckpt = OUT_ROOT / f"gust-{mi}.pt"
        t0 = time.time()
        last_s = 0.0
        losses = []

        for step in range(1, steps + 1):
            budget.yield_capacity()
            thermal_backoff(last_s)
            ts = time.time()
            idx = rng.integers(len(train_data.x), size=batch_size)
            raw_np = train_data.x[idx].astype(np.float32)
            aug_np = augment_features(raw_np)
            raw_t = torch.from_numpy(raw_np).to(device)
            aug_t = torch.from_numpy(aug_np).to(device)
            truth = torch.from_numpy(y_all[idx]).to(device)

            warm = min(1.0, step / 300.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            logits = model(raw_t, aug_t)
            cdf = logits.softmax(dim=1).cumsum(dim=1)
            err = cdf - (ordinal >= truth[:, None]).float()
            crps = err.square().sum(dim=1).mean()
            tails = err[:, tail_idx].square().sum(dim=1).mean()
            loss = F.cross_entropy(logits, truth) + 0.35 * crps + 1.5 * tails
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, ema_decay if step > 400 else 0.96)
            losses.append(float(loss.detach()))
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                obj_r, crps_r, tail_r = _dev_objective(model, dev_data, device)
                obj_e, crps_e, tail_e = _dev_objective(ema, dev_data, device)
                (obj, crps_d, tail_d, net, tag) = (
                    (obj_e, crps_e, tail_e, ema, "ema")
                    if obj_e <= obj_r
                    else (obj_r, crps_r, tail_r, model, "raw")
                )
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mi, "seed": seed, "step": step,
                        "train_loss": round(float(np.mean(losses)), 5),
                        "dev_raw": round(obj_r, 6), "dev_ema": round(obj_e, 6),
                        "dev_crps": round(crps_d, 6), "dev_tail": round(tail_d, 6),
                        "tag": tag, "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                if obj < best_obj:
                    best_obj, best_step, best_tag = obj, step, tag
                    _save_member(net, ckpt, {
                        "member": mi,
                        "seed": seed,
                        "steps": steps,
                        "best_step": best_step,
                        "best_tag": best_tag,
                        "best_dev_obj": best_obj,
                        "best_dev_crps": crps_d,
                        "best_dev_tail": tail_d,
                        "samples": len(train_data.x),
                        "sites": int(len(np.unique(train_data.station))),
                        "train": train_data.source,
                        "dev": dev_data.source,
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "GustNet-v2 m%d %d/%d loss=%.4f raw=%.5f ema=%.5f best=%.5f@%d(%s) crps=%.5f tail=%.5f (%.1fs)",
                    mi, step, steps, float(np.mean(losses)), obj_r, obj_e, best_obj, best_step, best_tag,
                    crps_d, tail_d, time.time() - t0,
                )
                losses = []


def _ensemble_pdf(models: list[GustResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    acc = np.zeros((len(x), BINS), dtype=np.float64)
    for m in models:
        acc += _predict_pdf(m, x, device)
    acc /= len(models)
    return (acc / acc.sum(axis=1, keepdims=True).clip(1e-20)).astype(np.float32)


def _score_predictions(data: Observed, prediction: np.ndarray, history: np.ndarray) -> dict:
    baseline = history[seasonal.slot(data.valid), data.station]
    groups = {}
    for lo, hi in BANDS:
        use = (data.lead >= lo) & (data.lead <= hi)
        groups[f"{lo}-{hi}"] = compare(data, prediction, baseline, use)
    return {"groups": groups}


def freeze_selection() -> Path:
    train_path, dev_path, _ = _data_paths()
    train_data, labels = examples(train_path)
    history = reference(labels, train_data.source["start"])
    del train_data, labels
    dev_data, _ = examples(dev_path, selection=True)
    if dev_data.source["start"] < SPLIT or dev_data.source["end"] > TEST:
        raise ValueError("Invalid development period for freeze")

    device = training_device()
    models, metas, files = [], [], {}
    for mi in range(1, len(SEEDS) + 1):
        p = OUT_ROOT / f"gust-{mi}.pt"
        m, meta = _load_member(p, device)
        models.append(m)
        metas.append(meta)
        files[p.name] = _sha(p)

    pdf = _ensemble_pdf(models, dev_data.x, device)
    raw_fields = fields(pdf)
    co, cv = tune_tails(dev_data, raw_fields)
    cal_fields = fields(redistribute(pdf, co)) if not np.array_equal(co, IDENTITY) else raw_fields
    dev_v2 = _score_predictions(dev_data, cal_fields, history)
    v2a = GustModel.load(RELEASE_V2A / "gusts.pt")
    dev_v2a = _score_predictions(dev_data, v2a.predict(dev_data.x), history)
    products = eligible(dev_v2["groups"])

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "GustResNet-v2-3seed-EMA",
        "files": files,
        "source_sha256": {
            "train_gusts_v2.py": _sha(Path(__file__)),
            "gusts.py": _sha(Path(__file__).with_name("gusts.py")),
        },
        "members": metas,
        "tails": co.tolist(),
        "tail_development": cv,
        "products": products,
        "dev_v2": dev_v2["groups"],
        "dev_v2a": dev_v2a["groups"],
        "chronology": "train=2020-2024, dev=2025, test=2026 (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN GustNet-v2 selection.json SHA-256: %s (products=%s, tails=%s)", _sha(sel_path), products, co.tolist())
    return sel_path


def _bootstrap_diff(err_a: np.ndarray, err_b: np.ndarray, weeks: np.ndarray, reps: int = 1000, seed: int = 2026) -> list[float]:
    uniq = np.unique(weeks)
    if len(uniq) < 4:
        return [0.0, 0.0]
    wmap = np.searchsorted(uniq, weeks)
    n_w = len(uniq)
    da = np.bincount(wmap, weights=(err_a - err_b).astype(np.float64), minlength=n_w)
    cnt = np.bincount(wmap, minlength=n_w).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_w, size=(reps, n_w))
    means = da[idx].sum(axis=1) / np.maximum(cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 6), round(float(hi), 6)]


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen GustNet-v2 artifact changed: {fn}")

    train_path, _, test_path = _data_paths()
    train_data, labels = examples(train_path)
    history = reference(labels, train_data.source["start"])
    del train_data, labels
    test_data, _ = examples(test_path, selection=False)
    if test_data.source["start"] < TEST:
        raise ValueError("Invalid independent verification period")

    device = training_device()
    models = [_load_member(OUT_ROOT / f"gust-{mi}.pt", device)[0] for mi in range(1, len(SEEDS) + 1)]
    co = np.asarray(receipt["tails"], dtype=np.float32)
    pdf = _ensemble_pdf(models, test_data.x, device)
    pred_v2 = fields(redistribute(pdf, co)) if not np.array_equal(co, IDENTITY) else fields(pdf)

    v2a = GustModel.load(RELEASE_V2A / "gusts.pt")
    pred_v2a = v2a.predict(test_data.x)

    sc_v2 = _score_predictions(test_data, pred_v2, history)["groups"]
    sc_v2a = _score_predictions(test_data, pred_v2a, history)["groups"]
    weeks = test_data.valid // 168

    ci_by_band = {}
    for lo, hi in BANDS:
        key = f"{lo}-{hi}"
        use = (test_data.lead >= lo) & (test_data.lead <= hi)
        tr = test_data.peak[use]
        w = weeks[use]
        p2, pa = pred_v2[use], pred_v2a[use]
        pb50_2 = np.maximum(0.5 * (tr - p2[:, 0]), -0.5 * (tr - p2[:, 0]))
        pb50_a = np.maximum(0.5 * (tr - pa[:, 0]), -0.5 * (tr - pa[:, 0]))
        pb90_2 = np.maximum(0.9 * (tr - p2[:, 1]), -0.1 * (tr - p2[:, 1]))
        pb90_a = np.maximum(0.9 * (tr - pa[:, 1]), -0.1 * (tr - pa[:, 1]))
        b40_2 = ((tr >= 40) - p2[:, 2]) ** 2
        b40_a = ((tr >= 40) - pa[:, 2]) ** 2
        b50_2 = ((tr >= 50) - p2[:, 3]) ** 2
        b50_a = ((tr >= 50) - pa[:, 3]) ** 2
        ci_by_band[key] = {
            "q50_pinball_v2_minus_v2a": _bootstrap_diff(pb50_2, pb50_a, w),
            "q90_pinball_v2_minus_v2a": _bootstrap_diff(pb90_2, pb90_a, w),
            "gust40_brier_v2_minus_v2a": _bootstrap_diff(b40_2, b40_a, w),
            "gust50_brier_v2_minus_v2a": _bootstrap_diff(b50_2, b50_a, w),
        }

    band_keys = [f"{lo}-{hi}" for lo, hi in BANDS]
    p50, p90, p40, p50t = PRODUCTS
    gate_checks = {
        "q50_pinball_and_mae_better_all_bands": all(
            sc_v2[k][p50]["pinball"] < sc_v2a[k][p50]["pinball"]
            and sc_v2[k][p50]["mae"] < sc_v2a[k][p50]["mae"]
            for k in band_keys
        ) and abs(sc_v2[band_keys[-1]][p50]["coverage"] - 0.5) <= 0.05,
        "q90_pinball_better_all_bands": all(
            sc_v2[k][p90]["pinball"] < sc_v2a[k][p90]["pinball"]
            for k in band_keys
        ) and abs(sc_v2[band_keys[-1]][p90]["coverage"] - 0.9) <= 0.05,
        "gust40_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v2[band_keys[-1]][p40]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p40]["brier_skill"] or -1)
            and all(
                (sc_v2[k][p40]["brier_skill"] or -1) >= (sc_v2a[k][p40]["brier_skill"] or -1) - 0.002
                for k in band_keys
            )
        ),
        "gust50_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v2[band_keys[-1]][p50t]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p50t]["brier_skill"] or -1)
            and all(
                (sc_v2[k][p50t]["brier_skill"] or -1) >= (sc_v2a[k][p50t]["brier_skill"] or -1) - 0.002
                for k in band_keys
            )
        ),
        "all_4_products_eligible_2026": set(eligible(sc_v2)) == set(PRODUCTS),
    }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "selection_sha256": _sha(sel_path),
        "samples": int(len(test_data.x)),
        "sites": int(len(np.unique(test_data.station))),
        "weeks": int(len(np.unique(weeks))),
        "gate_checks": gate_checks,
        "eligible_v2": eligible(sc_v2),
        "eligible_v2a": eligible(sc_v2a),
        "v2": sc_v2,
        "v2a": sc_v2a,
        "ci95": ci_by_band,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", out, report["approved"], gate_checks)
    for k in band_keys:
        g2, ga = sc_v2[k], sc_v2a[k]
        LOG.info(
            "F%s | q50 pb %.4f->%.4f mae %.3f->%.3f cov=%.3f | q90 pb %.4f->%.4f cov=%.3f | >=40 bs %.4f->%.4f | >=50 bs %.4f->%.4f",
            k,
            ga[p50]["pinball"], g2[p50]["pinball"], ga[p50]["mae"], g2[p50]["mae"], g2[p50]["coverage"],
            ga[p90]["pinball"], g2[p90]["pinball"], g2[p90]["coverage"],
            ga[p40]["brier_skill"], g2[p40]["brier_skill"],
            ga[p50t]["brier_skill"], g2[p50t]["brier_skill"],
        )
    return out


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
