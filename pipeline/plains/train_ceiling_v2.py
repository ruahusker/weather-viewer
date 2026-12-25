"""Train, freeze & verify CeilingNet-v2 (3-seed residual MLP + EMA + ordinal CRPS).

Improves on fart-conus-v2a's single 2-layer tanh Ceiling network by:
  1. Training a 3-seed pre-LayerNorm residual ensemble with EMA weights and cosine LR.
  2. Combining cross-entropy with strictly proper ordinal CRPS (0.35 weight) matching
     the ordered ASOS ceiling height bins (0..12,000 ft, right-censored clear).
  3. Freezing selection.json strictly on 2025 dev (blend/sky.npy) before verifying on
     untouched 2026 holdout (blend/sky-test.npy) head-to-head vs v2a ceiling.npz.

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
from torch.nn import functional as F

from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .ceiling import HEIGHTS, N_INPUTS, SHAPES, Ceiling, category, median
from .train_ceiling import LAGS, inputs, load, truth
from .training import TrainingBudget

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w4_ceiling_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
V2_VERSION = "ceiling-res-v2-1"
SEEDS = (6101, 6202, 6303)
N_CLASSES = len(HEIGHTS)
CRPS_WEIGHT = 0.35
FORECAST_BANDS = tuple(LAGS[1:])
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


class CeilingResNet(nn.Module):
    """Pre-LayerNorm residual classifier over ordered ASOS ceiling height bins."""

    def __init__(self, in_dim: int = N_INPUTS, dim: int = 128, blocks: int = 3, dropout: float = 0.10) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.dim = dim
        self.blocks = blocks
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.proj = nn.Linear(in_dim, dim)
        self.res = nn.ModuleList(_ResBlock(dim, dropout) for _ in range(blocks))
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, N_CLASSES))

    def forward(self, x: Tensor) -> Tensor:
        h = self.proj(((x - self.center) / self.scale).clamp(-6.0, 6.0))
        for blk in self.res:
            h = blk(h)
        return self.head(h)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _save_member(model: CeilingResNet, path: Path, meta: dict) -> None:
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


def _load_member(path: Path, device: torch.device) -> tuple[CeilingResNet, dict]:
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj.get("version") != V2_VERSION:
        raise ValueError(f"Unexpected CeilingResNet version: {obj.get('version')}")
    model = CeilingResNet(in_dim=obj["in_dim"], dim=obj["dim"], blocks=obj["blocks"])
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), obj["meta"]


def _data_paths() -> tuple[Path, Path, Path]:
    base = ROOT / "training"
    return (
        base / "strict18" / "sky.npy",
        base / "blend" / "sky.npy",
        base / "blend" / "sky-test.npy",
    )


@torch.inference_mode()
def _predict_probs(model: CeilingResNet, x: np.ndarray, device: torch.device, batch_size: int = 16384) -> np.ndarray:
    model.eval()
    probs = np.empty((len(x), N_CLASSES), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, min(i + batch_size, len(x)))
        xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32)).to(device)
        probs[sl] = model(xb).softmax(dim=1).cpu().numpy()
    return probs


def _ensemble_probs(models: list[CeilingResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    acc = np.zeros((len(x), N_CLASSES), dtype=np.float64)
    for m in models:
        acc += _predict_probs(m, x, device)
    acc /= len(models)
    return (acc / acc.sum(axis=1, keepdims=True).clip(1e-20)).astype(np.float32)


def _v2a_probs(model: Ceiling, x: np.ndarray, batch_size: int = 32768) -> np.ndarray:
    out = np.empty((len(x), N_CLASSES), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, min(i + batch_size, len(x)))
        out[sl] = model.predict(x[sl])
    return out


def _per_row_metrics(probs: np.ndarray, y_cls: np.ndarray, y_ft: np.ndarray) -> dict[str, np.ndarray]:
    rows = np.arange(len(y_cls))
    p_true = np.clip(probs[rows, y_cls], 1e-7, 1.0)
    nll = -np.log(p_true).astype(np.float64)
    cdf = probs.cumsum(axis=1)
    y_cdf = (np.arange(N_CLASSES)[None, :] >= y_cls[:, None]).astype(np.float32)
    crps = np.square(cdf - y_cdf).sum(axis=1, dtype=np.float64)
    est_ft = median(probs).astype(np.float64)
    ae_ft = np.abs(est_ft - y_ft.astype(np.float64))
    p_lifr = probs[:, HEIGHTS < 500].sum(axis=1)
    p_ifr = probs[:, HEIGHTS < 1000].sum(axis=1)
    p_mvfr = probs[:, HEIGHTS < 3000].sum(axis=1)
    return {
        "nll": nll,
        "crps": crps,
        "ae_ft": ae_ft,
        "b_lifr": np.square(p_lifr - (y_ft < 500).astype(np.float64)),
        "b_ifr": np.square(p_ifr - (y_ft < 1000).astype(np.float64)),
        "b_mvfr": np.square(p_mvfr - (y_ft < 3000).astype(np.float64)),
    }


@torch.inference_mode()
def _dev_objective(model: CeilingResNet, x: np.ndarray, y_cls: np.ndarray, device: torch.device) -> tuple[float, float, float]:
    probs = _predict_probs(model, x, device)
    rows = np.arange(len(y_cls))
    nll = float(-np.log(np.clip(probs[rows, y_cls], 1e-7, 1.0)).mean(dtype=np.float64))
    cdf = probs.cumsum(axis=1)
    y_cdf = (np.arange(N_CLASSES)[None, :] >= y_cls[:, None]).astype(np.float32)
    crps = float(np.square(cdf - y_cdf).sum(axis=1).mean(dtype=np.float64))
    return nll + CRPS_WEIGHT * crps, nll, crps


def train_all(steps: int = 18000, batch_size: int = 1536, ema_decay: float = 0.998) -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    train_path, dev_path, _ = _data_paths()
    tr_rows = load(train_path, selection=False)
    dv_rows = load(dev_path, selection=True)
    if tr_rows["valid"].max() >= np.min(dv_rows["valid"] - dv_rows["lead"]):
        raise ValueError("Overlapping ceiling train/dev periods")

    x_tr = inputs(tr_rows)
    y_tr = category(truth(tr_rows)).astype(np.int64)
    x_dv = inputs(dv_rows)
    y_dv = category(truth(dv_rows)).astype(np.int64)
    LOG.info("Ceiling train=%d rows, dev=%d rows, in_dim=%d, classes=%d", len(x_tr), len(x_dv), x_tr.shape[1], N_CLASSES)

    device = training_device()
    bins = torch.arange(N_CLASSES, device=device)
    budget = TrainingBudget()
    check_every = 1500
    log_path = OUT_ROOT / "scores.jsonl"

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)

    for mi, seed in enumerate(SEEDS, start=1):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        model = CeilingResNet(in_dim=SHAPES[0][0], dim=128, blocks=3, dropout=0.10)
        model.center.copy_(torch.from_numpy(x_tr.mean(0, dtype=np.float64).astype(np.float32)))
        model.scale.copy_(torch.from_numpy(x_tr.std(0, dtype=np.float64).astype(np.float32).clip(min=1e-4)))
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)

        best_obj, best_step, best_tag = float("inf"), 0, "raw"
        ckpt = OUT_ROOT / f"ceil-{mi}.pt"
        t0 = time.time()
        last_s = 0.0
        losses = []

        for step in range(1, steps + 1):
            budget.yield_capacity()
            thermal_backoff(last_s)
            ts = time.time()
            idx = torch.from_numpy(rng.integers(0, len(x_tr), size=batch_size, dtype=np.int32)).to(device)
            xb = x_tr_t.index_select(0, idx)
            yb = y_tr_t.index_select(0, idx)

            warm = min(1.0, step / 300.0)
            cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(2.5e-3 * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            ce = F.cross_entropy(logits, yb)
            cdf = logits.softmax(dim=1).cumsum(dim=1)
            crps = (cdf - (bins >= yb[:, None]).float()).square().sum(dim=1).mean()
            loss = ce + CRPS_WEIGHT * crps
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, ema_decay if step > 400 else 0.96)
            losses.append(float(loss.detach()))
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                obj_r, nll_r, crps_r = _dev_objective(model, x_dv, y_dv, device)
                obj_e, nll_e, crps_e = _dev_objective(ema, x_dv, y_dv, device)
                obj, nll_d, crps_d, net, tag = (
                    (obj_e, nll_e, crps_e, ema, "ema")
                    if obj_e <= obj_r
                    else (obj_r, nll_r, crps_r, model, "raw")
                )
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mi, "seed": seed, "step": step,
                        "train_loss": round(float(np.mean(losses)), 5),
                        "dev_raw": round(obj_r, 6), "dev_ema": round(obj_e, 6),
                        "dev_nll": round(nll_d, 6), "dev_crps": round(crps_d, 6),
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
                        "best_dev_nll": nll_d,
                        "best_dev_crps": crps_d,
                        "train_rows": int(len(x_tr)),
                        "dev_rows": int(len(x_dv)),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "CeilingNet-v2 m%d %d/%d loss=%.4f raw=%.5f ema=%.5f best=%.5f@%d(%s) nll=%.5f crps=%.5f (%.1fs)",
                    mi, step, steps, float(np.mean(losses)), obj_r, obj_e, best_obj, best_step, best_tag,
                    nll_d, crps_d, time.time() - t0,
                )
                losses = []


def _summarize_bands(metrics: dict[str, np.ndarray], leads: np.ndarray) -> dict:
    out = {}
    for lo, hi in ALL_BANDS:
        m = (leads >= lo) & (leads <= hi)
        key = f"{lo}-{hi}"
        out[key] = {
            "n": int(m.sum()),
            "nll": round(float(metrics["nll"][m].mean()), 6),
            "crps": round(float(metrics["crps"][m].mean()), 6),
            "mae_ft": round(float(metrics["ae_ft"][m].mean()), 2),
            "brier_lifr": round(float(metrics["b_lifr"][m].mean()), 6),
            "brier_ifr": round(float(metrics["b_ifr"][m].mean()), 6),
            "brier_mvfr": round(float(metrics["b_mvfr"][m].mean()), 6),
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
    return [round(float(lo), 6), round(float(hi), 6)]


def freeze_selection() -> Path:
    _, dev_path, _ = _data_paths()
    dv_rows = load(dev_path, selection=True)
    x_dv = inputs(dv_rows)
    y_ft = truth(dv_rows)
    y_cls = category(y_ft).astype(np.int64)
    leads = dv_rows["lead"]

    device = training_device()
    models, metas, files = [], [], {}
    for mi in range(1, len(SEEDS) + 1):
        p = OUT_ROOT / f"ceil-{mi}.pt"
        m, meta = _load_member(p, device)
        models.append(m)
        metas.append(meta)
        files[p.name] = _sha(p)

    v2a = Ceiling.load(RELEASE_V2A / "ceiling.npz")
    m_v2 = _per_row_metrics(_ensemble_probs(models, x_dv, device), y_cls, y_ft)
    m_v2a = _per_row_metrics(_v2a_probs(v2a, x_dv), y_cls, y_ft)

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "CeilingResNet-v2-3seed-EMA",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "source_sha256": {
            "train_ceiling_v2.py": _sha(Path(__file__)),
            "ceiling.py": _sha(Path(__file__).with_name("ceiling.py")),
        },
        "members": metas,
        "dev_v2": _summarize_bands(m_v2, leads),
        "dev_v2a": _summarize_bands(m_v2a, leads),
        "chronology": "train=2020-2024 (strict18/sky.npy), dev=2025 (blend/sky.npy), test=2026 (blend/sky-test.npy, untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN CeilingNet-v2 selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen CeilingNet-v2 artifact changed: {fn}")

    _, _, test_path = _data_paths()
    te_rows = load(test_path, selection=False)
    x_te = inputs(te_rows)
    y_ft = truth(te_rows)
    y_cls = category(y_ft).astype(np.int64)
    leads = te_rows["lead"]
    weeks = te_rows["valid"] // 168

    device = training_device()
    models = [_load_member(OUT_ROOT / f"ceil-{mi}.pt", device)[0] for mi in range(1, len(SEEDS) + 1)]
    v2a = Ceiling.load(RELEASE_V2A / "ceiling.npz")

    m_v2 = _per_row_metrics(_ensemble_probs(models, x_te, device), y_cls, y_ft)
    m_v2a = _per_row_metrics(_v2a_probs(v2a, x_te), y_cls, y_ft)
    sc_v2 = _summarize_bands(m_v2, leads)
    sc_v2a = _summarize_bands(m_v2a, leads)

    fcst_keys = [f"{lo}-{hi}" for lo, hi in FORECAST_BANDS]
    all_keys = [*fcst_keys, "1-60"]
    f_mask = leads >= 1
    ci_overall = {
        "nll_v2_minus_v2a": _bootstrap_diff(m_v2["nll"][f_mask], m_v2a["nll"][f_mask], weeks[f_mask]),
        "crps_v2_minus_v2a": _bootstrap_diff(m_v2["crps"][f_mask], m_v2a["crps"][f_mask], weeks[f_mask]),
        "mae_ft_v2_minus_v2a": _bootstrap_diff(m_v2["ae_ft"][f_mask], m_v2a["ae_ft"][f_mask], weeks[f_mask]),
        "brier_ifr_v2_minus_v2a": _bootstrap_diff(m_v2["b_ifr"][f_mask], m_v2a["b_ifr"][f_mask], weeks[f_mask]),
        "brier_mvfr_v2_minus_v2a": _bootstrap_diff(m_v2["b_mvfr"][f_mask], m_v2a["b_mvfr"][f_mask], weeks[f_mask]),
    }

    gate_checks = {
        "nll_lower_all_forecast_bands": all(sc_v2[k]["nll"] < sc_v2a[k]["nll"] for k in all_keys),
        "crps_lower_all_forecast_bands": all(sc_v2[k]["crps"] < sc_v2a[k]["crps"] for k in all_keys),
        "mae_ft_lower_overall_and_no_band_drop": (
            sc_v2["1-60"]["mae_ft"] < sc_v2a["1-60"]["mae_ft"]
            and all(sc_v2[k]["mae_ft"] <= sc_v2a[k]["mae_ft"] * 1.005 for k in fcst_keys)
        ),
        "ifr_and_mvfr_brier_lower_overall": (
            sc_v2["1-60"]["brier_ifr"] < sc_v2a["1-60"]["brier_ifr"]
            and sc_v2["1-60"]["brier_mvfr"] < sc_v2a["1-60"]["brier_mvfr"]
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
        "gate_checks": gate_checks,
        "ci95_overall_1_60": ci_overall,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for out_name in ("verification_2026.json", "verification.json"):
        (OUT_ROOT / out_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", OUT_ROOT / "verification_2026.json", report["approved"], gate_checks)
    for k in all_keys:
        g2, ga = sc_v2[k], sc_v2a[k]
        LOG.info(
            "F%-5s | nll %.4f->%.4f | crps %.4f->%.4f | mae %.0f->%.0f ft | IFR %.5f->%.5f | MVFR %.5f->%.5f",
            k, ga["nll"], g2["nll"], ga["crps"], g2["crps"], ga["mae_ft"], g2["mae_ft"],
            ga["brier_ifr"], g2["brier_ifr"], ga["brier_mvfr"], g2["brier_mvfr"],
        )
    return OUT_ROOT / "verification_2026.json"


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
