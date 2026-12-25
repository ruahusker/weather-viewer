"""Train, freeze & verify a 3-seed DailyResNet-v2 ensemble for 24h snow & precip.

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Train : strict18/daily (2020-2024)
  - Dev   : blend/daily (2025) — selects temperature/blend weight -> selection.json
  - Test  : blend/test_daily (2026, untouched) vs v2a/daily.pt with weekly block-bootstrap CIs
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

from .accelerator import portable, training_device
from .archive import ROOT
from .daily import NCLASSES, SNOW, VERSION, WATER, Daily
from .products import DAILY as KEYS
from .train_daily import THRESHOLDS, Cases, labels, loss as daily_loss, prepare
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w10_daily_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
TRAIN_DIR = ROOT / "training" / "strict18" / "daily"
DEV_DIR = ROOT / "training" / "blend" / "daily"
TEST_DIR = ROOT / "training" / "blend" / "test_daily"
MODEL_VERSION = 2
SEEDS = (101101, 101202, 101303)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        return x + self.fc2(h)


class DailyResNet(nn.Module):
    """Pre-LayerNorm residual MLP over the exact daily snow/water input features."""

    def __init__(self, in_dim: int, width: int = 192, blocks: int = 2, dropout: float = 0.10) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.blocks_n = blocks
        self.dropout = dropout
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.register_buffer("snow_mean", torch.zeros(NCLASSES))
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(width, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * NCLASSES))

    def forward(self, x: Tensor) -> Tensor:
        xn = ((x - self.center) / self.scale).clamp(-6.0, 6.0)
        h = self.stem(xn)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).unflatten(-1, (2, NCLASSES))


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _logits_to_probs(logits: np.ndarray, snow_mean: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits / temp).astype(np.float32)
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    probs = e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-20)
    snow = probs[:, 0, :]
    water = probs[:, 1, :]
    expected = (snow * snow_mean[None, :]).sum(axis=-1)
    # Matches Daily.probabilities ordering: [new_snow_24h, new_snow_ge1, new_snow_ge3, liquid_ge05, liquid_ge1]
    s_ge = snow[:, ::-1].cumsum(axis=-1)[:, ::-1]
    w_ge = water[:, ::-1].cumsum(axis=-1)[:, ::-1]
    return np.column_stack((expected, s_ge[:, 2], s_ge[:, 3], w_ge[:, 3], w_ge[:, 4])).astype(np.float32)


def _load_all_cases(cases: Cases) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, dates, leads = [], [], [], []
    for f in cases.files:
        xs.append(f["x"].astype(np.float32))
        ys.append(np.column_stack([f["snow"], f["water"]]).astype(np.float32))
        dates.append(f["end"].astype(np.int64))
        leads.append(f["lead"].astype(np.int64))
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(dates, axis=0),
        np.concatenate(leads, axis=0),
    )


def _predict_logits(models: list[DailyResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    out = np.zeros((len(x), 2, NCLASSES), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(x), 32768):
            xb = torch.from_numpy(x[i : i + 32768]).to(device)
            acc = sum(m(xb) for m in models) / len(models)
            out[i : i + 32768] = acc.cpu().numpy()
    return out.astype(np.float32)


def _bootstrap_ci(d: np.ndarray, weeks: np.ndarray, n_boot: int = 2000, seed: int = 20261225) -> tuple[float, float, float]:
    ok = np.isfinite(d)
    d, w = d[ok], weeks[ok]
    if len(d) == 0:
        return (float("nan"), float("nan"), float("nan"))
    uniq = np.unique(w)
    s = np.array([d[w == u].sum() for u in uniq], dtype=np.float64)
    c = np.array([(w == u).sum() for u in uniq], dtype=np.float64)
    est = float(s.sum() / c.sum())
    if len(uniq) < 2:
        return (est, est, est)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = s[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (est, float(lo), float(hi))


def _score_probs(pred: np.ndarray, measured: np.ndarray) -> dict:
    out: dict = {}
    for k, key in enumerate(KEYS):
        y = measured[:, 0 if k < 3 else 1]
        p = pred[:, k]
        ok = np.isfinite(y) & np.isfinite(p)
        yv, pv = y[ok].astype(np.float64), p[ok].astype(np.float64)
        if k == 0:
            err = pv - yv
            out[key] = {
                "n": int(len(yv)),
                "mae": round(float(np.mean(np.abs(err))), 5),
                "rmse": round(float(math.sqrt(np.mean(err * err))), 5),
            }
        else:
            ev = (yv >= THRESHOLDS[k]).astype(np.float64)
            brier = float(np.mean((pv - ev) ** 2))
            ref = float(np.var(ev))
            out[key] = {
                "n": int(len(yv)),
                "events": int(ev.sum()),
                "brier": round(brier, 6),
                "brier_skill": round(1.0 - brier / ref, 5) if ref > 0 else None,
            }
    return out


def _train_seed(
    training: Cases,
    development: Cases,
    seed: int,
    idx: int,
    steps: int,
    out_dir: Path,
    device: torch.device,
    width: int = 96,
    dropout: float = 0.18,
    wd: float = 0.05,
    check_every: int = 250,
) -> Path:
    ckpt = out_dir / f"daily-{idx}.pt"
    if ckpt.is_file():
        LOG.info("Skipping existing %s", ckpt)
        return ckpt
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_init, _ = prepare(training.sample(rng, 256, 384))
    model = DailyResNet(x_init.shape[-1], width=width, blocks=2, dropout=dropout)
    model.center.copy_(x_init.mean(0))
    model.scale.copy_(x_init.std(0).clamp_min(0.005))
    model.snow_mean.copy_(torch.tensor(training.bin_means(), dtype=torch.float32))
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    x_val, y_val = prepare(development.sample(rng, 576, 256))
    x_val, y_val = x_val.to(device), y_val.to(device)

    lr = 1.5e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    t0 = time.time()
    for step in range(1, steps + 1):
        warm = min(1.0, step / max(1, min(300, steps // 10)))
        cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)
        xb, yb = prepare(training.sample(rng, 24, 96))
        xb, yb = xb.to(device), yb.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        err = daily_loss(model(xb), yb)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, 0.994 if step > 250 else 0.95)
        if step % check_every == 0 or step == steps:
            with torch.inference_mode():
                model.eval()
                vr = float(daily_loss(model(x_val), y_val))
                ve = float(daily_loss(ema(x_val), y_val))
            val, net, tag = (ve, ema, "ema") if ve <= vr else (vr, model, "raw")
            if val < best_loss:
                best_loss, best_step, best_tag = val, step, tag
                tmp = ckpt.with_suffix(".partial")
                torch.save(
                    {
                        "version": MODEL_VERSION,
                        "in_dim": model.in_dim,
                        "width": model.width,
                        "blocks": model.blocks_n,
                        "dropout": model.dropout,
                        "seed": seed,
                        "step": step,
                        "tag": tag,
                        "dev_loss": best_loss,
                        "state": portable(net.state_dict()),
                    },
                    tmp,
                )
                tmp.replace(ckpt)
            LOG.info(
                "DAILY-V2 m%d %d/%d raw=%.5f ema=%.5f best=%.5f@%d(%s) (%.1fs)",
                idx, step, steps, vr, ve, best_loss, best_step, best_tag, time.time() - t0,
            )
    return ckpt


def _load_member(path: Path, device: torch.device) -> DailyResNet:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    m = DailyResNet(int(obj["in_dim"]), int(obj["width"]), int(obj["blocks"]), float(obj["dropout"]))
    m.load_state_dict(obj["state"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--dropout", type=float, default=0.18)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--check-every", type=int, default=250)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()

    training = Cases(TRAIN_DIR)
    dev = Cases(DEV_DIR)
    if training.meta["end"] > parse_date("2025-01-01"):
        raise ValueError("Train daily archive overlaps 2025 dev")
    if dev.meta["start"] < parse_date("2025-01-01") or dev.meta["end"] > parse_date("2026-01-01"):
        raise ValueError("Dev daily archive outside 2025")

    ckpts = [
        _train_seed(
            training, dev, seed, i, args.steps, out_dir, device,
            width=args.width, dropout=args.dropout, wd=args.wd, check_every=args.check_every,
        )
        for i, seed in enumerate(SEEDS, 1)
    ]
    models = [_load_member(p, device) for p in ckpts]
    snow_mean = models[0].snow_mean.cpu().numpy().astype(np.float32)

    # 2025 dev: select SEPARATE (w_snow, t_snow) for snow cols 0..2 and (w_water, t_water) for liquid cols 3..4
    v2a = Daily.load(RELEASE_V2A / "daily.pt")
    x_dv, y_dv, _, _ = _load_all_cases(dev)
    lg_dv = _predict_logits(models, x_dv, device)
    p_v2a_dv = v2a.predict(x_dv)

    temps = (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15)
    ws = (0.0, 0.15, 0.25, 0.4, 0.5, 0.6, 0.75, 0.85, 1.0)
    by_temp = {t: _logits_to_probs(lg_dv, snow_mean, temp=t) for t in temps}

    best_s_obj, w_snow, t_snow = float("inf"), 0.0, 1.0
    for temp, p_m in by_temp.items():
        for w in ws:
            pb = (1.0 - w) * p_v2a_dv[:, :3] + w * p_m[:, :3]
            full = np.column_stack((pb, p_v2a_dv[:, 3:]))
            sc = _score_probs(full, y_dv)
            obj = 0.5 * (sc[KEYS[1]]["brier"] + sc[KEYS[2]]["brier"]) + 0.01 * sc[KEYS[0]]["mae"]
            if obj < best_s_obj:
                best_s_obj, w_snow, t_snow = obj, float(w), float(temp)

    best_w_obj, w_water, t_water = float("inf"), 0.0, 1.0
    for temp, p_m in by_temp.items():
        for w in ws:
            pb = (1.0 - w) * p_v2a_dv[:, 3:] + w * p_m[:, 3:]
            full = np.column_stack((p_v2a_dv[:, :3], pb))
            sc = _score_probs(full, y_dv)
            obj = 0.5 * (sc[KEYS[3]]["brier"] + sc[KEYS[4]]["brier"])
            if obj < best_w_obj:
                best_w_obj, w_water, t_water = obj, float(w), float(temp)

    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": f"DailyResNet-v2-w{args.width}",
        "files": {p.name: _sha(p) for p in ckpts},
        "width": args.width,
        "dropout": args.dropout,
        "wd": args.wd,
        "w_snow": w_snow,
        "t_snow": t_snow,
        "w_water": w_water,
        "t_water": t_water,
        "dev_snow_obj_2025": round(best_s_obj, 7),
        "dev_water_obj_2025": round(best_w_obj, 7),
        "chronology": "train=2020-2024 strict18/daily, dev=2025 blend/daily, test=2026 blend/test_daily",
    }
    sel_path = out_dir / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))
    LOG.info(
        "Frozen 2025 selection: snow(w=%.2f,T=%.2f) water(w=%.2f,T=%.2f) (SHA %s)",
        w_snow, t_snow, w_water, t_water, _sha(sel_path)[:12],
    )

    # Untouched 2026 verification
    test = Cases(TEST_DIR)
    if test.meta["start"] < dev.meta["end"]:
        raise ValueError("Test daily archive overlaps 2025 dev")
    x_te, y_te, dates_te, _ = _load_all_cases(test)
    lg_te = _predict_logits(models, x_te, device)
    p_v2a_te = v2a.predict(x_te)
    ps_te = _logits_to_probs(lg_te, snow_mean, temp=t_snow)[:, :3]
    pw_te = _logits_to_probs(lg_te, snow_mean, temp=t_water)[:, 3:]
    p_cand_te = np.column_stack(((1.0 - w_snow) * p_v2a_te[:, :3] + w_snow * ps_te, (1.0 - w_water) * p_v2a_te[:, 3:] + w_water * pw_te)).astype(np.float32)

    sc_v2a = _score_probs(p_v2a_te, y_te)
    sc_v2 = _score_probs(p_cand_te, y_te)
    weeks = dates_te // 168

    ci95: dict = {}
    for k, key in enumerate(KEYS):
        y = y_te[:, 0 if k < 3 else 1]
        if k == 0:
            diff = np.abs(p_cand_te[:, k] - y) - np.abs(p_v2a_te[:, k] - y)
        else:
            ev = (y >= THRESHOLDS[k]).astype(np.float64)
            diff = (p_cand_te[:, k] - ev) ** 2 - (p_v2a_te[:, k] - ev) ** 2
        est, lo, hi = _bootstrap_ci(diff, weeks)
        ci95[key] = {"diff": round(est, 6), "ci95": [round(lo, 6), round(hi, 6)]}

    brier_improved = sum(1 for k in KEYS[1:] if sc_v2[k]["brier"] < sc_v2a[k]["brier"])
    checks = {
        "all_brier_le_v2a": all(sc_v2[k]["brier"] <= sc_v2a[k]["brier"] for k in KEYS[1:]),
        "at_least_3_brier_strictly_better": brier_improved >= 3,
        "snow_mae_le_v2a": sc_v2[KEYS[0]]["mae"] <= sc_v2a[KEYS[0]]["mae"],
        "no_ci95_regression": all(v["ci95"][0] <= 0.0 for v in ci95.values()),
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(checks.values()),
        "last_valid": int(dates_te.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": sel["files"],
        "selection_sha256": _sha(sel_path),
        "w_snow": w_snow,
        "t_snow": t_snow,
        "w_water": w_water,
        "t_water": t_water,
        "checks": checks,
        "ci95_v2_minus_v2a": ci95,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_dir / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("DAILY-V2 APPROVED=%s checks=%s", report["approved"], checks)
    LOG.info("CI95: %s", json.dumps(ci95))


if __name__ == "__main__":
    main()
