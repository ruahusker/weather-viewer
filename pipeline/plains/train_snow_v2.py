"""Train, freeze & verify a 3-seed SnowPackResNet-v2 ensemble.

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Train : strict18/pack (mode='train', 2020-2024)
  - Dev   : blend/pack-full (mode='full', 2025) — selects (w_depth, w_prob)
  - Test  : blend/test_pack-full (mode='full', 2026, untouched) vs v2a/snow.pt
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
from .snowpack import Snow
from .train_snow import BANDS, Cases, loss as snow_loss, prepare
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w13_snow_v2"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
TRAIN_DIR = ROOT / "training" / "strict18" / "pack"
DEV_DIR = ROOT / "training" / "blend" / "pack-full"
TEST_DIR = ROOT / "training" / "blend" / "test_pack-full"
MODEL_VERSION = 2
SEEDS = (131101, 131202, 131303)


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
        h = self.drop(F.silu(self.fc1(self.norm(x))))
        return x + self.fc2(h)


class SnowResNet(nn.Module):
    """Pre-LayerNorm residual MLP keeping the physical pack retention + new snow head."""

    def __init__(self, in_dim: int, width: int = 96, blocks: int = 2, dropout: float = 0.15) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.blocks_n = blocks
        self.dropout = dropout
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.stem = nn.Sequential(nn.Linear(in_dim, width), nn.SiLU())
        self.blocks = nn.ModuleList([ResBlock(width, dropout) for _ in range(blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, x: Tensor) -> Tensor:
        xn = ((x - self.center) / self.scale).clamp(-8.0, 8.0)
        h = self.stem(xn)
        for blk in self.blocks:
            h = blk(h)
        z = self.head(h)
        remaining = x[:, 0] * torch.sigmoid(z[:, 0] + 1.6)
        new = F.softplus(z[:, 1] - 3.0)
        mean = (remaining + new).clamp(0.0, 60.0)
        chance = torch.sigmoid(z[:, 2] - 2.2)
        return torch.stack((mean, chance), dim=-1)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _load_all(cases: Cases) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, starts, leads = [], [], [], []
    for b in cases.blocks:
        xs.append(b["x"].astype(np.float32))
        ys.append(b["truth"].astype(np.float32))
        starts.append(b["start"].astype(np.int64))
        leads.append(b["lead"].astype(np.int64))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(starts), np.concatenate(leads)


def _predict_ens(models: list[SnowResNet], x: np.ndarray, device: torch.device) -> np.ndarray:
    out = np.zeros((len(x), 2), dtype=np.float64)
    with torch.inference_mode():
        for i in range(0, len(x), 32768):
            xb = torch.from_numpy(x[i : i + 32768]).to(device)
            acc = sum(m(xb) for m in models) / len(models)
            out[i : i + 32768] = acc.cpu().numpy()
    res = out.astype(np.float32)
    res[:, 1] = np.minimum(res[:, 1], res[:, 0])
    return res


def _bootstrap_ci(diff: np.ndarray, weeks: np.ndarray, n_boot: int = 2000, seed: int = 20261225) -> list[float]:
    ok = np.isfinite(diff)
    d, w = diff[ok], weeks[ok]
    uniq = np.unique(w)
    s = np.array([d[w == u].sum() for u in uniq], dtype=np.float64)
    c = np.array([(w == u).sum() for u in uniq], dtype=np.float64)
    est = float(s.sum() / max(c.sum(), 1.0))
    if len(uniq) < 2:
        return [round(est, 6), round(est, 6), round(est, 6)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = s[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(est, 6), round(float(lo), 6), round(float(hi), 6)]


def _score(pred: np.ndarray, truth: np.ndarray) -> dict:
    d_err = (pred[:, 0] - truth).astype(np.float64)
    ev = (truth >= 1.0).astype(np.float64)
    brier = float(np.mean((pred[:, 1].astype(np.float64) - ev) ** 2))
    ref = float(np.var(ev))
    return {
        "n": int(len(truth)),
        "events": int(ev.sum()),
        "depth_mae": round(float(np.mean(np.abs(d_err))), 5),
        "depth_rmse": round(float(math.sqrt(np.mean(d_err * d_err))), 5),
        "brier": round(brier, 6),
        "brier_skill": round(1.0 - brier / ref, 5) if ref > 0 else None,
    }


def _train_seed(
    training: Cases,
    dev: Cases,
    seed: int,
    idx: int,
    steps: int,
    out_dir: Path,
    device: torch.device,
    width: int = 96,
    dropout: float = 0.15,
    wd: float = 0.04,
    check_every: int = 500,
) -> Path:
    ckpt = out_dir / f"snow-{idx}.pt"
    if ckpt.is_file():
        LOG.info("Skipping existing %s", ckpt)
        return ckpt
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_init, _ = prepare(training.sample(rng, 256, 384))
    model = SnowResNet(x_init.shape[-1], width=width, blocks=2, dropout=dropout)
    model.center.copy_(x_init.mean(0))
    model.scale.copy_(x_init.std(0).clamp_min(0.005))
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    x_val, y_val = prepare(dev.sample(rng, 576, 256))
    x_val, y_val = x_val.to(device), y_val.to(device)

    lr = 1.6e-3
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    t0 = time.time()
    for step in range(1, steps + 1):
        warm = min(1.0, step / 300.0)
        cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)
        xb, yb = prepare(training.sample(rng, 24, 96))
        xb, yb = xb.to(device), yb.to(device)
        model.train()
        opt.zero_grad(set_to_none=True)
        err = snow_loss(model(xb), yb)
        err.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, 0.995 if step > 300 else 0.95)
        if step % check_every == 0 or step == steps:
            with torch.inference_mode():
                model.eval()
                vr = float(snow_loss(model(x_val), y_val))
                ve = float(snow_loss(ema(x_val), y_val))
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
                "SNOW-V2 m%d %d/%d raw=%.5f ema=%.5f best=%.5f@%d(%s) (%.1fs)",
                idx, step, steps, vr, ve, best_loss, best_step, best_tag, time.time() - t0,
            )
    return ckpt


def _load_member(path: Path, device: torch.device) -> SnowResNet:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    m = SnowResNet(int(obj["in_dim"]), int(obj["width"]), int(obj["blocks"]), float(obj["dropout"]))
    m.load_state_dict(obj["state"], strict=True)
    return m.to(device).eval().requires_grad_(False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()

    training = Cases(TRAIN_DIR, mode="train", selection=False)
    dev = Cases(DEV_DIR, mode="full", selection=True)
    if training.meta["end"] > parse_date("2025-01-01"):
        raise ValueError("Train snow archive overlaps 2025 dev")

    ckpts = [_train_seed(training, dev, seed, i, args.steps, out_dir, device) for i, seed in enumerate(SEEDS, 1)]
    models = [_load_member(p, device) for p in ckpts]
    v2a = Snow.load(RELEASE_V2A / "snow.pt")

    # 2025 dev: select separate (w_depth, w_prob)
    x_dv, y_dv, _, _ = _load_all(dev)
    p_v2a_dv = v2a.predict(x_dv)
    p_m_dv = _predict_ens(models, x_dv, device)
    grid = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
    best_d, w_depth = float("inf"), 0.0
    best_p, w_prob = float("inf"), 0.0
    for w in grid:
        dp = (1.0 - w) * p_v2a_dv[:, 0] + w * p_m_dv[:, 0]
        err = float(np.mean(np.abs(dp - y_dv), dtype=np.float64))
        if err < best_d:
            best_d, w_depth = err, float(w)
        pp = (1.0 - w) * p_v2a_dv[:, 1] + w * p_m_dv[:, 1]
        b = float(np.mean((pp - (y_dv >= 1.0)) ** 2, dtype=np.float64))
        if b < best_p:
            best_p, w_prob = b, float(w)

    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SnowPackResNet-v2",
        "files": {p.name: _sha(p) for p in ckpts},
        "w_depth": w_depth,
        "w_prob": w_prob,
        "dev_depth_mae_2025": round(best_d, 5),
        "dev_brier_2025": round(best_p, 6),
    }
    sel_path = out_dir / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))
    LOG.info("Frozen 2025 selection: w_depth=%.2f w_prob=%.2f (SHA %s)", w_depth, w_prob, _sha(sel_path)[:12])

    # Untouched 2026 verification
    test = Cases(TEST_DIR, mode="full", selection=False)
    x_te, y_te, starts_te, leads_te = _load_all(test)
    p_v2a_te = v2a.predict(x_te)
    p_m_te = _predict_ens(models, x_te, device)
    p_cand_te = np.column_stack((
        (1.0 - w_depth) * p_v2a_te[:, 0] + w_depth * p_m_te[:, 0],
        (1.0 - w_prob) * p_v2a_te[:, 1] + w_prob * p_m_te[:, 1],
    )).astype(np.float32)
    p_cand_te[:, 1] = np.minimum(p_cand_te[:, 1], p_cand_te[:, 0])

    sc_v2a = _score(p_v2a_te, y_te)
    sc_v2 = _score(p_cand_te, y_te)
    weeks = (starts_te + leads_te) // 168
    ev = (y_te >= 1.0).astype(np.float64)
    ci_depth = _bootstrap_ci(np.abs(p_cand_te[:, 0] - y_te) - np.abs(p_v2a_te[:, 0] - y_te), weeks)
    ci_brier = _bootstrap_ci((p_cand_te[:, 1] - ev) ** 2 - (p_v2a_te[:, 1] - ev) ** 2, weeks)

    by_band = {}
    band_ok = True
    for lo, hi in BANDS:
        m = (leads_te >= lo) & (leads_te <= hi)
        if not m.any():
            continue
        sb, sv = _score(p_v2a_te[m], y_te[m]), _score(p_cand_te[m], y_te[m])
        by_band[f"{lo}-{hi}"] = {"v2a": sb, "v2": sv}
        if sv["depth_mae"] > sb["depth_mae"] * 1.005 or sv["brier"] > sb["brier"] * 1.005:
            band_ok = False

    checks = {
        "depth_mae_lower": sc_v2["depth_mae"] < sc_v2a["depth_mae"],
        "depth_rmse_lower": sc_v2["depth_rmse"] < sc_v2a["depth_rmse"],
        "brier_lower": sc_v2["brier"] < sc_v2a["brier"],
        "no_ci95_regression": ci_depth[1] <= 0.0 and ci_brier[1] <= 0.0,
        "no_band_regression_gt_05pct": band_ok,
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(checks.values()),
        "last_valid": int((starts_te + leads_te).max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": sel["files"],
        "selection_sha256": _sha(sel_path),
        "w_depth": w_depth,
        "w_prob": w_prob,
        "checks": checks,
        "ci95_v2_minus_v2a": {"depth_mae": ci_depth, "brier": ci_brier},
        "v2": sc_v2,
        "v2a": sc_v2a,
        "by_band": by_band,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_dir / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("SNOW-V2 APPROVED=%s checks=%s", report["approved"], checks)
    LOG.info("v2a=%s v2=%s ci_depth=%s ci_brier=%s", sc_v2a, sc_v2, ci_depth, ci_brier)


if __name__ == "__main__":
    main()
