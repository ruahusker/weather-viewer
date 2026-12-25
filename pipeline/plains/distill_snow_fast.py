"""Distill the approved SnowPackResNet-v2 blend into a zero-PyTorch pure-NumPy MLP.

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Teacher : w13_snow_v2 (3x SnowResNet) blended with v2a/snow.pt using frozen
              2025 weights (selection.json).
  - Student : float32 pure-NumPy MLP (in_dim -> h1 -> h2 -> 3, SiLU) preserving
              the exact physical pack-retention + new-snow head:
                remaining = x[:, 0] * sigmoid(z[:, 0] + 1.6)
                new       = softplus(z[:, 1] - 3.0)
                depth     = clip(remaining + new, 0, 60)
                prob      = min(sigmoid(z[:, 2] - 2.2), depth)
  - Distill : strict18/pack (2020-2024) + blend/pack-full (2025 dev validation).
  - Verify  : untouched 2026 blend/test_pack-full (7.19M cases) vs v2a/snow.pt.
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

from .accelerator import training_device
from .archive import ROOT
from .snowpack import Snow
from .train_snow import BANDS, Cases, loss as snow_loss, prepare
from .train_snow_v2 import _bootstrap_ci, _load_all, _load_member, _predict_ens, _score
from .training import parse_date

LOG = logging.getLogger(__name__)
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
TEACHER_DIR = ROOT / "training" / "priority_20261225" / "w13_snow_v2"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w14_snow_fast_v1"
TRAIN_DIR = ROOT / "training" / "strict18" / "pack"
DEV_DIR = ROOT / "training" / "blend" / "pack-full"
TEST_DIR = ROOT / "training" / "blend" / "test_pack-full"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class SnowStudentMLP(nn.Module):
    """3-layer SiLU MLP exporting directly to pure NumPy float32 GEMMs."""

    def __init__(self, in_dim: int, h1: int = 96, h2: int = 64) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.h1 = h1
        self.h2 = h2
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, 3)

    def forward(self, x: Tensor) -> Tensor:
        xn = ((x - self.center) / self.scale).clamp(-8.0, 8.0)
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        z = self.fc3(h)
        remaining = x[:, 0] * torch.sigmoid(z[:, 0] + 1.6)
        new = F.softplus(z[:, 1] - 3.0)
        mean = (remaining + new).clamp(0.0, 60.0)
        chance = torch.sigmoid(z[:, 2] - 2.2)
        return torch.stack((mean, chance), dim=-1)


def _export_npz(model: SnowStudentMLP, out_path: Path) -> dict[str, np.ndarray]:
    sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
    arrays = {
        "center": sd["center"],
        "scale": sd["scale"],
        "w1": sd["fc1.weight"].T.copy(),
        "b1": sd["fc1.bias"].copy(),
        "w2": sd["fc2.weight"].T.copy(),
        "b2": sd["fc2.bias"].copy(),
        "w3": sd["fc3.weight"].T.copy(),
        "b3": sd["fc3.bias"].copy(),
    }
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out_path)
    return arrays


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x_c))


def _silu_np(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid_np(x)


def _softplus_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable float32 softplus
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, np.float32(0.0))


def predict_numpy(arrays: dict[str, np.ndarray], x: np.ndarray, chunk: int = 32768) -> np.ndarray:
    """Exact pure-NumPy float32 forward pass matching SnowStudentMLP."""
    center = arrays["center"]
    scale = arrays["scale"]
    w1, b1 = arrays["w1"], arrays["b1"]
    w2, b2 = arrays["w2"], arrays["b2"]
    w3, b3 = arrays["w3"], arrays["b3"]
    out = np.empty((len(x), 2), dtype=np.float32)
    for i in range(0, len(x), chunk):
        xb = x[i : i + chunk].astype(np.float32, copy=False)
        xn = np.clip((xb - center) / scale, np.float32(-8.0), np.float32(8.0))
        h = _silu_np(xn @ w1 + b1)
        h = _silu_np(h @ w2 + b2)
        z = h @ w3 + b3
        remaining = xb[:, 0] * _sigmoid_np(z[:, 0] + np.float32(1.6))
        new = _softplus_np(z[:, 1] - np.float32(3.0))
        mean = np.clip(remaining + new, np.float32(0.0), np.float32(60.0))
        chance = np.minimum(_sigmoid_np(z[:, 2] - np.float32(2.2)), mean)
        out[i : i + chunk, 0] = mean
        out[i : i + chunk, 1] = chance
    return out


def _blend_pred(p_v2: np.ndarray, p_v2a: np.ndarray, w_depth: float, w_prob: float) -> np.ndarray:
    out = np.empty_like(p_v2)
    out[:, 0] = w_depth * p_v2[:, 0] + (1.0 - w_depth) * p_v2a[:, 0]
    out[:, 1] = w_prob * p_v2[:, 1] + (1.0 - w_prob) * p_v2a[:, 1]
    out[:, 1] = np.minimum(out[:, 1], out[:, 0])
    return out


def _kd_loss(pred: Tensor, teacher: Tensor, y_obs: Tensor, alpha: float = 0.70) -> Tensor:
    # Blend physical likelihood loss on obs with direct MSE/BCE mimicry of the ensemble teacher.
    p_d, p_p = pred.unbind(-1)
    t_d, t_p = teacher.unbind(-1)
    kd_d = F.smooth_l1_loss(p_d, t_d, beta=0.25)
    kd_p = F.binary_cross_entropy(p_p.clamp(1e-6, 1 - 1e-6), t_p.clamp(1e-6, 1 - 1e-6))
    return alpha * (kd_d + 1.5 * kd_p) + (1.0 - alpha) * snow_loss(pred, y_obs)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--h1", type=int, default=96)
    ap.add_argument("--h2", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.70)
    ap.add_argument("--teacher-dir", type=Path, default=TEACHER_DIR)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    LOG.info("Distilling SnowResNet-v2 blend -> pure NumPy (%d->%d->3) on %s", args.h1, args.h2, device)

    sel = json.loads((args.teacher_dir / "selection.json").read_text())
    w_depth = float(sel["w_depth"])
    w_prob = float(sel["w_prob"])
    LOG.info("Teacher frozen weights: w_depth=%.2f w_prob=%.2f", w_depth, w_prob)

    v2a_meta = torch.load(RELEASE_V2A / "snow.pt", map_location="cpu", weights_only=True)
    base_snow = Snow.load(RELEASE_V2A / "snow.pt")
    base_net = base_snow.net.to(device).eval().requires_grad_(False)
    v2_models = [_load_member(args.teacher_dir / f"snow-{i}.pt", device) for i in (1, 2, 3)]

    def teacher_batch(xb: Tensor) -> Tensor:
        with torch.no_grad():
            p2 = sum(m(xb) for m in v2_models) / len(v2_models)
            p1 = base_net(xb)
            pd = w_depth * p2[:, 0] + (1.0 - w_depth) * p1[:, 0]
            pp = w_prob * p2[:, 1] + (1.0 - w_prob) * p1[:, 1]
            pp = torch.minimum(pp, pd)
            return torch.stack((pd, pp), dim=-1)

    training = Cases(TRAIN_DIR, mode="train", selection=False)
    dev = Cases(DEV_DIR, mode="full", selection=True)
    if training.meta["end"] > parse_date("2025-01-01"):
        raise ValueError("Train snow archive overlaps 2025 dev")

    rng = np.random.default_rng(20261225)
    torch.manual_seed(20261225)
    x_init, _ = prepare(training.sample(rng, 256, 384))
    student = SnowStudentMLP(x_init.shape[-1], h1=args.h1, h2=args.h2)
    student.center.copy_(x_init.mean(0))
    student.scale.copy_(x_init.std(0).clamp_min(0.005))
    student.to(device)
    ema = copy.deepcopy(student).eval().requires_grad_(False)

    # Fixed dev validation batch for checkpoint selection
    x_val, y_val = prepare(dev.sample(rng, 640, 256))
    x_val, y_val = x_val.to(device), y_val.to(device)
    t_val = teacher_batch(x_val)

    lr = 2.0e-3
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    best_val, best_step, best_tag = float("inf"), 0, "raw"
    best_state = None
    t0 = time.time()
    for step in range(1, args.steps + 1):
        warm = min(1.0, step / 400.0)
        cos = 0.03 + 0.485 * (1.0 + math.cos(math.pi * step / args.steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)
        xb, yb = prepare(training.sample(rng, 32, 96))
        xb, yb = xb.to(device), yb.to(device)
        tb = teacher_batch(xb)
        student.train()
        opt.zero_grad(set_to_none=True)
        err = _kd_loss(student(xb), tb, yb, alpha=args.alpha)
        err.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        decay = 0.996 if step > 400 else 0.95
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), student.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)
            for eb, mb in zip(ema.buffers(), student.buffers()):
                eb.copy_(mb)
        if step % 1000 == 0 or step == args.steps:
            with torch.inference_mode():
                student.eval()
                pr = student(x_val)
                pe = ema(x_val)
                vr = float(_kd_loss(pr, t_val, y_val, alpha=args.alpha))
                ve = float(_kd_loss(pe, t_val, y_val, alpha=args.alpha))
                kd_mae_r = float((pr[:, 0] - t_val[:, 0]).abs().mean())
                kd_mae_e = float((pe[:, 0] - t_val[:, 0]).abs().mean())
            val, net, tag, kdm = (ve, ema, "ema", kd_mae_e) if ve <= vr else (vr, student, "raw", kd_mae_r)
            if val < best_val:
                best_val, best_step, best_tag = val, step, tag
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            LOG.info(
                "SNOW-FAST %d/%d raw=%.5f ema=%.5f best=%.5f@%d(%s) kd_depth_mae=%.5f (%.1fs)",
                step, args.steps, vr, ve, best_val, best_step, best_tag, kdm, time.time() - t0,
            )

    student.load_state_dict(best_state, strict=True)
    npz_path = out_dir / "snow_student.npz"
    arrays = _export_npz(student, npz_path)

    # Verify exact float32 numpy parity vs torch student on dev sample
    x_check = x_val[:4096].cpu().numpy()
    with torch.inference_mode():
        p_torch = student(x_val[:4096]).cpu().numpy()
        p_torch[:, 1] = np.minimum(p_torch[:, 1], p_torch[:, 0])
    p_np = predict_numpy(arrays, x_check)
    parity_max = float(np.max(np.abs(p_torch - p_np)))
    LOG.info("Exported %s (SHA %s, torch/numpy max_abs_diff=%.2e)", npz_path.name, _sha(npz_path)[:12], parity_max)

    # Save compatibility metadata matching snow.pt
    meta = {
        "version": 1,
        "student": "snow_fast_silu_mlp",
        "in_dim": int(student.in_dim),
        "h1": int(args.h1),
        "h2": int(args.h2),
        "alpha": float(args.alpha),
        "steps": int(args.steps),
        "best_step": int(best_step),
        "best_tag": best_tag,
        "teacher_w_depth": w_depth,
        "teacher_w_prob": w_prob,
        "teacher_selection_sha256": _sha(args.teacher_dir / "selection.json"),
        "student_sha256": _sha(npz_path),
        "torch_numpy_max_abs_diff": parity_max,
        "inventory": v2a_meta["inventory"],
        "sites": v2a_meta["sites"],
        "ground": v2a_meta["ground"],
        "parent": _sha(RELEASE_V2A / "snow.pt"),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Strict untouched 2026 verification using PURE NUMPY predict_numpy()
    test = Cases(TEST_DIR, mode="full", selection=False)
    xt, yt, st, lt = _load_all(test)
    pt_v2a = _predict_ens([base_net], xt, device)
    pt_v2 = _blend_pred(_predict_ens(v2_models, xt, device), pt_v2a, w_depth, w_prob)
    pt_fast = predict_numpy(arrays, xt)
    weeks = (st + lt) // 168

    s_v2a = _score(pt_v2a, yt)
    s_v2 = _score(pt_v2, yt)
    s_fast = _score(pt_fast, yt)
    ci_depth = _bootstrap_ci(np.abs(pt_fast[:, 0] - yt) - np.abs(pt_v2a[:, 0] - yt), weeks)
    ev = (yt >= 1.0).astype(np.float64)
    ci_brier = _bootstrap_ci((pt_fast[:, 1] - ev) ** 2 - (pt_v2a[:, 1] - ev) ** 2, weeks)

    bands_out = {}
    band_ok = True
    for lo, hi in BANDS:
        m = (lt >= lo) & (lt <= hi)
        if not m.any():
            continue
        b1 = _score(pt_v2a[m], yt[m])
        bf = _score(pt_fast[m], yt[m])
        bands_out[f"{lo}-{hi}"] = {"v2a": b1, "fast": bf}
        if bf["depth_mae"] > b1["depth_mae"] * 1.005 or bf["brier"] > b1["brier"] * 1.005:
            band_ok = False

    checks = {
        "depth_mae_lower": s_fast["depth_mae"] < s_v2a["depth_mae"],
        "depth_rmse_lower": s_fast["depth_rmse"] < s_v2a["depth_rmse"],
        "brier_lower": s_fast["brier"] < s_v2a["brier"],
        "no_ci95_regression": ci_depth[2] <= 0.0 and ci_brier[2] <= 0.0,
        "no_band_regression_gt_05pct": band_ok,
        "parity_ok": parity_max < 1e-4,
    }
    approved = all(checks.values())
    result = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": approved,
        "checks": checks,
        "student_sha256": meta["student_sha256"],
        "teacher_selection_sha256": meta["teacher_selection_sha256"],
        "torch_numpy_max_abs_diff": parity_max,
        "kd_gap_depth_mae": round(float(np.mean(np.abs(pt_fast[:, 0] - pt_v2[:, 0]))), 5),
        "kd_gap_prob_mae": round(float(np.mean(np.abs(pt_fast[:, 1] - pt_v2[:, 1]))), 6),
        "ci95_fast_minus_v2a": {"depth_mae": ci_depth, "brier": ci_brier},
        "v2a": s_v2a,
        "teacher_v2": s_v2,
        "fast": s_fast,
        "by_band": bands_out,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(result, indent=2) + "\n")
    LOG.info("SNOW-FAST APPROVED=%s checks=%s", approved, checks)
    LOG.info("v2a=%s teacher=%s fast=%s ci_depth=%s ci_brier=%s", s_v2a, s_v2, s_fast, ci_depth, ci_brier)


if __name__ == "__main__":
    main()
