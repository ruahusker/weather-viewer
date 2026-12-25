"""Pure-NumPy Knowledge Distillation for Ceiling, Ranges, SurfaceResponse & Gust specialists.

Distills our 4 approved 3-seed PyTorch residual ensembles into compact float32 SiLU MLPs
(h1=80, h2=48, transposed weights in .npz, version=2) that execute in ~0.7-1.0 s/hr each
at OMP_NUM_THREADS=1 on 1.87M CONUS cells with ZERO PyTorch at inference time.

Strict chronology (100% observation-only, zero HRRR/NWP/reanalysis/USCRN inputs):
  - Train KD    : strictly 2020-2024 strict18 datasets (pre-2025)
  - Cal/Freeze  : strictly 2025 blend dev datasets -> selection.json
  - Verify      : untouched 2026 holdout with each teacher's exact promotion gates

CLI:
  python -m pipeline.plains.distill_specialists_fast {ceiling,ranges,residual,gusts,all}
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

from . import (
    calibrate_gusts_v21 as cg21,
    ceiling as ceil_mod,
    gusts as gusts_mod,
    ranges as ranges_mod,
    seasonal,
    surface_response as sr_mod,
    train_ceiling_v2 as tc2,
    train_gusts as tg1,
    train_gusts_v2 as tg2,
    train_ranges_v2 as tr2,
    train_response as tr1,
    train_response_v2 as trv2,
)
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .coverage import HORIZON
from .observations import KT_MPH
from .precip import GROUPS
from .precip_cases import WIDTH
from .range_samples import load as load_range_samples
from .train_ceiling import inputs as ceil_inputs, load as load_ceil_rows, truth as ceil_truth
from .train_ranges import infer as infer_v2a_ranges, inputs as range_inputs, score as score_ranges
from .training import parse_date

LOG = logging.getLogger(__name__)
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
STRICT_HYDRO = ROOT / "training" / "strict18" / "hydro" / "cases.npy"
STRICT_HYDRO_META = ROOT / "training" / "strict18" / "hydro" / "cases.json"
STUDENT_VERSION = 2
FAST_H1 = 80
FAST_H2 = 48


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class FastMLPNet(nn.Module):
    """Compact 2-hidden-layer SiLU MLP mirroring FastMLPNumPy identically."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        h1: int = FAST_H1,
        h2: int = FAST_H2,
        clamp_lo: float = -6.0,
        clamp_hi: float = 6.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.h1 = h1
        self.h2 = h2
        self.clamp_lo = float(clamp_lo)
        self.clamp_hi = float(clamp_hi)
        self.register_buffer("center", torch.zeros(in_dim))
        self.register_buffer("scale", torch.ones(in_dim))
        self.fc1 = nn.Linear(in_dim, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, out_dim)

    def forward(self, x: Tensor) -> Tensor:
        xn = ((x - self.center) / self.scale).clamp(self.clamp_lo, self.clamp_hi)
        h = F.silu(self.fc1(xn))
        h = F.silu(self.fc2(h))
        return self.fc3(h)


def save_fast_npz(model: FastMLPNet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            version=np.int32(STUDENT_VERSION),
            in_dim=np.int32(model.in_dim),
            out_dim=np.int32(model.out_dim),
            clamp_lo=np.float32(model.clamp_lo),
            clamp_hi=np.float32(model.clamp_hi),
            center=model.center.detach().cpu().numpy().astype(np.float32),
            scale=model.scale.detach().cpu().numpy().astype(np.float32),
            w1=model.fc1.weight.detach().cpu().numpy().T.astype(np.float32),
            b1=model.fc1.bias.detach().cpu().numpy().astype(np.float32),
            w2=model.fc2.weight.detach().cpu().numpy().T.astype(np.float32),
            b2=model.fc2.bias.detach().cpu().numpy().astype(np.float32),
            w3=model.fc3.weight.detach().cpu().numpy().T.astype(np.float32),
            b3=model.fc3.bias.detach().cpu().numpy().astype(np.float32),
        )
    tmp.replace(path)


class FastMLPNumPy:
    """Zero-PyTorch pure-NumPy float32 GEMM inference for distilled specialist MLPs."""

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        clamp_lo: float,
        clamp_hi: float,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        self.center = np.ascontiguousarray(center, dtype=np.float32)
        self.inv_scale = np.ascontiguousarray(1.0 / np.maximum(scale, 1e-6), dtype=np.float32)
        self.clamp_lo = float(clamp_lo)
        self.clamp_hi = float(clamp_hi)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w3 = np.ascontiguousarray(w3, dtype=np.float32)
        self.b3 = np.ascontiguousarray(b3, dtype=np.float32)
        self.in_dim = int(len(self.center))
        self.out_dim = int(len(self.b3))

    @classmethod
    def load(cls, path: Path) -> FastMLPNumPy:
        with np.load(path, allow_pickle=False) as d:
            if int(d["version"]) != STUDENT_VERSION:
                raise ValueError(f"Unsupported FastMLPNumPy version: {int(d['version'])}")
            obj = cls(
                d["center"],
                d["scale"],
                float(d["clamp_lo"]),
                float(d["clamp_hi"]),
                d["w1"],
                d["b1"],
                d["w2"],
                d["b2"],
                d["w3"],
                d["b3"],
            )
        for arr in (obj.center, obj.inv_scale, obj.w1, obj.b1, obj.w2, obj.b2, obj.w3, obj.b3):
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite weights in FastMLPNumPy")
        return obj

    def forward_raw(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        out = np.empty((n, self.out_dim), dtype=np.float32)
        if n == 0:
            return out
        buf = np.empty((min(32768, n), self.in_dim), dtype=np.float32)
        for i in range(0, n, 32768):
            j = min(i + 32768, n)
            xb = buf[: j - i]
            np.subtract(x[i:j], self.center, out=xb, dtype=np.float32)
            xb *= self.inv_scale
            np.clip(xb, self.clamp_lo, self.clamp_hi, out=xb)
            h = xb @ self.w1 + self.b1
            h *= expit(h)
            h = h @ self.w2 + self.b2
            h *= expit(h)
            out[i:j] = h @ self.w3 + self.b3
        return out


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z, dtype=np.float32)
    e /= e.sum(axis=1, keepdims=True)
    return e


def _gust_prior_np(raw_x: np.ndarray) -> np.ndarray:
    bins = np.arange(gusts_mod.BINS, dtype=np.float32)
    center = (1.02 * raw_x[:, 4] + 0.41 * raw_x[:, 5] + 1.8) / KT_MPH
    width = 1.5 + 0.061 * center + 0.75 * np.sqrt(np.maximum(raw_x[:, 25], 1.0))
    r = (bins[None, :] - center[:, None]) / width[:, None]
    return (-2.5 * np.log1p(0.25 * r * r)).astype(np.float32)


def _gust_prior_torch(raw_x: Tensor, bins: Tensor) -> Tensor:
    center = (1.02 * raw_x[:, 4] + 0.41 * raw_x[:, 5] + 1.8) / KT_MPH
    width = 1.5 + 0.061 * center + 0.75 * torch.sqrt(raw_x[:, 25].clamp_min(1.0))
    r = (bins[None, :] - center[:, None]) / width[:, None]
    return -2.5 * torch.log1p(0.25 * r.square())


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _load_strict_hydro_sample(max_rows: int, seed: int) -> np.ndarray:
    meta = json.loads(STRICT_HYDRO_META.read_text())
    src_end = int(meta["source"]["end"] if "source" in meta else meta["end"])
    if src_end > parse_date("2025-01-01"):
        raise ValueError(f"strict18/hydro overlaps 2025 dev: end={src_end}")
    rng = np.random.default_rng(seed)
    mm = np.load(STRICT_HYDRO, mmap_mode="r")
    take = min(len(mm), max_rows)
    sel = np.sort(rng.choice(len(mm), size=take, replace=False))
    x = np.empty((take, WIDTH), dtype=np.float32)
    for i in range(0, take, 200000):
        sl = slice(i, min(i + 200000, take))
        x[sl] = mm[sel[sl]]["x"].astype(np.float32)
    ok = np.isfinite(x).all(axis=1)
    x = x[ok]
    LOG.info("Loaded %d/%d finite strict18/hydro 2020-2024 rows", len(x), take)
    return x


def _fit_fast_mlp(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_dv: np.ndarray,
    y_dv: np.ndarray,
    *,
    in_dim: int,
    out_dim: int,
    clamp_lo: float,
    clamp_hi: float,
    loss_fn,
    dev_fn,
    out_npz: Path,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    tag_name: str,
    prior_tr: np.ndarray | None = None,
    prior_dv: np.ndarray | None = None,
    ema_decay: float = 0.998,
    h1: int = FAST_H1,
    h2: int = FAST_H2,
) -> Path:
    device = training_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = FastMLPNet(in_dim, out_dim, h1, h2, clamp_lo, clamp_hi)
    center = x_tr.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = x_tr.std(axis=0, dtype=np.float64).clip(min=1e-4).astype(np.float32)
    model.center.copy_(torch.from_numpy(center))
    model.scale.copy_(torch.from_numpy(scale))
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_tr_t = torch.from_numpy(x_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    p_tr_t = torch.from_numpy(prior_tr).to(device) if prior_tr is not None else None

    best_val, best_step, best_tag = float("inf"), 0, "raw"
    check_every = max(1000, steps // 10)
    t0 = time.time()
    last_s = 0.0
    losses = []

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        idx = torch.from_numpy(rng.integers(0, len(x_tr), size=batch_size, dtype=np.int32)).to(device)
        xb = x_tr_t.index_select(0, idx)
        yb = y_tr_t.index_select(0, idx)
        pb = p_tr_t.index_select(0, idx) if p_tr_t is not None else None

        warm = min(1.0, step / 400.0)
        cos = 0.03 + 0.485 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        out = model(xb)
        loss = loss_fn(out, yb, pb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, ema_decay if step > 400 else 0.96)
        losses.append(float(loss.detach()))
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            vr = dev_fn(model, x_dv, y_dv, prior_dv, device)
            ve = dev_fn(ema, x_dv, y_dv, prior_dv, device)
            val, net, tag = (ve, ema, "ema") if ve <= vr else (vr, model, "raw")
            if val < best_val:
                best_val, best_step, best_tag = val, step, tag
                save_fast_npz(net, out_npz)
            LOG.info(
                "%s %d/%d loss=%.5f raw=%.5f ema=%.5f best=%.5f@%d(%s) (%.1fs)",
                tag_name, step, steps, float(np.mean(losses)), vr, ve, best_val, best_step, best_tag,
                time.time() - t0,
            )
            losses = []
    LOG.info("Saved best %s -> %s (SHA %s)", tag_name, out_npz, _sha(out_npz))
    return out_npz


# ---------------------------------------------------------------------------
# 1. Ceiling (w4_ceiling_fast_v1)
# ---------------------------------------------------------------------------
def distill_ceiling() -> Path:
    out_root = ROOT / "training" / "priority_20261225" / "w4_ceiling_fast_v1"
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_root = tc2.OUT_ROOT
    tr_path, dv_path, te_path = tc2._data_paths()
    tr_rows = load_ceil_rows(tr_path, selection=False)
    dv_rows = load_ceil_rows(dv_path, selection=True)
    if tr_rows["valid"].max() >= np.min(dv_rows["valid"] - dv_rows["lead"]):
        raise ValueError("Overlapping ceiling train/dev periods")

    x_tr = ceil_inputs(tr_rows)
    x_dv = ceil_inputs(dv_rows)
    device = training_device()
    teachers = [tc2._load_member(teacher_root / f"ceil-{i}.pt", device)[0] for i in (1, 2, 3)]
    tp_tr = tc2._ensemble_probs(teachers, x_tr, device)
    tp_dv = tc2._ensemble_probs(teachers, x_dv, device)
    del teachers

    def _loss(logits: Tensor, tp: Tensor, _p) -> Tensor:
        log_sp = F.log_softmax(logits, dim=-1)
        sp = log_sp.exp()
        kl = (tp * (tp.clamp_min(1e-7).log() - log_sp)).sum(dim=-1).mean()
        crps = (sp.cumsum(dim=-1) - tp.cumsum(dim=-1)).square().sum(dim=-1).mean()
        return kl + 0.35 * crps

    @torch.inference_mode()
    def _dev(m: FastMLPNet, xd: np.ndarray, td: np.ndarray, _p, dev: torch.device) -> float:
        m.eval()
        kl_s = 0.0
        n = len(xd)
        for i in range(0, n, 32768):
            xb = torch.from_numpy(xd[i : i + 32768]).to(dev)
            lsm = F.log_softmax(m(xb), dim=-1).cpu().numpy().astype(np.float64)
            tpb = td[i : i + 32768].astype(np.float64)
            kl_s += float((tpb * (np.log(np.clip(tpb, 1e-7, 1.0)) - lsm)).sum())
        return kl_s / max(n, 1)

    npz_path = _fit_fast_mlp(
        x_tr, tp_tr, x_dv, tp_dv,
        in_dim=ceil_mod.N_INPUTS, out_dim=tc2.N_CLASSES, clamp_lo=-6.0, clamp_hi=6.0,
        loss_fn=_loss, dev_fn=_dev, out_npz=out_root / "ceil_student.npz",
        steps=18000, batch_size=2048, lr=3.0e-3, seed=10101, tag_name="CEIL-KD",
    )

    # Freeze strictly on 2025 dev
    student = FastMLPNumPy.load(npz_path)
    p_dv = _softmax_np(student.forward_raw(x_dv))
    y_dv_ft = ceil_truth(dv_rows)
    y_dv_cls = ceil_mod.category(y_dv_ft).astype(np.int64)
    v2a = ceil_mod.Ceiling.load(RELEASE_V2A / "ceiling.npz")
    files = {"ceil_student.npz": _sha(npz_path)}
    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "CeilingFastNumPy-v1",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "dev_fast": tc2._summarize_bands(tc2._per_row_metrics(p_dv, y_dv_cls, y_dv_ft), dv_rows["lead"]),
        "dev_v2a": tc2._summarize_bands(tc2._per_row_metrics(tc2._v2a_probs(v2a, x_dv), y_dv_cls, y_dv_ft), dv_rows["lead"]),
        "chronology": "KD=2020-2024 (strict18/sky.npy), freeze=2025 (blend/sky.npy), test=2026 (blend/sky-test.npy)",
    }
    sel_path = out_root / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))

    # Verify untouched 2026 holdout (exact 4/4 gates from train_ceiling_v2.py)
    te_rows = load_ceil_rows(te_path, selection=False)
    x_te = ceil_inputs(te_rows)
    y_ft = ceil_truth(te_rows)
    y_cls = ceil_mod.category(y_ft).astype(np.int64)
    leads = te_rows["lead"]
    weeks = te_rows["valid"] // 168
    m_v2 = tc2._per_row_metrics(_softmax_np(student.forward_raw(x_te)), y_cls, y_ft)
    m_v2a = tc2._per_row_metrics(tc2._v2a_probs(v2a, x_te), y_cls, y_ft)
    sc_v2 = tc2._summarize_bands(m_v2, leads)
    sc_v2a = tc2._summarize_bands(m_v2a, leads)
    fcst_keys = [f"{lo}-{hi}" for lo, hi in tc2.FORECAST_BANDS]
    all_keys = [*fcst_keys, "1-60"]
    f_mask = leads >= 1
    ci_overall = {
        "nll_v2_minus_v2a": tc2._bootstrap_diff(m_v2["nll"][f_mask], m_v2a["nll"][f_mask], weeks[f_mask]),
        "crps_v2_minus_v2a": tc2._bootstrap_diff(m_v2["crps"][f_mask], m_v2a["crps"][f_mask], weeks[f_mask]),
        "mae_ft_v2_minus_v2a": tc2._bootstrap_diff(m_v2["ae_ft"][f_mask], m_v2a["ae_ft"][f_mask], weeks[f_mask]),
        "brier_ifr_v2_minus_v2a": tc2._bootstrap_diff(m_v2["b_ifr"][f_mask], m_v2a["b_ifr"][f_mask], weeks[f_mask]),
        "brier_mvfr_v2_minus_v2a": tc2._bootstrap_diff(m_v2["b_mvfr"][f_mask], m_v2a["b_mvfr"][f_mask], weeks[f_mask]),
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
        "files": files,
        "selection_sha256": _sha(sel_path),
        "rows": int(len(te_rows)),
        "weeks": int(len(np.unique(weeks))),
        "gate_checks": gate_checks,
        "ci95_overall_1_60": ci_overall,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_root / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("CEIL-FAST APPROVED=%s checks=%s nll=%.4f->%.4f mae=%.0f->%.0f", report["approved"], gate_checks,
             sc_v2a["1-60"]["nll"], sc_v2["1-60"]["nll"], sc_v2a["1-60"]["mae_ft"], sc_v2["1-60"]["mae_ft"])
    return out_root / "verification_2026.json"


# ---------------------------------------------------------------------------
# 2. Ranges (w5_ranges_fast_v1)
# ---------------------------------------------------------------------------
def distill_ranges() -> Path:
    out_root = ROOT / "training" / "priority_20261225" / "w5_ranges_fast_v1"
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_root = tr2.OUT_ROOT
    tr_path, dv_path, te_path = tr2._data_paths()
    tr_rows, _ = load_range_samples(tr_path, False)
    dv_rows, _ = load_range_samples(dv_path, True)
    if tr_rows["valid"].max() >= np.min(dv_rows["valid"] - dv_rows["lead"]):
        raise ValueError("Overlapping ranges train/dev periods")

    x_tr = range_inputs(tr_rows)
    x_dv = range_inputs(dv_rows)
    device = training_device()
    teachers = [tr2._load_member(teacher_root / f"ranges-{i}.pt", device)[0] for i in (1, 2, 3)]
    t_tr_dist = tr2._ensemble_distances(teachers, tr_rows, device)
    t_dv_dist = tr2._ensemble_distances(teachers, dv_rows, device)
    del teachers
    sc_tr = ranges_mod.scale(tr_rows["base"], tr_rows["lead"])[:, None, :]
    sc_dv = ranges_mod.scale(dv_rows["base"], dv_rows["lead"])[:, None, :]
    y_tr = np.log(np.maximum(t_tr_dist / np.maximum(sc_tr, 1e-6), 1e-4)).reshape(-1, tr2.OUT_DIM).astype(np.float32)
    y_dv = np.log(np.maximum(t_dv_dist / np.maximum(sc_dv, 1e-6), 1e-4)).reshape(-1, tr2.OUT_DIM).astype(np.float32)

    def _loss(raw: Tensor, yt: Tensor, _p) -> Tensor:
        return F.smooth_l1_loss(1.1 * torch.tanh(raw), yt, beta=0.05)

    @torch.inference_mode()
    def _dev(m: FastMLPNet, xd: np.ndarray, yd: np.ndarray, _p, dev: torch.device) -> float:
        m.eval()
        s = 0.0
        n = len(xd)
        for i in range(0, n, 32768):
            xb = torch.from_numpy(xd[i : i + 32768]).to(dev)
            pred = (1.1 * torch.tanh(m(xb))).cpu().numpy().astype(np.float64)
            s += float(np.abs(pred - yd[i : i + 32768].astype(np.float64)).sum())
        return s / max(n * tr2.OUT_DIM, 1)

    npz_path = _fit_fast_mlp(
        x_tr, y_tr, x_dv, y_dv,
        in_dim=tr2.IN_DIM, out_dim=tr2.OUT_DIM, clamp_lo=-5.0, clamp_hi=5.0,
        loss_fn=_loss, dev_fn=_dev, out_npz=out_root / "ranges_student.npz",
        steps=18000, batch_size=2048, lr=2.5e-3, seed=10202, tag_name="RANGES-KD",
    )

    student = FastMLPNumPy.load(npz_path)

    def _pred_dist(rows: np.ndarray, x: np.ndarray) -> np.ndarray:
        mult = np.exp(1.1 * np.tanh(student.forward_raw(x))).reshape(-1, 2, 3)
        return ranges_mod.scale(rows["base"], rows["lead"])[:, None, :] * mult

    dist_dv = _pred_dist(dv_rows, x_dv)
    gain = np.ones(3, dtype=np.float32)
    grid = np.linspace(0.85, 1.15, 31, dtype=np.float32)
    truth_dv = dv_rows["truth"].astype(np.float32)
    for j, name in enumerate(ranges_mod.FIELDS):
        best_s, best_g = float("inf"), 1.0
        for g in grid:
            trial = gain.copy()
            trial[j] = float(g)
            b = tr2._apply_gain_limits(dv_rows, dist_dv, trial)
            lo_b, hi_b, y = b[:, 0, j], b[:, 1, j], truth_dv[:, j]
            cov = float(((lo_b <= y) & (hi_b >= y)).mean())
            if abs(cov - 0.80) > 0.02:
                continue
            sc = float(ranges_mod.interval_score(lo_b, hi_b, y).mean(dtype=np.float64))
            if sc < best_s:
                best_s, best_g = sc, float(g)
        gain[j] = best_g
        LOG.info("RANGES-FAST 2025 dev %s gain=%.3f score=%.5f", name, best_g, best_s)

    gain_path = out_root / "gain.npy"
    np.save(gain_path, gain)
    files = {"ranges_student.npz": _sha(npz_path), "gain.npy": _sha(gain_path)}
    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "RangesFastNumPy-v1",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "gain": gain.tolist(),
        "chronology": "KD=2020-2024 (strict18/ranges.npy), freeze=2025 (blend/ranges.npy), test=2026",
    }
    sel_path = out_root / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))

    te_rows, te_meta = load_range_samples(te_path, False)
    x_te = range_inputs(te_rows)
    v2a = ranges_mod.Ranges.load(RELEASE_V2A / "ranges.npz")
    bounds_v2 = tr2._apply_gain_limits(te_rows, _pred_dist(te_rows, x_te), gain)
    bounds_v2a = ranges_mod.limits(te_rows["base"], infer_v2a_ranges(v2a, te_rows))
    sc_v2 = tr2._summarize_bands(te_rows, bounds_v2)
    sc_v2a = tr2._summarize_bands(te_rows, bounds_v2a)
    weeks = te_rows["valid"] // 168
    is_v2 = score_ranges(te_rows, bounds_v2)
    is_v2a = score_ranges(te_rows, bounds_v2a)
    ci_overall = {name: tr2._bootstrap_diff(is_v2[:, j], is_v2a[:, j], weeks) for j, name in enumerate(ranges_mod.FIELDS)}
    band_keys = [f"{lo}-{hi}" for lo, hi in tr2.ALL_BANDS]
    gate_checks = {
        "interval_score_lower_all_3_fields_overall": all(sc_v2["1-60"][name]["score"] < sc_v2a["1-60"][name]["score"] for name in ranges_mod.FIELDS),
        "coverage_within_3pct_of_80_all_3_fields": all(abs(sc_v2["1-60"][name]["coverage"] - 0.80) <= 0.03 for name in ranges_mod.FIELDS),
        "no_band_regression_gt_05pct": all(
            sc_v2[k][name]["score"] <= sc_v2a[k][name]["score"] * 1.005 for k in band_keys for name in ranges_mod.FIELDS
        ),
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(te_rows["valid"].max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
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
    for fn in ("verification_2026.json", "verification.json"):
        (out_root / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("RANGES-FAST APPROVED=%s checks=%s", report["approved"], gate_checks)
    return out_root / "verification_2026.json"


# ---------------------------------------------------------------------------
# 3. Surface Response (w4_response_fast_v1)
# ---------------------------------------------------------------------------
def distill_residual(h1: int = 128, h2: int = 96, steps: int = 30000, beta: float = 0.02, tag: str = "w4_response_fast_v2") -> Path:
    out_root = ROOT / "training" / "priority_20261225" / tag
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_root = trv2.OUT_ROOT
    _, dev_path, test_path = trv2._data_paths()

    x_tr_raw = _load_strict_hydro_sample(2_400_000, seed=10301)
    z_tr = trv2.aug_features(x_tr_raw)
    _, x_dv_raw, y_dv, valid_dv = tr1.examples(dev_path, True, 1)
    rng = np.random.default_rng(10302)
    dv_sub_idx = np.sort(rng.choice(len(x_dv_raw), size=min(len(x_dv_raw), 100000), replace=False))
    z_dv_sub = trv2.aug_features(x_dv_raw[dv_sub_idx])

    device = training_device()
    teachers = [trv2._load_member(teacher_root / f"resp-{i}.pt", device)[0] for i in (1, 2, 3)]
    # Precompute teacher deltas directly on aug_features tensors in chunks.
    def _t_delta(z: np.ndarray) -> np.ndarray:
        out = np.zeros((len(z), len(sr_mod.CAP)), dtype=np.float64)
        with torch.inference_mode():
            for i in range(0, len(z), 32768):
                zb = torch.from_numpy(z[i : i + 32768]).to(device)
                acc = sum(m(zb) for m in teachers) / len(teachers)
                out[i : i + 32768] = acc.cpu().numpy()
        return out.astype(np.float32)

    y_tr = _t_delta(z_tr)
    y_dv_sub = _t_delta(z_dv_sub)
    del teachers, x_tr_raw

    cap_t = torch.from_numpy(sr_mod.CAP.copy()).to(device)

    def _loss(raw: Tensor, yt: Tensor, _p) -> Tensor:
        pred = torch.tanh(raw / cap_t) * cap_t
        return F.smooth_l1_loss(pred / cap_t, yt / cap_t, beta=beta)

    @torch.inference_mode()
    def _dev(m: FastMLPNet, xd: np.ndarray, yd: np.ndarray, _p, dev: torch.device) -> float:
        m.eval()
        cap_np = sr_mod.CAP.astype(np.float64)
        s = 0.0
        n = len(xd)
        for i in range(0, n, 32768):
            xb = torch.from_numpy(xd[i : i + 32768]).to(dev)
            pred = (torch.tanh(m(xb) / cap_t) * cap_t).cpu().numpy().astype(np.float64)
            s += float(np.abs((pred - yd[i : i + 32768].astype(np.float64)) / cap_np).sum())
        return s / max(n * len(cap_np), 1)

    npz_path = _fit_fast_mlp(
        z_tr, y_tr, z_dv_sub, y_dv_sub,
        in_dim=trv2.IN_DIM, out_dim=len(sr_mod.CAP), clamp_lo=-5.0, clamp_hi=5.0,
        loss_fn=_loss, dev_fn=_dev, out_npz=out_root / "resp_student.npz",
        steps=steps, batch_size=4096, lr=3.0e-3, seed=10303, tag_name="RESP-KD",
        h1=h1, h2=h2,
    )
    del z_tr, y_tr

    student = FastMLPNumPy.load(npz_path)

    def _pred_delta(x_raw: np.ndarray) -> np.ndarray:
        out = np.empty((len(x_raw), len(sr_mod.CAP)), dtype=np.float32)
        cap_np = sr_mod.CAP.astype(np.float32)
        for i in range(0, len(x_raw), 65536):
            z = trv2.aug_features(x_raw[i : i + 65536])
            out[i : i + 65536] = np.tanh(student.forward_raw(z) / cap_np) * cap_np
        return out

    delta_dv = _pred_delta(x_dv_raw)
    gain, report_25 = tr1.select(x_dv_raw, y_dv, valid_dv, delta_dv)
    gain_path = out_root / "gain.npy"
    np.save(gain_path, gain.astype(np.float32))
    files = {"resp_student.npz": _sha(npz_path), "gain.npy": _sha(gain_path)}
    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SurfaceResponseFastNumPy-v1",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "scores_2025": report_25,
        "chronology": "KD=2020-2024 (strict18/hydro 2.4M), freeze=2025 (blend/hydro), test=2026 (blend/test_hydro)",
    }
    sel_path = out_root / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))
    del x_dv_raw, y_dv, valid_dv, delta_dv

    meta_te, x_te, y_te, valid_te = trv2._load_test_2026(test_path)
    delta_v2 = _pred_delta(x_te)
    v2a = sr_mod.SurfaceResponse.load(RELEASE_V2A / "residual.pt")
    delta_v2a = v2a.predict(x_te)
    zero_gain = np.zeros((HORIZON + 1, len(sr_mod.CAP)), dtype=np.float32)
    pred_base = trv2._apply_gain_constrained(x_te, np.zeros_like(delta_v2), zero_gain)
    pred_v2a = trv2._apply_gain_constrained(x_te, delta_v2a, v2a.gain)
    pred_v2 = trv2._apply_gain_constrained(x_te, delta_v2, gain.astype(np.float32))
    leads = x_te[:, 25]
    weeks = valid_te // 168
    scores = {}
    for lo, hi in [*GROUPS, (1, HORIZON)]:
        mask = (leads >= lo) & (leads <= hi)
        scores[f"{lo}-{hi}"] = {
            "raw_base": trv2._score_band(pred_base[mask], y_te[mask]),
            "v2a_live": trv2._score_band(pred_v2a[mask], y_te[mask]),
            "v2_candidate": trv2._score_band(pred_v2[mask], y_te[mask]),
        }
    overall = scores[f"1-{HORIZON}"]
    ci_overall = {
        sr_mod.NAMES[j]: trv2._bootstrap_mae_diff(y_te[:, j] - pred_v2[:, j], y_te[:, j] - pred_v2a[:, j], weeks)
        for j in range(len(sr_mod.CAP))
    }
    mae_base = np.array([overall["raw_base"][n]["mae"] for n in sr_mod.NAMES])
    mae_v2a = np.array([overall["v2a_live"][n]["mae"] for n in sr_mod.NAMES])
    mae_v2 = np.array([overall["v2_candidate"][n]["mae"] for n in sr_mod.NAMES])
    rmse_v2a = np.array([overall["v2a_live"][n]["rmse"] for n in sr_mod.NAMES])
    rmse_v2 = np.array([overall["v2_candidate"][n]["rmse"] for n in sr_mod.NAMES])
    gate_checks = {
        "overall_mae_no_regression_any_channel": bool(np.all(mae_v2 <= mae_v2a + 0.002 * mae_base)),
        "core_temp_dew_wind_mslp_mean_mae_better": bool(
            np.mean(mae_v2[list(trv2.CORE_CHANNELS)] / mae_base[list(trv2.CORE_CHANNELS)])
            < np.mean(mae_v2a[list(trv2.CORE_CHANNELS)] / mae_base[list(trv2.CORE_CHANNELS)])
        ),
        "no_rmse_regression_gt_02pct": bool(np.all(rmse_v2 <= rmse_v2a * 1.002)),
        "at_least_3_core_channels_improved": bool(
            int(np.sum(mae_v2[list(trv2.CORE5_CHANNELS)] < mae_v2a[list(trv2.CORE5_CHANNELS)])) >= 3
        ),
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(valid_te.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "selection_sha256": _sha(sel_path),
        "source": meta_te,
        "pairs": int(len(valid_te)),
        "weeks": int(len(np.unique(weeks))),
        "gate_checks": gate_checks,
        "ci95_overall_v2_minus_v2a": ci_overall,
        "scores": scores,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_root / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("RESP-FAST APPROVED=%s checks=%s", report["approved"], gate_checks)
    return out_root / "verification_2026.json"


# ---------------------------------------------------------------------------
# 4. Gusts (w3_gusts_fast_v1) — distills the FULL v2.1 lead-blended raw PDF!
# ---------------------------------------------------------------------------
def distill_gusts(reuse: bool = False, h1: int = 128, h2: int = 96, steps: int = 30000, tag: str = "w3_gusts_fast_v2") -> Path:
    out_root = ROOT / "training" / "priority_20261225" / tag
    out_root.mkdir(parents=True, exist_ok=True)
    teacher_root = cg21.OUT_ROOT
    t_cal = json.loads((teacher_root / "calibration_v21.json").read_text())
    t_weights = {k: float(v) for k, v in t_cal["weights_by_band"].items()}

    train_path, dev_path, test_path = tg2._data_paths()
    train_data, train_labels = tg1.examples(train_path)
    history = tg1.reference(train_labels, train_data.source["start"])
    del train_data, train_labels
    dev_data, _ = tg1.examples(dev_path, selection=True)
    v2a = gusts_mod.GustModel.load(RELEASE_V2A / "gusts.pt")
    npz_path = out_root / "gust_student.npz"

    if reuse and npz_path.is_file():
        LOG.info("Reusing existing GUST-KD student %s (SHA %s)", npz_path, _sha(npz_path))
    else:
        x_tr_raw = _load_strict_hydro_sample(2_400_000, seed=10401)
        aug_tr = tg2.augment_features(x_tr_raw)
        rng = np.random.default_rng(10402)
        dv_sub_idx = np.sort(rng.choice(len(dev_data.x), size=min(len(dev_data.x), 80000), replace=False))
        x_dv_sub = dev_data.x[dv_sub_idx].astype(np.float32)
        aug_dv_sub = tg2.augment_features(x_dv_sub)

        device = training_device()
        teachers = [tg2._load_member(teacher_root / f"gust-{i}.pt", device)[0] for i in (1, 2, 3)]

        def _blended_teacher_pdf(raw_x: np.ndarray, aug_x: np.ndarray) -> np.ndarray:
            leads = np.rint(raw_x[:, 25]).astype(np.int64)
            out = np.empty((len(raw_x), gusts_mod.BINS), dtype=np.float32)
            for bname, lo, hi in cg21.LEAD_BANDS:
                m = (leads >= lo) & (leads <= hi)
                if not m.any():
                    continue
                w = t_weights[bname]
                if w <= 0.0:
                    pdf = cg21.predict_v2a_pdf(v2a, raw_x[m])
                elif w >= 1.0:
                    pdf = tg2._ensemble_pdf(teachers, raw_x[m], device)
                else:
                    p2 = tg2._ensemble_pdf(teachers, raw_x[m], device)
                    pa = cg21.predict_v2a_pdf(v2a, raw_x[m])
                    pdf = w * p2 + (1.0 - w) * pa
                pdf /= np.maximum(pdf.sum(axis=1, keepdims=True), 1e-20)
                out[m] = pdf.astype(np.float32)
            # Fallback for any lead outside [1..60]
            outside = (leads < 1) | (leads > 60)
            if outside.any():
                out[outside] = cg21.predict_v2a_pdf(v2a, raw_x[outside])
            return out

        tp_tr = _blended_teacher_pdf(x_tr_raw, aug_tr)
        tp_dv_sub = _blended_teacher_pdf(x_dv_sub, aug_dv_sub)
        p_tr = _gust_prior_np(x_tr_raw)
        p_dv_sub = _gust_prior_np(x_dv_sub)
        del teachers, x_tr_raw

        def _loss(delta_logits: Tensor, tp: Tensor, prior: Tensor) -> Tensor:
            logits = delta_logits + prior
            log_sp = F.log_softmax(logits, dim=-1)
            sp = log_sp.exp()
            kl = (tp * (tp.clamp_min(1e-7).log() - log_sp)).sum(dim=-1).mean()
            crps = (sp.cumsum(dim=-1) - tp.cumsum(dim=-1)).square().sum(dim=-1).mean()
            return kl + 0.25 * crps

        @torch.inference_mode()
        def _dev(m: FastMLPNet, xd: np.ndarray, td: np.ndarray, pd: np.ndarray, dev: torch.device) -> float:
            m.eval()
            kl_s = 0.0
            n = len(xd)
            for i in range(0, n, 32768):
                xb = torch.from_numpy(xd[i : i + 32768]).to(dev)
                pb = torch.from_numpy(pd[i : i + 32768]).to(dev)
                lsm = F.log_softmax(m(xb) + pb, dim=-1).cpu().numpy().astype(np.float64)
                tpb = td[i : i + 32768].astype(np.float64)
                kl_s += float((tpb * (np.log(np.clip(tpb, 1e-7, 1.0)) - lsm)).sum())
            return kl_s / max(n, 1)

        in_dim = WIDTH + tg2.EXTRA_FEATURES
        npz_path = _fit_fast_mlp(
            aug_tr, tp_tr, aug_dv_sub, tp_dv_sub,
            in_dim=in_dim, out_dim=gusts_mod.BINS, clamp_lo=-6.0, clamp_hi=6.0,
            loss_fn=_loss, dev_fn=_dev, out_npz=npz_path,
            steps=steps, batch_size=4096, lr=3.0e-3, seed=10403, tag_name="GUST-KD",
            prior_tr=p_tr, prior_dv=p_dv_sub,
            h1=h1, h2=h2,
        )
        del aug_tr, tp_tr, p_tr

    student = FastMLPNumPy.load(npz_path)

    def _pred_student_pdf(raw_x: np.ndarray) -> np.ndarray:
        out = np.empty((len(raw_x), gusts_mod.BINS), dtype=np.float32)
        for i in range(0, len(raw_x), 65536):
            rx = raw_x[i : i + 65536].astype(np.float32, copy=False)
            ax = tg2.augment_features(rx)
            out[i : i + 65536] = _softmax_np(student.forward_raw(ax) + _gust_prior_np(rx))
        return out

    # Fit per-band tail calibration strictly on 2025 dev (zero v2a PyTorch at inference!)
    pdf_dv = _pred_student_pdf(dev_data.x)
    tails_by_band: dict[str, list] = {}
    for bname, lo, hi in cg21.LEAD_BANDS:
        m = (dev_data.lead >= lo) & (dev_data.lead <= hi)
        sub = tg1.Observed(
            x=dev_data.x[m], peak=dev_data.peak[m], valid=dev_data.valid[m],
            lead=dev_data.lead[m], station=dev_data.station[m], source=dev_data.source,
        )
        co, _ = tg1.tune_tails(sub, gusts_mod.fields(pdf_dv[m]))
        tails_by_band[bname] = co.tolist()
        LOG.info("GUST-FAST 2025 dev F%s tails=%s", bname, co.tolist())

    cal = {
        "method": "distilled_v21_numpy",
        "teacher_weights_by_band": t_weights,
        "tails_by_band": tails_by_band,
    }
    cal_path = out_root / "calibration_fast_v1.json"
    cal_path.write_text(json.dumps(cal, indent=2))
    files = {"gust_student.npz": _sha(npz_path), "calibration_fast_v1.json": _sha(cal_path)}
    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "GustFastNumPy-v1",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "calibration": cal,
        "chronology": "KD=2020-2024 (strict18/hydro 2.4M) from v2.1 blended PDF; tails=2025 dev; test=2026",
    }
    sel_path = out_root / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2))

    # Verify untouched 2026 holdout (exact 5/5 Pareto gates from calibrate_gusts_v21.py)
    test_data, _ = tg1.examples(test_path, selection=False)
    pdf_te = _pred_student_pdf(test_data.x)
    pred_fast = np.empty((len(test_data.lead), len(gusts_mod.PRODUCTS)), dtype=np.float32)
    for bname, lo, hi in cg21.LEAD_BANDS:
        m = (test_data.lead >= lo) & (test_data.lead <= hi)
        if not m.any():
            continue
        co = np.asarray(tails_by_band[bname], dtype=np.float32)
        pf = gusts_mod.redistribute(pdf_te[m], co) if not np.array_equal(co, gusts_mod.IDENTITY) else pdf_te[m]
        pred_fast[m] = gusts_mod.fields(pf)
    pred_v2a = v2a.predict(test_data.x)
    sc_v2 = tg2._score_predictions(test_data, pred_fast, history)["groups"]
    sc_v2a = tg2._score_predictions(test_data, pred_v2a, history)["groups"]

    band_keys = [f"{lo}-{hi}" for lo, hi in tg1.BANDS]
    p50, p90, p40, p50t = gusts_mod.PRODUCTS
    gate_checks = {
        "q50_pinball_and_mae_better_all_bands": (
            all(sc_v2[k][p50]["pinball"] <= sc_v2a[k][p50]["pinball"] and sc_v2[k][p50]["mae"] <= sc_v2a[k][p50]["mae"] for k in band_keys)
            and sc_v2[band_keys[-1]][p50]["pinball"] < sc_v2a[band_keys[-1]][p50]["pinball"]
            and abs(sc_v2[band_keys[-1]][p50]["coverage"] - 0.5) <= 0.05
        ),
        "q90_pinball_better_all_bands": (
            all(sc_v2[k][p90]["pinball"] <= sc_v2a[k][p90]["pinball"] for k in band_keys)
            and sc_v2[band_keys[-1]][p90]["pinball"] < sc_v2a[band_keys[-1]][p90]["pinball"]
            and abs(sc_v2[band_keys[-1]][p90]["coverage"] - 0.9) <= 0.05
        ),
        "gust40_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v2[band_keys[-1]][p40]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p40]["brier_skill"] or -1)
            and all((sc_v2[k][p40]["brier_skill"] or -1) >= (sc_v2a[k][p40]["brier_skill"] or -1) - 0.002 for k in band_keys)
        ),
        "gust50_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v2[band_keys[-1]][p50t]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p50t]["brier_skill"] or -1)
            and all((sc_v2[k][p50t]["brier_skill"] or -1) >= (sc_v2a[k][p50t]["brier_skill"] or -1) - 0.002 for k in band_keys)
        ),
        "all_4_products_eligible_2026": set(tg1.eligible(sc_v2)) == set(gusts_mod.PRODUCTS),
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(test_data.valid.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "selection_sha256": _sha(sel_path),
        "calibration": cal,
        "samples": int(len(test_data.x)),
        "sites": int(len(np.unique(test_data.station))),
        "gate_checks": gate_checks,
        "v2": sc_v2,
        "v2a": sc_v2a,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_root / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("GUST-FAST APPROVED=%s checks=%s", report["approved"], gate_checks)
    return out_root / "verification_2026.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("target", choices=("ceiling", "ranges", "residual", "gusts", "all"))
    ap.add_argument("--reuse", action="store_true", help="Reuse saved student .npz for gusts")
    args = ap.parse_args()
    targets = ("ceiling", "ranges", "residual", "gusts") if args.target == "all" else (args.target,)
    fn_map = {
        "ceiling": distill_ceiling,
        "ranges": distill_ranges,
        "residual": distill_residual,
        "gusts": lambda: distill_gusts(reuse=args.reuse),
    }
    for t in targets:
        LOG.info("=== DISTILLING %s ===", t.upper())
        fn_map[t]()


if __name__ == "__main__":
    main()
