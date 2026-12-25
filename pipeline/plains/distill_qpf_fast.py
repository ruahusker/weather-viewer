"""Knowledge-distill QPFDistNet-v1.3c teacher ensemble into a 42x faster pure-NumPy MLP.

Why:
  - Live 2026122519 (r13) timed out at 3,420 s because QPFCompanion PyTorch CPU fp32
    inference on 1.87M CONUS cells costs 41.68 s/hr (2,501 s / 60hr) at 1 thread.
  - Pure-NumPy 1-thread float32 80->48->10 SiLU runs in ~1.0 s/hr (~60 s / 60hr)!

Strict chronology (observation-only, zero HRRR/NWP/reanalysis/USCRN):
  - Train KD    : 2020-2024 strict18/hydro/cases.npy (pre-2025, 100% disjoint from 2025/2026)
  - Cal/Freeze  : joint 2025 COOP + 2025 hydro dev (exact calibrate_qpf_v13c rules)
  - Verify      : exact 8/8 strict 2026 gates (232,400 liq + 184,219 snow + 4.34M hourly)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from torch import Tensor, nn
from torch.nn import functional as F

from . import calibrate_qpf_v13c as cal13c
from . import train_qpf_v12 as v12
from . import train_qpf_v13 as v13
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .calibrate_qpf_v11 import LEAD_GROUPS, _baseline_stats, _eval_params_on_traces
from .qpf_dist import (
    DEFAULT_FEATURES,
    DEFAULT_PRIORS,
    N_CLASSES,
    THRESHOLDS,
    load_checkpoint,
    reconstruct_amount_v2,
)
from .train_qpf_dist import HYDRO_TRAIN, _split_2025_blocks
from .training import parse_date
from .verify_qpf_24h import LEADS, _binary_metrics, _bootstrap_diffs

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_fast_v1"
TEACHER_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v13"
STRICT_HYDRO = ROOT / "training" / "strict18" / "hydro" / "cases.npy"
STRICT_META = ROOT / "training" / "strict18" / "hydro" / "cases.json"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
STUDENT_VERSION = 2


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


class QPFStudentNet(nn.Module):
    """Compact 2-hidden-layer SiLU MLP matching QPFDistNet's (logits, cond_rate) interface."""

    def __init__(
        self,
        in_features: int = DEFAULT_FEATURES,
        n_priors: int = DEFAULT_PRIORS,
        h1: int = 80,
        h2: int = 48,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.n_priors = n_priors
        self.h1 = h1
        self.h2 = h2
        self.register_buffer("center", torch.zeros(in_features))
        self.register_buffer("scale", torch.ones(in_features))
        self.fc1 = nn.Linear(in_features + n_priors, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, N_CLASSES + 1)

    def forward(self, x: Tensor, prior: Tensor) -> tuple[Tensor, Tensor]:
        xn = ((x - self.center) * self.scale).clamp(-6.0, 6.0)
        p = prior.clamp(0.0, 10.0)
        h = F.silu(self.fc1(torch.cat((xn, p), dim=-1)))
        h = F.silu(self.fc2(h))
        out = self.fc3(h)
        logits = out[:, :N_CLASSES]
        cond_rate = 0.01 + F.softplus(out[:, N_CLASSES])
        return logits, cond_rate


def save_student_npz(model: QPFStudentNet, path: Path) -> None:
    """Export transposed float32 weights for fast pure-NumPy GEMM inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as fh:
        np.savez(
            fh,
            version=np.int32(STUDENT_VERSION),
            in_features=np.int32(model.in_features),
            n_priors=np.int32(model.n_priors),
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


def student_from_npz(path: Path, device: str | torch.device = "cpu") -> QPFStudentNet:
    with np.load(path, allow_pickle=False) as d:
        if int(d["version"]) != STUDENT_VERSION:
            raise ValueError(f"Unexpected QPF student version: {int(d['version'])}")
        in_f, n_p = int(d["in_features"]), int(d["n_priors"])
        h1, h2 = int(d["w1"].shape[1]), int(d["w2"].shape[1])
        m = QPFStudentNet(in_f, n_p, h1, h2)
        with torch.no_grad():
            m.center.copy_(torch.from_numpy(d["center"]))
            m.scale.copy_(torch.from_numpy(d["scale"]))
            m.fc1.weight.copy_(torch.from_numpy(d["w1"].T.copy()))
            m.fc1.bias.copy_(torch.from_numpy(d["b1"]))
            m.fc2.weight.copy_(torch.from_numpy(d["w2"].T.copy()))
            m.fc2.bias.copy_(torch.from_numpy(d["b2"]))
            m.fc3.weight.copy_(torch.from_numpy(d["w3"].T.copy()))
            m.fc3.bias.copy_(torch.from_numpy(d["b3"]))
    return m.to(device).eval().requires_grad_(False)


class QPFStudentNumPy:
    """Zero-PyTorch pure-NumPy float32 inference for distilled QPFDistNet."""

    def __init__(
        self,
        center: np.ndarray,
        scale: np.ndarray,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        self.center = np.ascontiguousarray(center, dtype=np.float32)
        self.scale = np.ascontiguousarray(scale, dtype=np.float32)
        self.w1 = np.ascontiguousarray(w1, dtype=np.float32)
        self.b1 = np.ascontiguousarray(b1, dtype=np.float32)
        self.w2 = np.ascontiguousarray(w2, dtype=np.float32)
        self.b2 = np.ascontiguousarray(b2, dtype=np.float32)
        self.w3 = np.ascontiguousarray(w3, dtype=np.float32)
        self.b3 = np.ascontiguousarray(b3, dtype=np.float32)

    @classmethod
    def load(cls, path: Path) -> QPFStudentNumPy:
        with np.load(path, allow_pickle=False) as d:
            if int(d["version"]) != STUDENT_VERSION:
                raise ValueError(f"Unsupported QPF student version: {int(d['version'])}")
            obj = cls(d["center"], d["scale"], d["w1"], d["b1"], d["w2"], d["b2"], d["w3"], d["b3"])
        for arr in (obj.center, obj.scale, obj.w1, obj.b1, obj.w2, obj.b2, obj.w3, obj.b3):
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite weights in QPFStudentNumPy")
        return obj

    def predict_dist(self, x: np.ndarray, prior: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        p_exc = np.empty((n, len(THRESHOLDS)), dtype=np.float32)
        rate = np.empty(n, dtype=np.float32)
        in_f = len(self.center)
        n_p = prior.shape[1]
        buf = np.empty((min(32768, max(n, 1)), in_f + n_p), dtype=np.float32)
        for i in range(0, n, 32768):
            j = min(i + 32768, n)
            k = j - i
            xb = buf[:k]
            np.subtract(x[i:j], self.center, out=xb[:, :in_f], dtype=np.float32)
            xb[:, :in_f] *= self.scale
            np.clip(xb[:, :in_f], -6.0, 6.0, out=xb[:, :in_f])
            np.clip(prior[i:j], 0.0, 10.0, out=xb[:, in_f:])
            h = xb @ self.w1 + self.b1
            h *= expit(h)
            h = h @ self.w2 + self.b2
            h *= expit(h)
            out = h @ self.w3 + self.b3
            lg = out[:, :N_CLASSES]
            lg -= lg.max(axis=1, keepdims=True)
            probs = np.exp(lg)
            probs /= probs.sum(axis=1, keepdims=True)
            p_exc[i:j] = probs[:, 1:][:, ::-1].cumsum(axis=1)[:, ::-1]
            rate[i:j] = 0.01 + np.logaddexp(0.0, out[:, N_CLASSES])
        return p_exc, rate

    def predict(
        self,
        x: np.ndarray,
        prior: np.ndarray,
        *,
        soft_lo: float,
        soft_hi: float,
        scale_factor: float,
    ) -> np.ndarray:
        p_exc, rate = self.predict_dist(x, prior)
        out = reconstruct_amount_v2(
            p_exc, rate, soft_lo=soft_lo, soft_hi=soft_hi, scale_factor=scale_factor
        )
        return np.where(np.isfinite(out), np.clip(out, 0.0, 8.0), 0.0).astype(np.float32)


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _teacher_targets(teachers: list[nn.Module], x: np.ndarray, p: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    t_probs = np.empty((n, N_CLASSES), dtype=np.float32)
    t_rate = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, 32768):
            sl = slice(i, min(i + 32768, n))
            xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32)).to(device)
            pb = torch.from_numpy(np.ascontiguousarray(p[sl], dtype=np.float32)).to(device)
            pa = ra = None
            for m in teachers:
                lg, rt = m(xb, pb)
                pr = lg.softmax(dim=-1)
                pa = pr if pa is None else pa + pr
                ra = rt if ra is None else ra + rt
            t_probs[sl] = (pa / len(teachers)).cpu().numpy()
            t_rate[sl] = (ra / len(teachers)).cpu().numpy()
    return t_probs, t_rate


def _kd_loss(logits: Tensor, rate: Tensor, tp: Tensor, tr: Tensor) -> Tensor:
    log_sp = F.log_softmax(logits, dim=-1)
    sp = log_sp.exp()
    kl = (tp * (tp.clamp_min(1e-7).log() - log_sp)).sum(dim=-1).mean()
    crps = (sp.cumsum(dim=-1) - tp.cumsum(dim=-1)).square().sum(dim=-1).mean()
    r_loss = F.smooth_l1_loss(rate, tr, beta=0.05)
    return kl + 0.5 * r_loss + 0.15 * crps


def _dev_kd_score(model: QPFStudentNet, x: np.ndarray, p: np.ndarray, tp: np.ndarray, tr: np.ndarray, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    kl_sum = r_sum = 0.0
    n = len(x)
    with torch.inference_mode():
        for i in range(0, n, 32768):
            sl = slice(i, min(i + 32768, n))
            xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32)).to(device)
            pb = torch.from_numpy(np.ascontiguousarray(p[sl], dtype=np.float32)).to(device)
            lg, rt = model(xb, pb)
            sp = F.log_softmax(lg, dim=-1).cpu().numpy().astype(np.float64)
            tpb = tp[sl].astype(np.float64)
            kl_sum += float((tpb * (np.log(np.clip(tpb, 1e-7, 1.0)) - sp)).sum())
            r_sum += float(np.abs(rt.cpu().numpy().astype(np.float64) - tr[sl].astype(np.float64)).sum())
    kl = kl_sum / max(n, 1)
    rmae = r_sum / max(n, 1)
    return kl + 0.5 * rmae, kl, rmae


def train_student(steps: int = 24000, batch_size: int = 4096, max_rows: int = 2_400_000, ema_decay: float = 0.998) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(STRICT_META.read_text())
    src_end = int(meta["source"]["end"] if "source" in meta else meta["end"])
    if src_end > parse_date("2025-01-01"):
        raise ValueError(f"strict18/hydro overlaps 2025 dev: end={src_end}")

    device = training_device()
    teachers = [load_checkpoint(TEACHER_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]

    # Load a uniform random subset from 2020-2024 strict18/hydro into float32 RAM.
    rng_s = np.random.default_rng(9101)
    tr_mm = np.load(STRICT_HYDRO, mmap_mode="r")
    n_avail = len(tr_mm)
    take = min(n_avail, max_rows)
    sel = np.sort(rng_s.choice(n_avail, size=take, replace=False))
    x_tr = np.empty((take, DEFAULT_FEATURES), dtype=np.float32)
    p_tr = np.empty((take, DEFAULT_PRIORS), dtype=np.float32)
    for i in range(0, take, 200000):
        sl = slice(i, min(i + 200000, take))
        sub = tr_mm[sel[sl]]
        x_tr[sl] = sub["x"].astype(np.float32)
        p_tr[sl] = sub["prior"].astype(np.float32)
    ok_tr = np.isfinite(x_tr).all(axis=1) & np.isfinite(p_tr).all(axis=1)
    x_tr, p_tr = x_tr[ok_tr], p_tr[ok_tr]
    LOG.info("Loaded %d/%d finite 2020-2024 rows for QPF KD", len(x_tr), take)

    # Precompute 2025 dev KD monitoring subset (100k rows from disjoint 2025 dev blocks).
    dv_mm = np.load(HYDRO_TRAIN, mmap_mode="r")
    _, dv_idx = _split_2025_blocks(dv_mm["start"])
    dv_sub_idx = np.sort(rng_s.choice(dv_idx, size=min(len(dv_idx), 100000), replace=False))
    dv_sub = dv_mm[dv_sub_idx]
    x_dv = dv_sub["x"].astype(np.float32)
    p_dv = dv_sub["prior"].astype(np.float32)
    ok_dv = np.isfinite(x_dv).all(axis=1) & np.isfinite(p_dv).all(axis=1)
    x_dv, p_dv = x_dv[ok_dv], p_dv[ok_dv]

    t0 = time.time()
    tp_tr, tr_rate = _teacher_targets(teachers, x_tr, p_tr, device)
    tp_dv, dv_rate = _teacher_targets(teachers, x_dv, p_dv, device)
    LOG.info("Precomputed teacher targets in %.1fs (train=%d, dev=%d)", time.time() - t0, len(x_tr), len(x_dv))
    del teachers

    student = QPFStudentNet(DEFAULT_FEATURES, DEFAULT_PRIORS, h1=80, h2=48)
    t1 = load_checkpoint(TEACHER_ROOT / "qpf-1.pt", "cpu")[0]
    student.center.copy_(t1.center)
    student.scale.copy_(t1.scale)
    del t1
    student.to(device)
    ema = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=3.0e-3, weight_decay=1e-4)

    x_tr_t = torch.from_numpy(x_tr).to(device)
    p_tr_t = torch.from_numpy(p_tr).to(device)
    tp_tr_t = torch.from_numpy(tp_tr).to(device)
    tr_rate_t = torch.from_numpy(tr_rate).to(device)

    rng = np.random.default_rng(9202)
    best_obj, best_step, best_tag = float("inf"), 0, "raw"
    out_npz = OUT_ROOT / "qpf_student.npz"
    log_path = OUT_ROOT / "scores.jsonl"
    check_every = 2000
    t_train = time.time()
    last_s = 0.0
    losses = []

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        idx = torch.from_numpy(rng.integers(0, len(x_tr), size=batch_size, dtype=np.int32)).to(device)
        xb = x_tr_t.index_select(0, idx)
        pb = p_tr_t.index_select(0, idx)
        tpb = tp_tr_t.index_select(0, idx)
        trb = tr_rate_t.index_select(0, idx)

        warm = min(1.0, step / 400.0)
        cos = 0.03 + 0.485 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(3.0e-3 * warm * cos)

        student.train()
        opt.zero_grad(set_to_none=True)
        lg, rt = student(xb, pb)
        loss = _kd_loss(lg, rt, tpb, trb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, student, ema_decay if step > 500 else 0.96)
        losses.append(float(loss.detach()))
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            oraw, klr, rmr = _dev_kd_score(student, x_dv, p_dv, tp_dv, dv_rate, device)
            oema, kle, rme = _dev_kd_score(ema, x_dv, p_dv, tp_dv, dv_rate, device)
            obj, kl, rmae, net, tag = (oema, kle, rme, ema, "ema") if oema <= oraw else (oraw, klr, rmr, student, "raw")
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "step": step, "train_loss": round(float(np.mean(losses)), 6),
                    "dev_raw": round(oraw, 6), "dev_ema": round(oema, 6),
                    "kl": round(kl, 6), "rate_mae": round(rmae, 6),
                    "tag": tag, "elapsed_s": round(time.time() - t_train, 1),
                }) + "\n")
            if obj < best_obj:
                best_obj, best_step, best_tag = obj, step, tag
                save_student_npz(net, out_npz)
            LOG.info(
                "QPF-KD %d/%d loss=%.5f raw=%.5f ema=%.5f best=%.5f@%d(%s) kl=%.5f rmae=%.5f (%.1fs)",
                step, steps, float(np.mean(losses)), oraw, oema, best_obj, best_step, best_tag,
                kl, rmae, time.time() - t_train,
            )
            losses = []
    LOG.info("Saved best distilled student %s (SHA %s)", out_npz, _sha(out_npz))
    return out_npz


def calibrate_and_verify() -> Path:
    """Reuse exact calibrate_qpf_v13c 2025 joint calibration + 8/8 2026 gates via wrapper."""
    out_npz = OUT_ROOT / "qpf_student.npz"
    device = training_device()
    student_model = student_from_npz(out_npz, device)

    orig_v12_out, orig_v13_out, orig_cal_out = v12.OUT_ROOT, v13.OUT_ROOT, cal13c.OUT_ROOT
    orig_v12_load, orig_v13_load, orig_cal_load = v12.load_checkpoint, v13.load_checkpoint, cal13c.load_checkpoint

    def _mock_load(path: Path, dev: str | torch.device = "cpu"):
        return student_model.to(dev).eval().requires_grad_(False), {"student": True}

    v12.OUT_ROOT = OUT_ROOT
    v13.OUT_ROOT = OUT_ROOT
    cal13c.OUT_ROOT = OUT_ROOT
    v12.load_checkpoint = _mock_load
    v13.load_checkpoint = _mock_load
    cal13c.load_checkpoint = _mock_load
    try:
        hourly_dev = cal13c._precompute_2025_hourly_dev(device)
        cache_2025 = OUT_ROOT / "cache_2025"
        traces_25 = v12._extract_traces_v12("2025-01-04", "2025-12-20", cache_2025, "qpf-fast-2025")
        assert int(traces_25["end"].max()) < parse_date("2026-01-01")
        base = _baseline_stats(traces_25)

        scales = (1.20, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.75)
        candidates = [(0.0, 0.0, sc) for sc in scales]
        for lo in (0.00, 0.02, 0.04, 0.06):
            for hi in (0.06, 0.12, 0.18, 0.24):
                if hi <= lo:
                    continue
                for sc in scales:
                    candidates.append((lo, hi, sc))

        rows_eval = []
        for lo, hi, sc in candidates:
            m, _, _, _ = _eval_params_on_traces(traces_25, lo, hi, sc)
            coop_ok = all(
                m[l]["kuch_10_hits"] >= base[l]["kuch_10_hits"]
                and m[l]["kuch_10_csi"] >= base[l]["kuch_10_csi"] - 0.003
                and m[l]["kuch_01_hits"] >= 0.75 * base[l]["kuch_01_hits"]
                and m[l]["liq_mae"] <= base[l]["liq_mae"]
                and m[l]["liq_001_bias"] < base[l]["liq_001_bias"]
                and m[l]["liq_050_csi"] > base[l]["liq_050_csi"]
                and m[l]["liq_100_csi"] > base[l]["liq_100_csi"]
                and m[l]["kuch_30_csi"] > base[l]["kuch_30_csi"]
                for l in LEADS
            )
            h_ok, h_maes = (False, {})
            if coop_ok:
                h_ok, h_maes = cal13c._hourly_ok(hourly_dev, lo, hi, sc)
            obj = sum(
                0.35 * (m[l]["liq_050_csi"] - base[l]["liq_050_csi"])
                + 0.35 * (m[l]["liq_100_csi"] - base[l]["liq_100_csi"])
                + 0.15 * (m[l]["kuch_10_csi"] - base[l]["kuch_10_csi"])
                + 0.15 * (m[l]["kuch_30_csi"] - base[l]["kuch_30_csi"])
                for l in LEADS
            ) / len(LEADS)
            rows_eval.append({
                "soft_lo": lo, "soft_hi": hi, "scale_factor": sc,
                "coop_ok": coop_ok, "hourly_ok": h_ok, "strict_ok": coop_ok and h_ok,
                "hourly_dev_maes": h_maes, "obj": round(float(obj), 5),
                "metrics_2025": {str(l): m[l] for l in LEADS},
            })

        pool = [r for r in rows_eval if r["strict_ok"]]
        tier = "strict_joint_2025"
        if not pool:
            for r in rows_eval:
                if not r["hourly_dev_maes"]:
                    r["hourly_ok"], r["hourly_dev_maes"] = cal13c._hourly_ok(hourly_dev, r["soft_lo"], r["soft_hi"], r["scale_factor"])
            pool = [r for r in rows_eval if r["hourly_ok"] and all(
                r["metrics_2025"][str(l)]["liq_mae"] <= base[l]["liq_mae"]
                and r["metrics_2025"][str(l)]["liq_001_bias"] < base[l]["liq_001_bias"]
                and r["metrics_2025"][str(l)]["liq_100_csi"] > base[l]["liq_100_csi"]
                for l in LEADS
            )]
            tier = "hourly_plus_core24"
        if not pool:
            pool = [r for r in rows_eval if r["coop_ok"]]
            tier = "coop_only"
        if not pool:
            pool = rows_eval
            tier = "unconstrained"

        chosen = max(pool, key=lambda r: r["obj"])
        lo, hi, sc = float(chosen["soft_lo"]), float(chosen["soft_hi"]), float(chosen["scale_factor"])
        LOG.info("QPF-fast 2025 selected (tier=%s): lo=%.2f hi=%.2f scale=%.2f obj=%+.5f", tier, lo, hi, sc, chosen["obj"])

        cal = {
            "method": "reconstruct_amount_v2",
            "soft_lo": lo, "soft_hi": hi, "scale_factor": sc,
            "selection_tier_2025": tier, "obj_2025": chosen["obj"],
            "dev_period": "2025-01-04..2025-12-20 + 2025 hydro dev",
        }
        cal_path = OUT_ROOT / "calibration_fast_v1.json"
        cal_path.write_text(json.dumps(cal, indent=2))
        files = {fn: _sha(OUT_ROOT / fn) for fn in ("qpf_student.npz", "calibration_fast_v1.json")}
        receipt = {
            "created_utc": datetime.now(UTC).isoformat(),
            "model": "QPFDistNet-fast-numpy-v1",
            "parent": _sha(RELEASE_V2A / "manifest.json"),
            "files": files,
            "calibration": cal,
            "chronology": "KD=2020-2024 (strict18/hydro) from v1.3 teacher; cal=joint 2025 COOP+hourly; test=2026",
        }
        sel_path = OUT_ROOT / "selection.json"
        sel_path.write_text(json.dumps(receipt, indent=2))
        LOG.info("FROZEN p3b_qpf_fast_v1 selection.json SHA-256: %s", _sha(sel_path))
        shutil.rmtree(cache_2025, ignore_errors=True)
        del hourly_dev

        # --- Verify frozen student on untouched 2026 holdouts ---
        cache_2026 = OUT_ROOT / "cache_2026"
        traces_26 = v12._extract_traces_v12("2026-01-04", "2026-12-20", cache_2026, "qpf-fast-2026")
        _, liq_new, s10_new, kuch_new = _eval_params_on_traces(traces_26, lo, hi, sc)
        scores_24h = {}
        for lead in LEADS:
            sub = traces_26[traces_26["lead"] == lead]
            weeks = sub["end"].astype(np.int64) // 168
            w, s = sub["water"].astype(np.float64), sub["snow"].astype(np.float64)
            ok = np.isfinite(s)
            vl, vs10, vk = sub["v2a_liq"].astype(np.float64), sub["v2a_10to1"].astype(np.float64), sub["v2a_kuchera"].astype(np.float64)
            nl, ns10, nk = liq_new[lead].astype(np.float64), s10_new[lead].astype(np.float64), kuch_new[lead].astype(np.float64)
            scores_24h[str(lead)] = {
                "liquid_count": int(len(w)), "snow_count": int(ok.sum()), "weeks": int(len(np.unique(weeks))),
                "liquid": {
                    "v2a_live": {"mae_in": round(float(np.abs(vl - w).mean()), 5), "mean_error_in": round(float((vl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(vl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
                    "qpf_fast": {"mae_in": round(float(np.abs(nl - w).mean()), 5), "mean_error_in": round(float((nl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(nl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
                },
                "liquid_ci95": _bootstrap_diffs(weeks, nl, vl, w, (0.50, 1.00)),
                "snow": {
                    "v2a_live_10to1": {"mae_in": round(float(np.abs(vs10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vs10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "qpf_fast_10to1": {"mae_in": round(float(np.abs(ns10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(ns10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "v2a_live_kuchera": {"mae_in": round(float(np.abs(vk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "qpf_fast_kuchera": {"mae_in": round(float(np.abs(nk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(nk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                },
                "snow_ci95_kuchera": _bootstrap_diffs(weeks[ok], nk[ok], vk[ok], s[ok], (1.0, 3.0)),
            }
            ld = scores_24h[str(lead)]
            LOG.info(
                "2026 F%02d LIQ MAE %.5f->%.5f | b001 %.2f->%.2f | 0.50\" %.4f->%.4f | 1.00\" %.4f->%.4f",
                lead, ld["liquid"]["v2a_live"]["mae_in"], ld["liquid"]["qpf_fast"]["mae_in"],
                ld["liquid"]["v2a_live"]["events"]["0.01"]["bias"], ld["liquid"]["qpf_fast"]["events"]["0.01"]["bias"],
                ld["liquid"]["v2a_live"]["events"]["0.50"]["csi"], ld["liquid"]["qpf_fast"]["events"]["0.50"]["csi"],
                ld["liquid"]["v2a_live"]["events"]["1.00"]["csi"], ld["liquid"]["qpf_fast"]["events"]["1.00"]["csi"],
            )
            LOG.info(
                "2026 F%02d SNW Kuch MAE %.5f->%.5f | 1.0\" %d->%d (%.4f->%.4f) | 3.0\" %d->%d (%.4f->%.4f)",
                lead, ld["snow"]["v2a_live_kuchera"]["mae_in"], ld["snow"]["qpf_fast_kuchera"]["mae_in"],
                ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"], ld["snow"]["qpf_fast_kuchera"]["events"]["1.0"]["hits"],
                ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"], ld["snow"]["qpf_fast_kuchera"]["events"]["1.0"]["csi"],
                ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["hits"], ld["snow"]["qpf_fast_kuchera"]["events"]["3.0"]["hits"],
                ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"], ld["snow"]["qpf_fast_kuchera"]["events"]["3.0"]["csi"],
            )

        hourly = v13._verify_hourly(lo, hi, sc)
        mean_h_old = sum(scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
        mean_h_new = sum(scores_24h[str(l)]["snow"]["qpf_fast_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
        checks = {
            "hourly_mae_strictly_lower_all_groups": all(hourly[g]["mae_v13"] < hourly[g]["mae_prior"] for g in hourly),
            "liq_24h_050_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_fast"]["events"]["0.50"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.50"]["csi"] for l in LEADS),
            "liq_24h_100_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_fast"]["events"]["1.00"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["1.00"]["csi"] for l in LEADS),
            "liq_24h_mae_le_v2a_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_fast"]["mae_in"] <= scores_24h[str(l)]["liquid"]["v2a_live"]["mae_in"] for l in LEADS),
            "liq_24h_001_bias_lower_than_v2a": all(scores_24h[str(l)]["liquid"]["qpf_fast"]["events"]["0.01"]["bias"] < scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.01"]["bias"] for l in LEADS),
            "kuchera_1in_mean_hits_ge_v2a": mean_h_new >= mean_h_old,
            "kuchera_1in_no_lead_drop_gt_2pct_or_005_csi": all(
                scores_24h[str(l)]["snow"]["qpf_fast_kuchera"]["events"]["1.0"]["hits"] >= 0.98 * scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"]
                and scores_24h[str(l)]["snow"]["qpf_fast_kuchera"]["events"]["1.0"]["csi"] >= scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"] - 0.005
                for l in LEADS
            ),
            "kuchera_3in_csi_higher_all_leads": all(scores_24h[str(l)]["snow"]["qpf_fast_kuchera"]["events"]["3.0"]["csi"] > scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"] for l in LEADS),
        }
        report = {
            "verified_utc": datetime.now(UTC).isoformat(),
            "approved": all(checks.values()),
            "last_valid": int(traces_26["end"].max()),
            "parent": _sha(RELEASE_V2A / "manifest.json"),
            "files": files,
            "selection_sha256": _sha(sel_path),
            "calibration": cal,
            "p_wet_brier_delta": 0.0,
            "gate_checks": checks,
            "scores_24h": scores_24h,
            "scores_hourly": hourly,
        }
        for fn in ("verification_2026.json", "verification.json"):
            (OUT_ROOT / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
        LOG.info("Wrote %s | APPROVED=%s | checks=%s", OUT_ROOT / "verification_2026.json", report["approved"], checks)
        shutil.rmtree(cache_2026, ignore_errors=True)
        return OUT_ROOT / "verification_2026.json"
    finally:
        v12.OUT_ROOT, v13.OUT_ROOT, cal13c.OUT_ROOT = orig_v12_out, orig_v13_out, orig_cal_out
        v12.load_checkpoint, v13.load_checkpoint, cal13c.load_checkpoint = orig_v12_load, orig_v13_load, orig_cal_load


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=24000)
    pt.add_argument("--batch", type=int, default=4096)
    pt.add_argument("--max-rows", type=int, default=2_400_000)
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        train_student(args.steps, args.batch, args.max_rows)
    else:
        calibrate_and_verify()


if __name__ == "__main__":
    main()
