"""Train, distill, calibrate & strictly verify `QPFDistNet-v2` (`NeuralAtmos-v3`-fed).

Upgrades live `fart-qpf-fast-v1` (trained on 1 year, station-only 87 features) to:
  - 5 full training years (`2020-2024`, `37.0M` hourly rows in `strict18/hydro`)
  - 14 `NeuralAtmos-v3` 3D atmospheric physics channels (`87 + 14 = 101` features)
  - Strictly proper discrete CRPS + mean-preserving MSE + batch mass + Gamma rate loss
  - Pure-NumPy distilled student (`qpf_na3_student.npz`, `<1.0s/hr` CPU on Vibe)

Strict chronology:
  - Train  : `2020-2024` `strict18/hydro` + `na3_phys_hydro_20261230/strict18_2020_2024.npy`
  - Dev    : `2025` `blend/hydro` + `dev_2025.npy` (select checkpoints + calibrate `lo/hi/scale`)
  - Verify : untouched `2026` `blend/test_hydro` + `test_2026.npy` H2H vs LIVE `fart-qpf-fast-v1`

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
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
from torch.nn import functional as F

from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .calibrate_qpf_v11 import LEAD_GROUPS
from .distill_qpf_fast import QPFStudentNumPy
from .qpf_dist import DEFAULT_FEATURES, N_CLASSES, THRESHOLDS, exceedance_probs, reconstruct_amount_v2
from .qpf_na3 import (
    NA3_PHYS_DIM,
    QPFNA3DistNet,
    QPFNA3StudentNet,
    QPFNA3StudentNumPy,
    QPF_NA3_FEATURES,
    load_checkpoint,
    save_checkpoint,
    save_student_npz,
)
from .train_qpf_v13 import crps_qpf_loss
from .verify_qpf_24h import _binary_metrics

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "qpf_na3_v2_20261230"
PHYS_ROOT = ROOT / "training" / "na3_phys_hydro_20261230"
LIVE_QPF_DIR = ROOT / "releases" / "fart-qpf-fast-v1"
TR_HYDRO = ROOT / "training" / "strict18" / "hydro" / "cases.npy"
DV_HYDRO = ROOT / "training" / "blend" / "hydro" / "cases.npy"
TE_HYDRO = ROOT / "training" / "blend" / "test_hydro" / "cases.npy"
TR_PHYS = PHYS_ROOT / "strict18_2020_2024.npy"
DV_PHYS = PHYS_ROOT / "dev_2025.npy"
TE_PHYS = PHYS_ROOT / "test_2026.npy"
TEACHER_SPECS = (
    {"member": 1, "width": 224, "seed": 7101, "lr": 1.2e-3},
    {"member": 2, "width": 256, "seed": 7202, "lr": 1.0e-3},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_split(hydro_path: Path, phys_path: Path):
    rows = np.load(hydro_path, mmap_mode="r", allow_pickle=False)
    phys = np.load(phys_path, mmap_mode="r", allow_pickle=False).reshape(-1, NA3_PHYS_DIM)
    if len(rows) != len(phys):
        raise ValueError(f"Row mismatch {hydro_path} ({len(rows)}) vs {phys_path} ({len(phys)})")
    return rows, phys


def _gather_batch(
    rows: np.ndarray,
    phys: np.ndarray,
    idx: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sub = rows[idx]
    xp = phys[idx].astype(np.float32, copy=False)
    x = np.concatenate((sub["x"].astype(np.float32, copy=False), xp), axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    pr = np.nan_to_num(sub["prior"].astype(np.float32, copy=False), nan=0.0)
    wet = sub["y"][:, 0].astype(np.float32, copy=False)
    amt = sub["y"][:, 4].astype(np.float32, copy=False)
    return (
        torch.from_numpy(x).to(device),
        torch.from_numpy(pr).to(device),
        torch.from_numpy(wet).to(device),
        torch.from_numpy(amt).to(device),
    )


def _valid_eval_indices(rows: np.ndarray, max_n: int | None = None, seed: int = 20261230) -> np.ndarray:
    """Return sorted valid-gauge row indices (deterministic stride if capped)."""
    wet = rows["y"][:, 0]
    amt = rows["y"][:, 4]
    idx = np.flatnonzero(np.isfinite(wet) & np.isfinite(amt))
    if max_n is not None and len(idx) > max_n:
        pick = np.linspace(0, len(idx) - 1, max_n, dtype=np.int64)
        idx = idx[pick]
    return idx


def _crps_exc_np(p_exc: np.ndarray, amt: np.ndarray) -> float:
    widths = np.diff(np.concatenate(([0.0], THRESHOLDS))).astype(np.float64)
    y_exc = (amt[:, None] >= THRESHOLDS[None, :]).astype(np.float64)
    return float((((p_exc.astype(np.float64) - y_exc) ** 2) * widths[None, :]).sum(axis=1).mean())


def _brier_exc_np(p_exc: np.ndarray, amt: np.ndarray) -> float:
    y_exc = (amt[:, None] >= THRESHOLDS[None, :]).astype(np.float64)
    return float(np.mean((p_exc.astype(np.float64) - y_exc) ** 2))


def _bootstrap_ci(diff: np.ndarray, weeks: np.ndarray, n_boot: int = 1000, seed: int = 20261230) -> list[float]:
    uniq = np.unique(weeks)
    s = np.array([diff[weeks == u].sum() for u in uniq], dtype=np.float64)
    c = np.array([(weeks == u).sum() for u in uniq], dtype=np.float64)
    est = float(s.sum() / max(c.sum(), 1.0))
    if len(uniq) < 2:
        return [round(est, 6), round(est, 6), round(est, 6)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = s[idx].sum(axis=1) / np.maximum(c[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return [round(est, 6), round(float(lo), 6), round(float(hi), 6)]


@torch.inference_mode()
def _predict_teachers(
    models: list[QPFNA3DistNet],
    rows: np.ndarray,
    phys: np.ndarray,
    idx: np.ndarray,
    device: torch.device,
    *,
    zero_phys: bool = False,
    chunk: int = 16384,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(idx)
    probs_out = np.empty((n, N_CLASSES), dtype=np.float32)
    exc_out = np.empty((n, len(THRESHOLDS)), dtype=np.float32)
    rate_out = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        xb, pb, _, _ = _gather_batch(rows, phys, idx[i:j], device)
        if zero_phys:
            xb[:, DEFAULT_FEATURES:] = 0.0
        pr_acc = ex_acc = rt_acc = None
        for m in models:
            lg, rt = m(xb, pb)
            pr = lg.softmax(dim=-1)
            ex = pr[:, 1:].flip(-1).cumsum(-1).flip(-1)
            pr_acc = pr if pr_acc is None else pr_acc + pr
            ex_acc = ex if ex_acc is None else ex_acc + ex
            rt_acc = rt if rt_acc is None else rt_acc + rt
        k = float(len(models))
        probs_out[i:j] = (pr_acc / k).cpu().numpy()
        exc_out[i:j] = (ex_acc / k).cpu().numpy()
        rate_out[i:j] = (rt_acc / k).cpu().numpy()
    return probs_out, exc_out, rate_out


def _predict_live_fast(
    rows: np.ndarray,
    idx: np.ndarray,
    live_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cal = json.loads((live_dir / "calibration_fast_v1.json").read_text())
    st = QPFStudentNumPy.load(live_dir / "qpf_student.npz")
    lo, hi, sc = float(cal["soft_lo"]), float(cal["soft_hi"]), float(cal["scale_factor"])
    n = len(idx)
    p_exc = np.empty((n, len(THRESHOLDS)), dtype=np.float32)
    rate = np.empty(n, dtype=np.float32)
    for i in range(0, n, 65536):
        j = min(i + 65536, n)
        sub = rows[idx[i:j]]
        x = np.nan_to_num(sub["x"].astype(np.float32, copy=False), nan=0.0)
        p = np.nan_to_num(sub["prior"].astype(np.float32, copy=False), nan=0.0)
        p_exc[i:j], rate[i:j] = st.predict_dist(x, p)
    amt = reconstruct_amount_v2(p_exc, rate, soft_lo=lo, soft_hi=hi, scale_factor=sc)
    return p_exc, rate, np.where(np.isfinite(amt), np.clip(amt, 0.0, 8.0), 0.0).astype(np.float32)


def cmd_train(out_dir: Path, steps: int, batch_size: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    tr_rows, tr_phys = _load_split(TR_HYDRO, TR_PHYS)
    dv_rows, dv_phys = _load_split(DV_HYDRO, DV_PHYS)
    tr_valid = _valid_eval_indices(tr_rows)
    dv_valid = _valid_eval_indices(dv_rows, max_n=400000)
    LOG.info("QPF-NA3 data: train_valid=%d (2020-2024) dev_valid=%d (2025)", len(tr_valid), len(dv_valid))

    # Preload dev subsample into device/RAM once for fast checks
    dv_x_np = np.nan_to_num(
        np.concatenate((dv_rows[dv_valid]["x"].astype(np.float32), dv_phys[dv_valid].astype(np.float32)), axis=1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    dv_p_np = np.nan_to_num(dv_rows[dv_valid]["prior"].astype(np.float32), nan=0.0)
    dv_w_np = dv_rows[dv_valid]["y"][:, 0].astype(np.float32)
    dv_a_np = dv_rows[dv_valid]["y"][:, 4].astype(np.float32)
    dv_x = torch.from_numpy(dv_x_np).to(device)
    dv_p = torch.from_numpy(dv_p_np).to(device)
    dv_w = torch.from_numpy(dv_w_np).to(device)
    dv_a = torch.from_numpy(dv_a_np).to(device)

    for spec in TEACHER_SPECS:
        mi, width, seed, lr_max = spec["member"], spec["width"], spec["seed"], spec["lr"]
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)

        s_idx = np.sort(tr_valid[rng.choice(len(tr_valid), size=min(200000, len(tr_valid)), replace=False)])
        s_x = np.nan_to_num(
            np.concatenate((tr_rows[s_idx]["x"].astype(np.float32), tr_phys[s_idx].astype(np.float32)), axis=1),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        net = QPFNA3DistNet(in_features=QPF_NA3_FEATURES, width=width, dropout=0.10)
        net.center.copy_(torch.from_numpy(s_x.mean(axis=0)))
        net.scale.copy_(torch.from_numpy(1.0 / np.maximum(s_x.std(axis=0), 1.0e-3)))
        net.to(device)
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        opt = torch.optim.AdamW(net.parameters(), lr=lr_max, weight_decay=2.0e-2)

        ckpt = out_dir / f"qpf-na3-{mi}.pt"
        best_dev, best_step = float("inf"), 0
        check_every = max(1000, steps // 12)
        t0 = last_t = time.monotonic()

        for step in range(1, steps + 1):
            now_t = time.monotonic()
            thermal_backoff(now_t - last_t)
            last_t = now_t
            pick = tr_valid[rng.integers(0, len(tr_valid), size=batch_size)]
            xb, pb, wb, ab = _gather_batch(tr_rows, tr_phys, pick, device)
            warm = min(1.0, step / max(1, steps // 20))
            cos = 0.08 + 0.46 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(lr_max * warm * cos)

            net.train()
            opt.zero_grad(set_to_none=True)
            lg, rt = net(xb, pb)
            loss = crps_qpf_loss(lg, rt, wb, ab)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                d = 0.998 if step > 500 else 0.96
                for ep, mp in zip(ema.parameters(), net.parameters()):
                    ep.mul_(d).add_(mp, alpha=1.0 - d)
                for eb, mb in zip(ema.buffers(), net.buffers()):
                    eb.copy_(mb)

            if step == 1 or step % check_every == 0 or step == steps:
                ema.eval()
                d_sum = 0.0
                d_n = 0
                with torch.inference_mode():
                    for j in range(0, len(dv_x), 16384):
                        sl = slice(j, min(j + 16384, len(dv_x)))
                        lv, rv = ema(dv_x[sl], dv_p[sl])
                        dl = crps_qpf_loss(lv, rv, dv_w[sl], dv_a[sl])
                        d_sum += float(dl) * (sl.stop - sl.start)
                        d_n += sl.stop - sl.start
                dev_loss = d_sum / max(1, d_n)
                if dev_loss < best_dev:
                    best_dev, best_step = dev_loss, step
                    save_checkpoint(ema, ckpt, {
                        "member": mi,
                        "width": width,
                        "seed": seed,
                        "best_step": best_step,
                        "steps": steps,
                        "best_dev_loss": best_dev,
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "QPF-NA3 m%d %d/%d train=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                    mi, step, steps, float(loss.detach()), dev_loss, best_dev, best_step, time.monotonic() - t0,
                )


def cmd_distill_and_cal(out_dir: Path, kd_steps: int, batch_size: int) -> None:
    device = training_device()
    teachers = [load_checkpoint(out_dir / f"qpf-na3-{spec['member']}.pt", device)[0] for spec in TEACHER_SPECS]
    tr_rows, tr_phys = _load_split(TR_HYDRO, TR_PHYS)
    dv_rows, dv_phys = _load_split(DV_HYDRO, DV_PHYS)
    tr_valid = _valid_eval_indices(tr_rows)
    dv_valid = _valid_eval_indices(dv_rows)

    rng = np.random.default_rng(20261230)
    torch.manual_seed(20261230)
    student = QPFNA3StudentNet(in_features=QPF_NA3_FEATURES, h1=96, h2=56)
    student.center.copy_(teachers[0].center.detach().cpu())
    student.scale.copy_(teachers[0].scale.detach().cpu())
    student.to(device)
    ema = copy.deepcopy(student).eval().requires_grad_(False)
    opt = torch.optim.AdamW(student.parameters(), lr=2.0e-3, weight_decay=1.0e-2)

    dv_sub = dv_valid[np.linspace(0, len(dv_valid) - 1, min(300000, len(dv_valid)), dtype=np.int64)]
    dv_x_t, dv_p_t, dv_w_t, dv_a_t = _gather_batch(dv_rows, dv_phys, dv_sub, device)
    best_dev, best_step = float("inf"), 0
    check_every = max(1000, kd_steps // 12)
    t0 = last_t = time.monotonic()
    student_path = out_dir / "qpf_na3_student.npz"

    for step in range(1, kd_steps + 1):
        now_t = time.monotonic()
        thermal_backoff(now_t - last_t)
        last_t = now_t
        pick = tr_valid[rng.integers(0, len(tr_valid), size=batch_size)]
        xb, pb, wb, ab = _gather_batch(tr_rows, tr_phys, pick, device)
        with torch.no_grad():
            t_probs = (sum(t(xb, pb)[0].softmax(dim=-1) for t in teachers) / len(teachers)).clone()
            t_rate = (sum(t(xb, pb)[1] for t in teachers) / len(teachers)).clone()

        warm = min(1.0, step / max(1, kd_steps // 20))
        cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / kd_steps))
        opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

        student.train()
        opt.zero_grad(set_to_none=True)
        lg, rt = student(xb, pb)
        kd_kl = F.kl_div(F.log_softmax(lg, dim=-1), t_probs, reduction="batchmean")
        kd_rt = F.smooth_l1_loss(rt, t_rate)
        gt_loss = crps_qpf_loss(lg, rt, wb, ab)
        loss = 0.60 * kd_kl + 0.15 * kd_rt + 0.60 * gt_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            d = 0.998 if step > 500 else 0.96
            for ep, mp in zip(ema.parameters(), student.parameters()):
                ep.mul_(d).add_(mp, alpha=1.0 - d)

        if step == 1 or step % check_every == 0 or step == kd_steps:
            ema.eval()
            d_sum = 0.0
            d_n = 0
            with torch.inference_mode():
                for j in range(0, len(dv_x_t), 16384):
                    sl = slice(j, min(j + 16384, len(dv_x_t)))
                    lv, rv = ema(dv_x_t[sl], dv_p_t[sl])
                    dl = crps_qpf_loss(lv, rv, dv_w_t[sl], dv_a_t[sl])
                    d_sum += float(dl) * (sl.stop - sl.start)
                    d_n += sl.stop - sl.start
            dev_loss = d_sum / max(1, d_n)
            if dev_loss < best_dev:
                best_dev, best_step = dev_loss, step
                save_student_npz(ema, student_path)
            LOG.info(
                "QPF-NA3-KD %d/%d loss=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                step, kd_steps, float(loss.detach()), dev_loss, best_dev, best_step, time.monotonic() - t0,
            )

    cmd_calibrate(out_dir, best_kd_step=best_step, best_kd_dev_loss=best_dev)


def cmd_calibrate(
    out_dir: Path,
    *,
    best_kd_step: int | None = None,
    best_kd_dev_loss: float | None = None,
) -> None:
    """Calibrate `(soft_lo, soft_hi, scale_factor)` strictly on 2025 dev vs live `fart-qpf-fast-v1`."""
    student_path = out_dir / "qpf_na3_student.npz"
    dv_rows, dv_phys = _load_split(DV_HYDRO, DV_PHYS)
    st_np = QPFNA3StudentNumPy.load(student_path)
    dv_ev = _valid_eval_indices(dv_rows, max_n=1200000)
    dv_amt_obs = dv_rows[dv_ev]["y"][:, 4].astype(np.float32)
    _, _, live_dv = _predict_live_fast(dv_rows, dv_ev, LIVE_QPF_DIR)
    live_mae = float(np.abs(live_dv - dv_amt_obs).mean())
    live_c01 = _binary_metrics(live_dv, dv_amt_obs, 0.01)["csi"]
    live_c10 = _binary_metrics(live_dv, dv_amt_obs, 0.10)["csi"]
    live_c20 = _binary_metrics(live_dv, dv_amt_obs, 0.20)["csi"]

    dv_all_x = np.nan_to_num(
        np.concatenate((dv_rows[dv_ev]["x"].astype(np.float32), dv_phys[dv_ev].astype(np.float32)), axis=1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    dv_all_p = np.nan_to_num(dv_rows[dv_ev]["prior"].astype(np.float32), nan=0.0)
    st_exc, st_rate = st_np.predict_dist(dv_all_x, dv_all_p)

    lo_hi_grid = ((0.0, 0.0), (0.02, 0.10), (0.02, 0.14), (0.04, 0.16), (0.04, 0.18), (0.06, 0.20), (0.08, 0.24))
    sc_grid = (1.00, 1.15, 1.30, 1.45, 1.60, 1.75, 1.90, 2.05, 2.20)
    strict_best = (float("-inf"), None)
    fallback_best = (float("-inf"), None)
    for lo, hi in lo_hi_grid:
        for sc in sc_grid:
            pred = reconstruct_amount_v2(st_exc, st_rate, soft_lo=lo, soft_hi=hi, scale_factor=sc)
            mae = float(np.abs(pred - dv_amt_obs).mean())
            if mae > live_mae + 1.0e-5:
                continue
            c01 = _binary_metrics(pred, dv_amt_obs, 0.01)["csi"]
            c10 = _binary_metrics(pred, dv_amt_obs, 0.10)["csi"]
            c20 = _binary_metrics(pred, dv_amt_obs, 0.20)["csi"]
            obj = (
                0.20 * (c01 - live_c01)
                + 0.35 * (c10 - live_c10)
                + 0.25 * (c20 - live_c20)
                + 0.20 * (live_mae - mae) / max(live_mae, 1.0e-6)
            )
            if obj > fallback_best[0]:
                fallback_best = (obj, (lo, hi, sc, mae, c01, c10, c20))
            if c01 >= live_c01 and c10 >= live_c10 and c20 >= live_c20 and obj > strict_best[0]:
                strict_best = (obj, (lo, hi, sc, mae, c01, c10, c20))

    tier = "strict" if strict_best[1] is not None else "fallback"
    best_obj, best_t = strict_best if strict_best[1] is not None else fallback_best
    if best_t is None:
        best_t = (0.04, 0.18, 1.0, live_mae, live_c01, live_c10, live_c20)
        best_obj = 0.0
        tier = "identity"
    lo, hi, sc, d_mae, d_c01, d_c10, d_c20 = best_t
    cal = {
        "method": "reconstruct_amount_v2",
        "selection_tier": tier,
        "soft_lo": float(lo),
        "soft_hi": float(hi),
        "scale_factor": float(sc),
        "dev_obj_vs_live": round(float(best_obj), 5),
        "live_dev_mae": round(live_mae, 5),
        "dev_mae": round(float(d_mae), 5),
        "dev_csi_001": [round(live_c01, 4), round(float(d_c01), 4)],
        "dev_csi_010": [round(live_c10, 4), round(float(d_c10), 4)],
        "dev_csi_020": [round(live_c20, 4), round(float(d_c20), 4)],
        "best_kd_step": int(best_kd_step) if best_kd_step is not None else -1,
        "best_kd_dev_loss": round(float(best_kd_dev_loss), 5) if best_kd_dev_loss is not None else -1.0,
        "dev_period": "2025 blend/hydro",
    }
    (out_dir / "calibration_na3_v2.json").write_text(json.dumps(cal, indent=2) + "\n")
    LOG.info("Calibrated QPF-NA3 student on 2025 dev: %s", cal)


def cmd_verify(out_dir: Path) -> None:
    device = training_device()
    cal = json.loads((out_dir / "calibration_na3_v2.json").read_text())
    lo, hi, sc = float(cal["soft_lo"]), float(cal["soft_hi"]), float(cal["scale_factor"])
    st_np = QPFNA3StudentNumPy.load(out_dir / "qpf_na3_student.npz")
    teachers = [load_checkpoint(out_dir / f"qpf-na3-{spec['member']}.pt", device)[0] for spec in TEACHER_SPECS]

    te_rows, te_phys = _load_split(TE_HYDRO, TE_PHYS)
    te_valid = _valid_eval_indices(te_rows)
    LOG.info("Verifying QPF-NA3-v2 on untouched 2026: %d valid hourly rows", len(te_valid))

    amt_obs = te_rows[te_valid]["y"][:, 4].astype(np.float32)
    leads = te_rows[te_valid]["lead"].astype(np.int16)
    weeks = ((te_rows[te_valid]["start"].astype(np.int64) + leads.astype(np.int64)) // 168)

    live_exc, _, live_amt = _predict_live_fast(te_rows, te_valid, LIVE_QPF_DIR)
    _, t_exc, t_rate = _predict_teachers(teachers, te_rows, te_phys, te_valid, device)
    _, z_exc, z_rate = _predict_teachers(teachers, te_rows, te_phys, te_valid[:200000], device, zero_phys=True)

    # Pure-NumPy student inference on full untouched 2026
    te_x = np.nan_to_num(
        np.concatenate((te_rows[te_valid]["x"].astype(np.float32), te_phys[te_valid].astype(np.float32)), axis=1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    te_p = np.nan_to_num(te_rows[te_valid]["prior"].astype(np.float32), nan=0.0)
    st_exc, st_rate = st_np.predict_dist(te_x, te_p)
    st_amt = reconstruct_amount_v2(st_exc, st_rate, soft_lo=lo, soft_hi=hi, scale_factor=sc)
    t_amt = reconstruct_amount_v2(t_exc, t_rate, soft_lo=lo, soft_hi=hi, scale_factor=sc)
    z_amt = reconstruct_amount_v2(z_exc, z_rate, soft_lo=lo, soft_hi=hi, scale_factor=sc)

    widths = np.diff(np.concatenate(([0.0], THRESHOLDS))).astype(np.float64)
    y_exc = (amt_obs[:, None] >= THRESHOLDS[None, :]).astype(np.float64)
    crps_st = (((st_exc.astype(np.float64) - y_exc) ** 2) * widths[None, :]).sum(axis=1)
    crps_live = (((live_exc.astype(np.float64) - y_exc) ** 2) * widths[None, :]).sum(axis=1)
    mae_st = np.abs(st_amt - amt_obs).astype(np.float64)
    mae_live = np.abs(live_amt - amt_obs).astype(np.float64)

    overall = {
        "n": int(len(te_valid)),
        "live_mae": round(float(mae_live.mean()), 6),
        "teacher_mae": round(float(np.abs(t_amt - amt_obs).mean()), 6),
        "student_mae": round(float(mae_st.mean()), 6),
        "d_mae_ci": _bootstrap_ci(mae_st - mae_live, weeks),
        "live_crps": round(float(crps_live.mean()), 6),
        "teacher_crps": round(float(_crps_exc_np(t_exc, amt_obs)), 6),
        "student_crps": round(float(crps_st.mean()), 6),
        "d_crps_ci": _bootstrap_ci(crps_st - crps_live, weeks),
        "live_brier": round(_brier_exc_np(live_exc, amt_obs), 6),
        "student_brier": round(_brier_exc_np(st_exc, amt_obs), 6),
        "zero_phys_200k_crps": round(_crps_exc_np(z_exc, amt_obs[:200000]), 6),
        "zero_phys_200k_mae": round(float(np.abs(z_amt - amt_obs[:200000]).mean()), 6),
        "thresholds": {
            f"{thr:.2f}in": {
                "live": _binary_metrics(live_amt, amt_obs, thr),
                "student": _binary_metrics(st_amt, amt_obs, thr),
                "teacher": _binary_metrics(t_amt, amt_obs, thr),
            }
            for thr in (0.01, 0.10, 0.20, 0.50)
        },
    }

    by_group = {}
    for gname, l0, l1 in LEAD_GROUPS:
        gm = (leads >= l0) & (leads <= l1)
        if not gm.any():
            continue
        by_group[gname] = {
            "n": int(gm.sum()),
            "live_mae": round(float(mae_live[gm].mean()), 6),
            "student_mae": round(float(mae_st[gm].mean()), 6),
            "live_crps": round(float(crps_live[gm].mean()), 6),
            "student_crps": round(float(crps_st[gm].mean()), 6),
            "csi_010_live": _binary_metrics(live_amt[gm], amt_obs[gm], 0.10)["csi"],
            "csi_010_student": _binary_metrics(st_amt[gm], amt_obs[gm], 0.10)["csi"],
        }

    gates = {
        "crps_improved_ci_lt_0": bool(overall["d_crps_ci"][2] < 0.0),
        "mae_no_regress": bool(overall["student_mae"] <= overall["live_mae"] + 1.0e-5),
        "brier_improved": bool(overall["student_brier"] < overall["live_brier"]),
        "csi_010_ok": bool(overall["thresholds"]["0.10in"]["student"]["csi"] >= overall["thresholds"]["0.10in"]["live"]["csi"]),
        "csi_020_ok": bool(overall["thresholds"]["0.20in"]["student"]["csi"] >= overall["thresholds"]["0.20in"]["live"]["csi"]),
        "zero_phys_finite": bool(np.isfinite(overall["zero_phys_200k_mae"]) and np.isfinite(overall["zero_phys_200k_crps"])),
    }
    report = {
        "version": "qpf-na3-v2",
        "approved": all(gates.values()),
        "verified_utc": datetime.now(UTC).isoformat(),
        "calibration": cal,
        "overall": overall,
        "by_lead_group": by_group,
        "gates": gates,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2) + "\n")
    LOG.info("QPF-NA3-V2 TEST 2026 APPROVED=%s gates=%s", report["approved"], gates)
    LOG.info("OVERALL: mae %.6f->%.6f (CI %s) | crps %.6f->%.6f (CI %s)",
             overall["live_mae"], overall["student_mae"], overall["d_mae_ci"],
             overall["live_crps"], overall["student_crps"], overall["d_crps_ci"])


def cmd_smoke() -> None:
    import tempfile

    t = QPFNA3DistNet(width=64)
    x = torch.randn(16, QPF_NA3_FEATURES)
    p = torch.rand(16, 5)
    wet = (torch.rand(16) > 0.7).float()
    amt = wet * torch.rand(16) * 0.4
    lg, rt = t(x, p)
    loss = crps_qpf_loss(lg, rt, wet, amt)
    loss.backward()
    assert torch.isfinite(loss)

    st = QPFNA3StudentNet(h1=32, h2=16)
    with torch.inference_mode():
        lg_s, rt_s = st(x, p)
        ex_t = exceedance_probs(lg_s).numpy()
        rt_t = rt_s.numpy()
    with tempfile.TemporaryDirectory() as td:
        sp = Path(td) / "st.npz"
        save_student_npz(st, sp)
        st_np = QPFNA3StudentNumPy.load(sp)
        ex_n, rt_n = st_np.predict_dist(x.numpy(), p.numpy())
    assert np.allclose(ex_t, ex_n, atol=1e-5) and np.allclose(rt_t, rt_n, atol=1e-5)
    LOG.info("train_qpf_na3 SMOKE OK: loss=%.4f parity_exc=%.2e parity_rt=%.2e",
             float(loss.item()), float(np.abs(ex_t - ex_n).max()), float(np.abs(rt_t - rt_n).max()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "train", "distill", "cal_verify", "verify", "distill_verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--steps", type=int, default=24000)
    p.add_argument("--kd-steps", type=int, default=24000)
    p.add_argument("--batch-size", type=int, default=4096)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke()
        return
    if args.stage in ("train", "all"):
        cmd_train(args.out, args.steps, args.batch_size)
    if args.stage in ("distill", "distill_verify", "all"):
        cmd_distill_and_cal(args.out, args.kd_steps, args.batch_size)
    if args.stage == "cal_verify":
        cmd_calibrate(args.out)
    if args.stage in ("verify", "cal_verify", "distill_verify", "all"):
        cmd_verify(args.out)


if __name__ == "__main__":
    main()
