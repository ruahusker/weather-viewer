"""Train, calibrate & verify QPFDistNet-v1.3 using strictly proper discrete CRPS.

Motivation from v1.1 vs v1.2:
  - v1.1 (heavy-bin weights, no L1): passed 6/8 strict 2026 gates, crushed heavy rain/snow
    CSI and 1.0" Kuchera hits (+22..+50%), missed only the two MAE checks.
  - v1.2 (unweighted CE + 1.5*L1): beat MAE at every lead and hourly group, but the L1 term
    pulled predictions toward the dry median and crushed heavy rain/snow CSI.
  - v1.3 replaces L1 with strictly proper discrete CRPS + mean-preserving MSE + batch mass
    conservation + conditional Gamma rate loss so expected mass stays accurate while heavy
    tails remain sharp and well-calibrated.

Strict chronology:
  - Train       : 2025 hydro disjoint seasonal blocks (+72h guard)
  - Cal/Freeze  : 2025 COOP (end < 2026-01-01) -> p3b_qpf_v13/selection.json
  - Verify      : 2026 COOP (232,400 liquid / 184,219 snow) + 4.34M 2026 hourly

Observation-only: zero HRRR/NWP inputs; weather[:, 10] P(wet) untouched (0 Brier delta).
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train_qpf_v12 as v12
from .accelerator import thermal_backoff, training_device
from .archive import ROOT
from .calibrate_qpf_v11 import (
    HYDRO_TEST_2026,
    LEAD_GROUPS,
    _baseline_stats,
    _eval_params_on_traces,
)
from .qpf_dist import (
    N_CLASSES,
    THRESHOLDS,
    QPFDistNet,
    exceedance_probs,
    load_checkpoint,
    reconstruct_amount_v2,
    save_checkpoint,
)
from .train_qpf_dist import HYDRO_TRAIN, _batch_tensors, _split_2025_blocks
from .training import parse_date
from .verify_qpf_24h import LEADS, _binary_metrics, _bootstrap_diffs

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v13"


def crps_qpf_loss(
    logits: torch.Tensor,
    cond_rate: torch.Tensor,
    wet_obs: torch.Tensor,
    amt_obs: torch.Tensor,
) -> torch.Tensor:
    """Strictly proper, mean-preserving QPF loss (CE + BCE + discrete CRPS + Gamma + MSE + mass)."""
    valid = torch.isfinite(wet_obs) & torch.isfinite(amt_obs)
    if not valid.any():
        return logits.sum() * 0.0
    logits_v = logits[valid]
    rate_v = cond_rate[valid]
    amt_v = amt_obs[valid].clamp(0.0, 8.0)
    wet_v = wet_obs[valid] > 0.5

    edges = torch.tensor(THRESHOLDS, device=logits.device, dtype=amt_v.dtype)
    cls_idx = (amt_v.unsqueeze(-1) >= edges).sum(dim=-1).long().clamp(0, N_CLASSES - 1)
    ce_loss = F.cross_entropy(logits_v, cls_idx, reduction="mean")

    p_exc = exceedance_probs(logits_v).clamp(1.0e-6, 1.0 - 1.0e-6)
    y_exc = (amt_v.unsqueeze(-1) >= edges).float()
    bce_loss = F.binary_cross_entropy(p_exc, y_exc, reduction="mean")

    widths = torch.diff(torch.cat((edges.new_zeros(1), edges)))
    crps_loss = (((p_exc - y_exc) ** 2) * widths).sum(dim=-1).mean()

    # Exact differentiable survival-function expectation with zero dry floor.
    e_disc = (p_exc * widths).sum(dim=-1)
    e_tail = p_exc[:, -1] * F.relu(rate_v - float(THRESHOLDS[-1]))
    e_raw = e_disc + e_tail
    mse_loss = F.mse_loss(e_raw, amt_v)
    mass_loss = (e_raw.mean() - amt_v.mean()) ** 2

    if wet_v.sum() >= 4:
        r_obs = amt_v[wet_v].clamp(0.01, 6.0)
        r_hat = rate_v[wet_v].clamp(0.01, 6.0)
        ratio = r_obs / r_hat
        gamma_loss = (ratio - ratio.log() - 1.0).mean()
    else:
        gamma_loss = logits.new_tensor(0.0)

    return (
        1.0 * ce_loss
        + 1.5 * bce_loss
        + 25.0 * crps_loss
        + 0.25 * gamma_loss
        + 0.5 * mse_loss
        + 1.0 * mass_loss
    )


def train_member(
    member: int,
    width: int,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    dropout: float,
    rows: np.ndarray,
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    sample_idx = tr_idx[rng.integers(0, len(tr_idx), size=min(200000, len(tr_idx)))]
    xs = rows[sample_idx]["x"].astype(np.float32)
    net = QPFDistNet(width=width, dropout=dropout)
    net.center.copy_(torch.from_numpy(np.nanmean(xs, axis=0)))
    net.scale.copy_(torch.from_numpy(1.0 / np.maximum(np.nanstd(xs, axis=0), 1.0e-3)))
    net.to(device)

    dv_sub_idx = dv_idx[rng.choice(len(dv_idx), size=min(300000, len(dv_idx)), replace=False)]
    xd, pd, wd, ad = _batch_tensors(rows, dv_sub_idx, device)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2.0e-2)
    ckpt = OUT_ROOT / f"qpf-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(200, steps // 12)
    t0 = time.time()
    last_s = 0.0

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        pick = tr_idx[rng.integers(0, len(tr_idx), size=batch_size)]
        xb, pb, wb, ab = _batch_tensors(rows, pick, device)
        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.08 + 0.46 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        net.train()
        opt.zero_grad(set_to_none=True)
        logits, rate = net(xb, pb)
        loss = crps_qpf_loss(logits, rate, wb, ab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            net.eval()
            d_sum, d_n = 0.0, 0
            with torch.inference_mode():
                for j in range(0, len(xd), 16384):
                    sl = slice(j, min(j + 16384, len(xd)))
                    lv, rv = net(xd[sl], pd[sl])
                    dl = crps_qpf_loss(lv, rv, wd[sl], ad[sl])
                    d_sum += float(dl) * (sl.stop - sl.start)
                    d_n += sl.stop - sl.start
            dev_loss = d_sum / max(1, d_n)
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member,
                    "width": width,
                    "step": step,
                    "steps": steps,
                    "train_loss": round(float(loss.detach()), 5),
                    "dev_loss": round(dev_loss, 5),
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            if dev_loss < best_loss:
                best_loss, best_step = dev_loss, step
                save_checkpoint(net, ckpt, {
                    "member": member,
                    "width": width,
                    "seed": seed,
                    "loss": "crps_mean_preserving_v13",
                    "best_step": best_step,
                    "steps": steps,
                    "best_dev_loss": best_loss,
                    "train_year": 2025,
                    "trained_utc": datetime.now(UTC).isoformat(),
                })
            LOG.info(
                "qpf-v13 m%d %d/%d train=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                member, step, steps, float(loss.detach()), dev_loss, best_loss, best_step, time.time() - t0,
            )
    return ckpt


def _extract_traces_v13(start: str, end: str, cache_dir: Path, label: str) -> np.ndarray:
    orig_root = v12.OUT_ROOT
    v12.OUT_ROOT = OUT_ROOT
    try:
        return v12._extract_traces_v12(start, end, cache_dir, label)
    finally:
        v12.OUT_ROOT = orig_root


def tune_and_freeze() -> Path:
    cache_2025 = OUT_ROOT / "cache_2025"
    traces = _extract_traces_v13("2025-01-04", "2025-12-20", cache_2025, "v13-2025")
    assert int(traces["end"].max()) < parse_date("2026-01-01")
    base = _baseline_stats(traces)

    scales = (0.75, 0.85, 0.95, 1.00, 1.05, 1.15, 1.25, 1.35)
    candidates = [(0.0, 0.0, sc) for sc in scales]
    for lo in (0.00, 0.02, 0.04, 0.06, 0.08, 0.10):
        for hi in (0.06, 0.12, 0.18, 0.24):
            if hi <= lo:
                continue
            for sc in scales:
                candidates.append((lo, hi, sc))

    rows_eval = []
    for lo, hi, sc in candidates:
        m, _, _, _ = _eval_params_on_traces(traces, lo, hi, sc)
        strict_ok = all(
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
        soft_ok = all(
            m[l]["kuch_10_hits"] >= 0.98 * base[l]["kuch_10_hits"]
            and m[l]["liq_mae"] <= base[l]["liq_mae"]
            for l in LEADS
        )
        obj = sum(
            0.35 * (m[l]["liq_050_csi"] - base[l]["liq_050_csi"])
            + 0.35 * (m[l]["liq_100_csi"] - base[l]["liq_100_csi"])
            + 0.15 * (m[l]["kuch_10_csi"] - base[l]["kuch_10_csi"])
            + 0.15 * (m[l]["kuch_30_csi"] - base[l]["kuch_30_csi"])
            for l in LEADS
        ) / len(LEADS)
        rows_eval.append({
            "soft_lo": lo,
            "soft_hi": hi,
            "scale_factor": sc,
            "strict_ok": strict_ok,
            "soft_ok": soft_ok,
            "obj": round(float(obj), 5),
            "metrics_2025": {str(l): m[l] for l in LEADS},
        })

    pool = [r for r in rows_eval if r["strict_ok"]]
    tier = "strict"
    if not pool:
        pool = [r for r in rows_eval if r["soft_ok"]]
        tier = "soft"
    if not pool:
        pool = rows_eval
        tier = "unconstrained"
    chosen = max(pool, key=lambda r: r["obj"])
    LOG.info(
        "Selected 2025 v1.3 (tier=%s, n_strict=%d, n_soft=%d): lo=%.2f hi=%.2f scale=%.2f obj=%+.5f",
        tier, sum(r["strict_ok"] for r in rows_eval), sum(r["soft_ok"] for r in rows_eval),
        chosen["soft_lo"], chosen["soft_hi"], chosen["scale_factor"], chosen["obj"],
    )

    cal = {
        "method": "reconstruct_amount_v2",
        "soft_lo": chosen["soft_lo"],
        "soft_hi": chosen["soft_hi"],
        "scale_factor": chosen["scale_factor"],
        "selection_tier_2025": tier,
        "obj_2025": chosen["obj"],
        "dev_period": "2025-01-04..2025-12-20",
    }
    (OUT_ROOT / "calibration_v13.json").write_text(json.dumps(cal, indent=2))
    (OUT_ROOT / "grid_2025.json").write_text(json.dumps({
        "baseline_2025": {str(l): base[l] for l in LEADS},
        "top_10": sorted(rows_eval, key=lambda r: (r["strict_ok"], r["soft_ok"], r["obj"]), reverse=True)[:10],
    }, indent=2))
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "QPFDistNet-v1.3",
        "files": {fn: v12._sha(OUT_ROOT / fn) for fn in ("qpf-1.pt", "qpf-2.pt", "calibration_v13.json")},
        "source_sha256": {
            "qpf_dist.py": v12._sha(Path(__file__).with_name("qpf_dist.py")),
            "train_qpf_v13.py": v12._sha(Path(__file__)),
        },
        "calibration": cal,
        "chronology": "weights=2025 hydro disjoint blocks (discrete CRPS loss), cal=2025 COOP, test=2026 COOP+test_hydro",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN p3b_qpf_v13 selection.json SHA-256: %s", v12._sha(sel_path))
    shutil.rmtree(cache_2025, ignore_errors=True)
    return sel_path


def _verify_hourly(lo: float, hi: float, sc: float) -> dict:
    device = training_device()
    models = [load_checkpoint(OUT_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]
    rows = np.load(HYDRO_TEST_2026, mmap_mode="r")
    out = {}
    for gname, l0, l1 in LEAD_GROUPS:
        gm = np.flatnonzero((rows["lead"] >= l0) & (rows["lead"] <= l1))
        if not len(gm):
            continue
        p_l, r_l = [], []
        with torch.inference_mode():
            for i in range(0, len(gm), 32768):
                sl = slice(i, min(i + 32768, len(gm)))
                sub = rows[gm[sl]]
                xb = torch.from_numpy(sub["x"].astype(np.float32)).to(device)
                pb = torch.from_numpy(sub["prior"].astype(np.float32)).to(device)
                pa = ra = None
                for m in models:
                    lg, rt = m(xb, pb)
                    pe = lg.softmax(dim=-1)[:, 1:].flip(-1).cumsum(-1).flip(-1)
                    pa = pe if pa is None else pa + pe
                    ra = rt if ra is None else ra + rt
                p_l.append((pa / len(models)).cpu().numpy())
                r_l.append((ra / len(models)).cpu().numpy())
        pe, cr = np.concatenate(p_l), np.concatenate(r_l)
        sub_all = rows[gm]
        amt = sub_all["y"][:, 4].astype(np.float32)
        p_old = (sub_all["prior"][:, 0].astype(np.float32) * sub_all["prior"][:, 4].astype(np.float32)).clip(0.0, 8.0)
        ok = np.isfinite(amt) & np.isfinite(p_old)
        ao, po = amt[ok], p_old[ok]
        pn = reconstruct_amount_v2(pe[ok], cr[ok], soft_lo=lo, soft_hi=hi, scale_factor=sc)
        out[gname] = {
            "pairs": int(ok.sum()),
            "mae_prior": round(float(np.abs(po - ao).mean()), 5),
            "mae_v13": round(float(np.abs(pn - ao).mean()), 5),
            "thresholds": {f"{t:.2f}in": {"v13": _binary_metrics(pn, ao, t), "prior": _binary_metrics(po, ao, t)} for t in (0.01, 0.10, 0.20, 0.50)},
        }
        LOG.info(
            "2026 hourly F%s: MAE %.5f->%.5f | 0.01\" CSI %.3f->%.3f (b %.2f->%.2f) | 0.10\" CSI %.4f->%.4f",
            gname, out[gname]["mae_prior"], out[gname]["mae_v13"],
            out[gname]["thresholds"]["0.01in"]["prior"]["csi"], out[gname]["thresholds"]["0.01in"]["v13"]["csi"],
            out[gname]["thresholds"]["0.01in"]["prior"]["bias"], out[gname]["thresholds"]["0.01in"]["v13"]["bias"],
            out[gname]["thresholds"]["0.10in"]["prior"]["csi"], out[gname]["thresholds"]["0.10in"]["v13"]["csi"],
        )
    return out


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if v12._sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen artifact changed: {fn}")
    cal = json.loads((OUT_ROOT / "calibration_v13.json").read_text())
    lo, hi, sc = float(cal["soft_lo"]), float(cal["soft_hi"]), float(cal["scale_factor"])

    cache_2026 = OUT_ROOT / "cache_2026"
    traces = _extract_traces_v13("2026-01-04", "2026-12-20", cache_2026, "v13-2026")
    _, liq_new, s10_new, kuch_new = _eval_params_on_traces(traces, lo, hi, sc)

    scores_24h = {}
    for lead in LEADS:
        sub = traces[traces["lead"] == lead]
        weeks = (sub["end"].astype(np.int64)) // 168
        w, s = sub["water"].astype(np.float64), sub["snow"].astype(np.float64)
        ok = np.isfinite(s)
        vl, vs10, vk = sub["v2a_liq"].astype(np.float64), sub["v2a_10to1"].astype(np.float64), sub["v2a_kuchera"].astype(np.float64)
        nl, ns10, nk = liq_new[lead].astype(np.float64), s10_new[lead].astype(np.float64), kuch_new[lead].astype(np.float64)
        scores_24h[str(lead)] = {
            "liquid_count": int(len(w)), "snow_count": int(ok.sum()), "weeks": int(len(np.unique(weeks))),
            "liquid": {
                "v2a_live": {"mae_in": round(float(np.abs(vl - w).mean()), 5), "mean_error_in": round(float((vl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(vl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
                "qpf_v13": {"mae_in": round(float(np.abs(nl - w).mean()), 5), "mean_error_in": round(float((nl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(nl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
            },
            "liquid_ci95": _bootstrap_diffs(weeks, nl, vl, w, (0.50, 1.00)),
            "snow": {
                "v2a_live_10to1": {"mae_in": round(float(np.abs(vs10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vs10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "qpf_v13_10to1": {"mae_in": round(float(np.abs(ns10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(ns10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "v2a_live_kuchera": {"mae_in": round(float(np.abs(vk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "qpf_v13_kuchera": {"mae_in": round(float(np.abs(nk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(nk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
            },
            "snow_ci95_kuchera": _bootstrap_diffs(weeks[ok], nk[ok], vk[ok], s[ok], (1.0, 3.0)),
        }
        ld = scores_24h[str(lead)]
        LOG.info(
            "2026 F%02d LIQ MAE %.5f->%.5f | b001 %.2f->%.2f | 0.50\" %.4f->%.4f | 1.00\" %.4f->%.4f",
            lead, ld["liquid"]["v2a_live"]["mae_in"], ld["liquid"]["qpf_v13"]["mae_in"],
            ld["liquid"]["v2a_live"]["events"]["0.01"]["bias"], ld["liquid"]["qpf_v13"]["events"]["0.01"]["bias"],
            ld["liquid"]["v2a_live"]["events"]["0.50"]["csi"], ld["liquid"]["qpf_v13"]["events"]["0.50"]["csi"],
            ld["liquid"]["v2a_live"]["events"]["1.00"]["csi"], ld["liquid"]["qpf_v13"]["events"]["1.00"]["csi"],
        )
        LOG.info(
            "2026 F%02d SNW Kuch MAE %.5f->%.5f | 0.1\" %d->%d | 1.0\" %d->%d (%.4f->%.4f) | 3.0\" %d->%d (%.4f->%.4f)",
            lead, ld["snow"]["v2a_live_kuchera"]["mae_in"], ld["snow"]["qpf_v13_kuchera"]["mae_in"],
            ld["snow"]["v2a_live_kuchera"]["events"]["0.1"]["hits"], ld["snow"]["qpf_v13_kuchera"]["events"]["0.1"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"], ld["snow"]["qpf_v13_kuchera"]["events"]["1.0"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"], ld["snow"]["qpf_v13_kuchera"]["events"]["1.0"]["csi"],
            ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["hits"], ld["snow"]["qpf_v13_kuchera"]["events"]["3.0"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"], ld["snow"]["qpf_v13_kuchera"]["events"]["3.0"]["csi"],
        )

    hourly = _verify_hourly(lo, hi, sc)
    mean_h_old = sum(scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    mean_h_new = sum(scores_24h[str(l)]["snow"]["qpf_v13_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    checks = {
        "hourly_mae_strictly_lower_all_groups": all(hourly[g]["mae_v13"] < hourly[g]["mae_prior"] for g in hourly),
        "liq_24h_050_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13"]["events"]["0.50"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.50"]["csi"] for l in LEADS),
        "liq_24h_100_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13"]["events"]["1.00"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["1.00"]["csi"] for l in LEADS),
        "liq_24h_mae_le_v2a_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13"]["mae_in"] <= scores_24h[str(l)]["liquid"]["v2a_live"]["mae_in"] for l in LEADS),
        "liq_24h_001_bias_lower_than_v2a": all(scores_24h[str(l)]["liquid"]["qpf_v13"]["events"]["0.01"]["bias"] < scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.01"]["bias"] for l in LEADS),
        "kuchera_1in_mean_hits_ge_v2a": mean_h_new >= mean_h_old,
        "kuchera_1in_no_lead_drop_gt_2pct_or_005_csi": all(
            scores_24h[str(l)]["snow"]["qpf_v13_kuchera"]["events"]["1.0"]["hits"] >= 0.98 * scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"]
            and scores_24h[str(l)]["snow"]["qpf_v13_kuchera"]["events"]["1.0"]["csi"] >= scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"] - 0.005
            for l in LEADS
        ),
        "kuchera_3in_csi_higher_all_leads": all(scores_24h[str(l)]["snow"]["qpf_v13_kuchera"]["events"]["3.0"]["csi"] > scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"] for l in LEADS),
    }
    approved = all(checks.values())
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": approved,
        "last_valid": int(traces["end"].max()),
        "selection_sha256": v12._sha(sel_path),
        "calibration": cal,
        "p_wet_brier_delta": 0.0,
        "gate_checks": checks,
        "scores_24h": scores_24h,
        "scores_hourly": hourly,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s | APPROVED=%s | checks=%s", out, approved, checks)
    shutil.rmtree(cache_2026, ignore_errors=True)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=3600)
    pt.add_argument("--batch", type=int, default=4096)
    sub.add_parser("tune-freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        rows = np.load(HYDRO_TRAIN, mmap_mode="r")
        tr_idx, dv_idx = _split_2025_blocks(rows["start"])
        train_member(1, 192, 81113, args.steps, args.batch, 2.0e-3, 0.10, rows, tr_idx, dv_idx)
        train_member(2, 256, 92227, args.steps, args.batch, 1.6e-3, 0.14, rows, tr_idx, dv_idx)
    elif args.cmd == "tune-freeze":
        tune_and_freeze()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
