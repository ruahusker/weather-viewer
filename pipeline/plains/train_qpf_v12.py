"""Train, calibrate & verify strictly calibrated QPFDistNet-v1.2 (no mass inflation).

Fixes the two root causes identified in p3b_qpf (v1) and p3b_qpf_v11:
  1. Unweighted calibrated CE (cls_w=1.0) + uniform exceedance BCE (tw=1.0) +
     0.15 * Gamma + 1.5 * L1(raw_expectation, amt_obs) eliminates the upward
     mass inflation caused by v1's heavy-bin loss weights.
  2. Expands 2025 COOP smooth Hermite gate grid to include scale < 1.0
     (0.65..1.08) so MAE AND heavy-rain/heavy-snow CSI AND 1.0" Kuchera hits
     can all beat v2a_live simultaneously.

Strict chronology:
  - Train       : 2025 hydro disjoint seasonal blocks (+72h guard)
  - Cal/Freeze  : 2025 COOP (end < 2026-01-01) -> p3b_qpf_v12/selection.json
  - Verify      : 2026 COOP (232,400 liquid / 184,219 snow) + 4.34M 2026 hourly

Observation-only: zero HRRR/NWP inputs; weather[:, 10] P(wet) untouched (0 Brier delta).
"""

from __future__ import annotations

import argparse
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
from torch.nn import functional as F

from ..weather_indices import snow_ratio
from . import precip
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .calibrate_qpf_v11 import (
    HYDRO_TEST_2026,
    LEAD_GROUPS,
    TRACE_DTYPE,
    _baseline_stats,
    _eval_params_on_traces,
    _raw_expectation,
)
from .columns import surface_anchor
from .coverage import EXTENDED, HORIZON, NATIONAL
from .daily_reports import reports
from .domain import WIDTH
from .forecast import constrain, interpolate_profiles
from .interpolation import Analysis
from .local_bias import locations
from .observations import instant
from .products import temperatures
from .qpf_dist import (
    N_CLASSES,
    THRESHOLDS,
    QPFDistNet,
    exceedance_probs,
    load_checkpoint,
    reconstruct_amount_v2,
    save_checkpoint,
)
from .records import History
from .release import Release
from .train_qpf_dist import HYDRO_TRAIN, _batch_tensors, _split_2025_blocks
from .training import parse_date
from .verification import station_pixels
from .verify_qpf_24h import LEADS, _binary_metrics, _bootstrap_diffs, _predict_qpf
from .winter import snow_fraction, warmest_k

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v12"
RELEASE_DIR = ROOT / "releases" / "fart-conus-v2a"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def calibrated_qpf_loss(
    logits: torch.Tensor,
    cond_rate: torch.Tensor,
    wet_obs: torch.Tensor,
    amt_obs: torch.Tensor,
) -> torch.Tensor:
    """Strictly calibrated QPF loss: unweighted CE + uniform BCE + 0.15 Gamma + 1.5 L1."""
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

    # Exact differentiable survival-function expectation with NO floor.
    widths = torch.diff(torch.cat((edges.new_zeros(1), edges)))
    e_disc = (p_exc * widths).sum(dim=-1)
    e_tail = p_exc[:, -1] * F.relu(rate_v - float(THRESHOLDS[-1]))
    e_raw = e_disc + e_tail
    l1_loss = F.l1_loss(e_raw, amt_v)

    if wet_v.sum() >= 4:
        r_obs = amt_v[wet_v].clamp(0.01, 6.0)
        r_hat = rate_v[wet_v].clamp(0.01, 6.0)
        ratio = r_obs / r_hat
        gamma_loss = (ratio - ratio.log() - 1.0).mean()
    else:
        gamma_loss = logits.new_tensor(0.0)
    return 1.0 * ce_loss + 2.0 * bce_loss + 0.15 * gamma_loss + 1.5 * l1_loss


def train_member(
    member: int, width: int, seed: int, steps: int, batch_size: int, lr: float, dropout: float,
    rows: np.ndarray, tr_idx: np.ndarray, dv_idx: np.ndarray,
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
        loss = calibrated_qpf_loss(logits, rate, wb, ab)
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
                    dl = calibrated_qpf_loss(lv, rv, wd[sl], ad[sl])
                    d_sum += float(dl) * (sl.stop - sl.start)
                    d_n += sl.stop - sl.start
            dev_loss = d_sum / max(1, d_n)
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "width": width, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 5), "dev_loss": round(dev_loss, 5),
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            if dev_loss < best_loss:
                best_loss, best_step = dev_loss, step
                save_checkpoint(net, ckpt, {
                    "member": member, "width": width, "seed": seed, "loss": "calibrated_v12",
                    "best_step": best_step, "steps": steps, "best_dev_loss": best_loss,
                    "train_year": 2025, "trained_utc": datetime.now(UTC).isoformat(),
                })
            LOG.info("qpf-v12 m%d %d/%d train=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                     member, step, steps, float(loss.detach()), dev_loss, best_loss, best_step, time.time() - t0)
    return ckpt


def _extract_traces_v12(start: str, end: str, cache_dir: Path, label: str) -> np.ndarray:
    if not NATIONAL or EXTENDED or HORIZON != 60:
        raise ValueError("Run with WX_PLAINS_DOMAIN=conus (EXTENDED=0, HORIZON=60)")
    first, last = parse_date(start), parse_date(end)
    device = training_device()
    model = Release.load(RELEASE_DIR)
    qpf_models = [load_checkpoint(OUT_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]

    ref_ids, _ = locations()
    ref_y, ref_x = station_pixels(catalog()["surface"], ref_ids)
    ref_cells = ref_y.astype(int) * WIDTH + ref_x.astype(int)
    n_ref = len(ref_cells)
    ref_idx = np.arange(n_ref)

    cache_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    t0 = time.time()

    for block_start in range(first, last, 24 * 28):
        block_end = min(block_start + 24 * 28, last)
        seg_path = cache_dir / f"{block_start}.npy"
        if seg_path.exists():
            segments.append(np.load(seg_path, allow_pickle=False))
            continue

        measurements = reports(block_start, block_end, cooperative=True)
        days, day = np.unique(measurements["valid"] // 24, return_inverse=True)
        rng = np.random.default_rng(4173 + block_start)
        residue = rng.integers(6, size=len(days))[day]
        obs = measurements[(measurements["valid"] % 6 == residue) & np.isfinite(measurements["water"])]
        if not len(obs):
            continue

        obs_cells_u, obs_inv = np.unique(obs["y"].astype(int) * WIDTH + obs["x"].astype(int), return_inverse=True)
        all_cells = np.concatenate((ref_cells, obs_cells_u))
        analysis = Analysis(model.forecaster.ids, np.divmod(all_cells, WIDTH), softness=model.manifest["softness"])
        n_obs_u = len(obs_cells_u)
        env = precip.Environment(analysis.layout.points, reference=ref_idx)
        obs_elev = analysis.elev[n_ref:]

        history = History.load(block_start - max(LEADS) - 48, block_end - 1)
        data = np.empty((len(LEADS), len(obs)), dtype=TRACE_DTYPE)
        data["end"] = obs["valid"]
        data["station"] = obs["id"]
        data["water"] = obs["water"]
        data["snow"] = obs["snow"]

        ends, indices = np.unique(obs["valid"], return_index=True)
        starts = np.unique(ends[:, None] - np.array(LEADS))
        cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        head = 0

        for valid_end, sl_start, sl_end in zip(ends, indices, np.append(indices[1:], len(obs))):
            cache = {t: v for t, v in cache.items() if t >= valid_end - max(LEADS)}
            while head < len(starts) and starts[head] <= valid_end - min(LEADS):
                issues = starts[head : head + 5]
                w = history.inputs(issues)
                surface, anchors = model.forecaster.predict(w)
                if model.air is not None:
                    anchors = model.air.predict(w, anchors)
                profiles = interpolate_profiles(w, anchors)
                init_flags = env.initial(w.surface[:, 0])
                for i, issue in enumerate(issues):
                    cache[int(issue)] = (surface[i], profiles[i], init_flags[i])
                head += len(issues)

            sl = slice(int(sl_start), int(sl_end))
            rows_u, inv_sub = np.unique(obs_inv[sl], return_inverse=True)
            n_sub = len(rows_u)
            for k, lead in enumerate(LEADS):
                out = data[k, sl]
                out["lead"] = lead
                s_arr, p_arr, init_obs = cache[int(valid_end - lead)]
                leads_arr = np.arange(lead - 24, lead + 1)
                times_arr = valid_end - lead + leads_arr

                interp = analysis.surface(s_arr[leads_arr], times_arr, model.terrain)
                f_all = model.calibration.apply(constrain(interp), leads_arr, times_arr, analysis.layout)
                levels = p_arr[leads_arr[1:]]
                upper_sub = (
                    analysis.aloft[n_ref + rows_u] @ levels.transpose(1, 0, 2, 3).reshape(levels.shape[1], -1)
                ).reshape(n_sub, 24, 8, 5).transpose(1, 0, 2, 3).copy()

                upper_pad = np.zeros((24, n_ref + n_obs_u, 8, 5), dtype=np.float32)
                upper_pad[:, n_ref + rows_u] = upper_sub
                x_all = env.features(
                    times_arr[1:], leads_arr[1:], f_all[1:], upper_pad,
                    np.broadcast_to(init_obs[None], (24, n_ref + n_obs_u, 4)),
                )
                del upper_pad
                x_sub = x_all[:, n_ref + rows_u].reshape(24 * n_sub, -1).astype(np.float32, copy=False)
                f_obs = f_all[:, n_ref + rows_u]
                prior_sub = f_obs[1:, :, precip.PRIOR].reshape(24 * n_sub, 5).astype(np.float32, copy=False)
                del x_all

                pred_v2a = model.precip.predict(x_sub, prior_sub)
                liq_v2a = np.empty((24, n_sub), dtype=np.float32)
                for hi in range(24):
                    slh = slice(hi * n_sub, (hi + 1) * n_sub)
                    upd, _ = model.precip.update(int(leads_arr[1 + hi]), f_obs[1 + hi], pred_v2a[slh])
                    liq_v2a[hi] = upd[:, 10] * upd[:, 11]

                pe_sub, cr_sub = _predict_qpf(qpf_models, x_sub, prior_sub, device)
                p_wet = pe_sub[:, 0].reshape(24, n_sub)
                raw_e = _raw_expectation(pe_sub, cr_sub).reshape(24, n_sub)

                elev_sub = obs_elev[rows_u]
                wet = temperatures(f_obs, elev_sub)["wet_bulb_2m"]
                frac = snow_fraction((wet - 32) / 1.8)
                sf = ((frac[1:] + frac[:-1]) * 0.5).astype(np.float32)

                u_flat = upper_sub.reshape(-1, 8, 5).copy()
                valid_flat = np.repeat(times_arr[1:], n_sub)
                sfc = surface_anchor(f_obs[1:].reshape(24 * n_sub, -1), np.tile(elev_sub, 24), u_flat)
                if model.layers is not None:
                    model.layers.reconcile(sfc, u_flat, valid_flat, np.repeat(leads_arr[1:], n_sub))
                ratios = np.empty(24 * n_sub, dtype=np.float32)
                for i in range(0, len(sfc), 8192):
                    blk = slice(i, i + 8192)
                    col = model.vertical.profile(sfc[blk], u_flat[blk], valid_flat[blk])
                    ratios[blk] = snow_ratio(warmest_k(sfc[blk], col))
                ratios = ratios.reshape(24, n_sub)

                s_v2a = liq_v2a * sf
                out["v2a_liq"] = liq_v2a.sum(0)[inv_sub]
                out["v2a_10to1"] = (s_v2a.sum(0) * 10.0)[inv_sub]
                out["v2a_kuchera"] = (s_v2a * ratios).sum(0)[inv_sub]
                out["p_wet"] = p_wet.T[inv_sub].astype(np.float16)
                out["raw_e"] = raw_e.T[inv_sub].astype(np.float16)
                out["snow_frac"] = sf.T[inv_sub].astype(np.float16)
                out["ratio"] = ratios.T[inv_sub].astype(np.float16)

        flat = data.ravel()
        tmp = seg_path.with_suffix(".partial")
        with tmp.open("wb") as fh:
            np.save(fh, flat, allow_pickle=False)
        tmp.replace(seg_path)
        segments.append(flat)
        LOG.info("[%s] block %s..%s: %d obs (elapsed %.1fs)",
                 label, instant(block_start).date(), instant(block_end - 1).date(), len(obs), time.time() - t0)
    return np.concatenate(segments)


def tune_and_freeze() -> Path:
    cache_2025 = OUT_ROOT / "cache_2025"
    traces = _extract_traces_v12("2025-01-04", "2025-12-20", cache_2025, "v12-2025")
    assert int(traces["end"].max()) < parse_date("2026-01-01")
    base = _baseline_stats(traces)

    candidates = [(0.0, 0.0, sc) for sc in (0.75, 0.85, 0.92, 1.00, 1.08)]
    for lo in (0.0, 0.02, 0.04, 0.06):
        for hi in (0.06, 0.12, 0.18, 0.25):
            if hi <= lo:
                continue
            for sc in (0.65, 0.75, 0.85, 0.92, 1.00, 1.08):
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
            "soft_lo": lo, "soft_hi": hi, "scale_factor": sc,
            "strict_ok": strict_ok, "soft_ok": soft_ok, "obj": round(float(obj), 5),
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
        "Selected 2025 v1.2 (tier=%s, n_strict=%d, n_soft=%d): lo=%.2f hi=%.2f scale=%.2f obj=%+.5f",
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
    (OUT_ROOT / "calibration_v12.json").write_text(json.dumps(cal, indent=2))
    (OUT_ROOT / "grid_2025.json").write_text(json.dumps({
        "baseline_2025": {str(l): base[l] for l in LEADS},
        "top_10": sorted(rows_eval, key=lambda r: (r["strict_ok"], r["soft_ok"], r["obj"]), reverse=True)[:10],
    }, indent=2))
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "QPFDistNet-v1.2",
        "files": {fn: _sha(OUT_ROOT / fn) for fn in ("qpf-1.pt", "qpf-2.pt", "calibration_v12.json")},
        "source_sha256": {
            "qpf_dist.py": _sha(Path(__file__).with_name("qpf_dist.py")),
            "train_qpf_v12.py": _sha(Path(__file__)),
        },
        "calibration": cal,
        "chronology": "weights=2025 hydro disjoint blocks (calibrated loss), cal=2025 COOP, test=2026 COOP+test_hydro",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN p3b_qpf_v12 selection.json SHA-256: %s", _sha(sel_path))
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
            "mae_v12": round(float(np.abs(pn - ao).mean()), 5),
            "thresholds": {f"{t:.2f}in": {"v12": _binary_metrics(pn, ao, t), "prior": _binary_metrics(po, ao, t)} for t in (0.01, 0.10, 0.20, 0.50)},
        }
        LOG.info("2026 hourly F%s: MAE %.5f->%.5f | 0.01\" CSI %.3f->%.3f (b %.2f->%.2f) | 0.10\" CSI %.4f->%.4f",
                 gname, out[gname]["mae_prior"], out[gname]["mae_v12"],
                 out[gname]["thresholds"]["0.01in"]["prior"]["csi"], out[gname]["thresholds"]["0.01in"]["v12"]["csi"],
                 out[gname]["thresholds"]["0.01in"]["prior"]["bias"], out[gname]["thresholds"]["0.01in"]["v12"]["bias"],
                 out[gname]["thresholds"]["0.10in"]["prior"]["csi"], out[gname]["thresholds"]["0.10in"]["v12"]["csi"])
    return out


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen artifact changed: {fn}")
    cal = json.loads((OUT_ROOT / "calibration_v12.json").read_text())
    lo, hi, sc = float(cal["soft_lo"]), float(cal["soft_hi"]), float(cal["scale_factor"])

    cache_2026 = OUT_ROOT / "cache_2026"
    traces = _extract_traces_v12("2026-01-04", "2026-12-20", cache_2026, "v12-2026")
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
                "qpf_v12": {"mae_in": round(float(np.abs(nl - w).mean()), 5), "mean_error_in": round(float((nl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(nl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
            },
            "liquid_ci95": _bootstrap_diffs(weeks, nl, vl, w, (0.50, 1.00)),
            "snow": {
                "v2a_live_10to1": {"mae_in": round(float(np.abs(vs10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vs10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "qpf_v12_10to1": {"mae_in": round(float(np.abs(ns10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(ns10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "v2a_live_kuchera": {"mae_in": round(float(np.abs(vk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                "qpf_v12_kuchera": {"mae_in": round(float(np.abs(nk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(nk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
            },
            "snow_ci95_kuchera": _bootstrap_diffs(weeks[ok], nk[ok], vk[ok], s[ok], (1.0, 3.0)),
        }
        ld = scores_24h[str(lead)]
        LOG.info("2026 F%02d LIQ MAE %.5f->%.5f | b001 %.2f->%.2f | 0.50\" %.4f->%.4f | 1.00\" %.4f->%.4f",
                 lead, ld["liquid"]["v2a_live"]["mae_in"], ld["liquid"]["qpf_v12"]["mae_in"],
                 ld["liquid"]["v2a_live"]["events"]["0.01"]["bias"], ld["liquid"]["qpf_v12"]["events"]["0.01"]["bias"],
                 ld["liquid"]["v2a_live"]["events"]["0.50"]["csi"], ld["liquid"]["qpf_v12"]["events"]["0.50"]["csi"],
                 ld["liquid"]["v2a_live"]["events"]["1.00"]["csi"], ld["liquid"]["qpf_v12"]["events"]["1.00"]["csi"])
        LOG.info("2026 F%02d SNW Kuch MAE %.5f->%.5f | 0.1\" %d->%d | 1.0\" %d->%d (%.4f->%.4f) | 3.0\" %d->%d (%.4f->%.4f)",
                 lead, ld["snow"]["v2a_live_kuchera"]["mae_in"], ld["snow"]["qpf_v12_kuchera"]["mae_in"],
                 ld["snow"]["v2a_live_kuchera"]["events"]["0.1"]["hits"], ld["snow"]["qpf_v12_kuchera"]["events"]["0.1"]["hits"],
                 ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"], ld["snow"]["qpf_v12_kuchera"]["events"]["1.0"]["hits"],
                 ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"], ld["snow"]["qpf_v12_kuchera"]["events"]["1.0"]["csi"],
                 ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["hits"], ld["snow"]["qpf_v12_kuchera"]["events"]["3.0"]["hits"],
                 ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"], ld["snow"]["qpf_v12_kuchera"]["events"]["3.0"]["csi"])

    hourly = _verify_hourly(lo, hi, sc)
    mean_h_old = sum(scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    mean_h_new = sum(scores_24h[str(l)]["snow"]["qpf_v12_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    checks = {
        "hourly_mae_strictly_lower_all_groups": all(hourly[g]["mae_v12"] < hourly[g]["mae_prior"] for g in hourly),
        "liq_24h_050_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v12"]["events"]["0.50"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.50"]["csi"] for l in LEADS),
        "liq_24h_100_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v12"]["events"]["1.00"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["1.00"]["csi"] for l in LEADS),
        "liq_24h_mae_le_v2a_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v12"]["mae_in"] <= scores_24h[str(l)]["liquid"]["v2a_live"]["mae_in"] for l in LEADS),
        "liq_24h_001_bias_lower_than_v2a": all(scores_24h[str(l)]["liquid"]["qpf_v12"]["events"]["0.01"]["bias"] < scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.01"]["bias"] for l in LEADS),
        "kuchera_1in_mean_hits_ge_v2a": mean_h_new >= mean_h_old,
        "kuchera_1in_no_lead_drop_gt_2pct_or_005_csi": all(
            scores_24h[str(l)]["snow"]["qpf_v12_kuchera"]["events"]["1.0"]["hits"] >= 0.98 * scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"]
            and scores_24h[str(l)]["snow"]["qpf_v12_kuchera"]["events"]["1.0"]["csi"] >= scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"] - 0.005
            for l in LEADS
        ),
        "kuchera_3in_csi_higher_all_leads": all(scores_24h[str(l)]["snow"]["qpf_v12_kuchera"]["events"]["3.0"]["csi"] > scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"] for l in LEADS),
    }
    approved = all(checks.values())
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": approved,
        "last_valid": int(traces["end"].max()),
        "selection_sha256": _sha(sel_path),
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
    pt.add_argument("--steps", type=int, default=3200)
    pt.add_argument("--batch", type=int, default=4096)
    sub.add_parser("tune-freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        rows = np.load(HYDRO_TRAIN, mmap_mode="r")
        tr_idx, dv_idx = _split_2025_blocks(rows["start"])
        train_member(1, 192, 62111, args.steps, args.batch, 2.0e-3, 0.10, rows, tr_idx, dv_idx)
        train_member(2, 256, 73222, args.steps, args.batch, 1.6e-3, 0.14, rows, tr_idx, dv_idx)
    elif args.cmd == "tune-freeze":
        tune_and_freeze()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
