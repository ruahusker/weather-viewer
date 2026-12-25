"""Calibrate zero-floor smooth QPFDistNet-v1.1 on 2025 COOP, freeze, verify on 2026.

Uses the frozen p3b_qpf ensemble (qpf-1.pt, qpf-2.pt) with ZERO retraining:
  - tune-freeze : Replays 2025 COOP (cooperative-2025.npy, zero 2026 data),
                  selects (soft_lo, soft_hi, scale_factor) for reconstruct_amount_v2
                  preserving light snow (1.0" Kuchera hits >= v2a_live) while keeping
                  heavy-rain/heavy-snow gains, freezes p3b_qpf_v11/selection.json.
  - verify      : Verifies p3b_qpf_v11/selection.json SHA-256, scores held-out
                  2026 COOP (24h liquid + snowfall, 51-week CIs) AND all 4.34M valid
                  2026 hourly test_hydro pairs, evaluates promotion gate.

Observation-only: zero HRRR/NWP inputs; weather[:, 10] P(wet) untouched (0 Brier delta).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from ..weather_indices import snow_ratio
from . import precip
from .accelerator import training_device
from .archive import ROOT, catalog
from .columns import surface_anchor
from .coverage import EXTENDED, HORIZON, NATIONAL
from .daily_reports import reports
from .domain import WIDTH
from .forecast import constrain, interpolate_profiles
from .interpolation import Analysis
from .local_bias import locations
from .observations import instant
from .products import temperatures
from .qpf_dist import THRESHOLDS, load_checkpoint, reconstruct_amount_v2
from .records import History
from .release import Release
from .training import parse_date
from .verification import station_pixels
from .verify_qpf_24h import (
    EXPECTED_SELECTION_SHA256 as P3B_SEL_SHA,
    LEADS,
    _binary_metrics,
    _bootstrap_diffs,
    _predict_qpf,
)
from .winter import snow_fraction, warmest_k

LOG = logging.getLogger(__name__)
P3B_DIR = ROOT / "training" / "priority_20261225" / "p3b_qpf"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v11"
RELEASE_DIR = ROOT / "releases" / "fart-conus-v2a"
HYDRO_TEST_2026 = ROOT / "training" / "blend" / "test_hydro" / "cases.npy"
LEAD_GROUPS = (("1-3", 1, 3), ("4-12", 4, 12), ("13-24", 13, 24), ("25-48", 25, 48), ("49-60", 49, 60))

# Keep compact per-case 24-hour traces so 2025 grid search runs in < 5 seconds!
TRACE_DTYPE = np.dtype(
    [
        ("end", "<i8"),
        ("station", "S11"),
        ("lead", "i1"),
        ("water", "<f4"),
        ("snow", "<f4"),
        ("v2a_liq", "<f4"),
        ("v2a_10to1", "<f4"),
        ("v2a_kuchera", "<f4"),
        ("p_wet", "<f2", (24,)),
        ("raw_e", "<f2", (24,)),
        ("snow_frac", "<f2", (24,)),
        ("ratio", "<f2", (24,)),
    ]
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _raw_expectation(p_exc: np.ndarray, cond_rate: np.ndarray) -> np.ndarray:
    p = np.clip(p_exc, 0.0, 1.0)
    widths = np.diff(np.concatenate(([0.0], THRESHOLDS)))
    e_disc = (p * widths).sum(axis=-1)
    e_tail = p[:, -1] * np.maximum(0.0, cond_rate - float(THRESHOLDS[-1]))
    return (e_disc + e_tail).astype(np.float32)


def _verify_p3b_parent() -> None:
    sel_sha = _sha(P3B_DIR / "selection.json")
    if sel_sha != P3B_SEL_SHA:
        raise ValueError(f"p3b_qpf selection SHA mismatch: {sel_sha}")
    receipt = json.loads((P3B_DIR / "selection.json").read_text())
    for fn, exp in receipt["files"].items():
        if _sha(P3B_DIR / fn) != exp:
            raise ValueError(f"Frozen p3b_qpf file mismatch: {fn}")


def _extract_traces(start: str, end: str, cache_dir: Path, label: str) -> np.ndarray:
    """Replay COOP reports once and save compact 24h hourly traces."""
    if not NATIONAL or EXTENDED or HORIZON != 60:
        raise ValueError("Run with WX_PLAINS_DOMAIN=conus (EXTENDED=0, HORIZON=60)")
    first, last = parse_date(start), parse_date(end)
    device = training_device()
    model = Release.load(RELEASE_DIR)
    qpf_models = [load_checkpoint(P3B_DIR / f"qpf-{i}.pt", device)[0] for i in (1, 2)]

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

        for valid_end, sl_start, sl_end in zip(
            ends, indices, np.append(indices[1:], len(obs))
        ):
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
        LOG.info(
            "[%s] block %s..%s: %d obs, %d starts (elapsed %.1fs)",
            label, instant(block_start).date(), instant(block_end - 1).date(), len(obs), len(starts), time.time() - t0,
        )
    return np.concatenate(segments)


def _eval_params_on_traces(
    traces: np.ndarray, soft_lo: float, soft_hi: float, scale: float
) -> tuple[dict, dict, dict, dict]:
    """Vectorized 24h liquid & snow evaluation for one (soft_lo, soft_hi, scale) triple."""
    liq_p: dict[int, np.ndarray] = {}
    kuch_p: dict[int, np.ndarray] = {}
    s10_p: dict[int, np.ndarray] = {}
    meta: dict[int, dict] = {}
    for lead in LEADS:
        sub = traces[traces["lead"] == lead]
        pw = sub["p_wet"].astype(np.float32)
        re = sub["raw_e"].astype(np.float32)
        sf = sub["snow_frac"].astype(np.float32)
        rt = sub["ratio"].astype(np.float32)
        if soft_hi <= soft_lo:
            gate = (pw >= soft_lo).astype(np.float32)
        else:
            t = np.clip((pw - soft_lo) / (soft_hi - soft_lo), 0.0, 1.0)
            gate = t * t * (3.0 - 2.0 * t)
        liq_h = re * float(scale) * gate
        liq_24 = liq_h.sum(axis=1)
        snw_h = liq_h * sf
        s10_24 = snw_h.sum(axis=1) * 10.0
        kuch_24 = (snw_h * rt).sum(axis=1)
        liq_p[lead] = liq_24
        s10_p[lead] = s10_24
        kuch_p[lead] = kuch_24

        w = sub["water"].astype(np.float64)
        s = sub["snow"].astype(np.float64)
        ok = np.isfinite(s)
        meta[lead] = {
            "liq_mae": float(np.abs(liq_24 - w).mean()),
            "liq_050_csi": _binary_metrics(liq_24, w, 0.50)["csi"],
            "liq_100_csi": _binary_metrics(liq_24, w, 1.00)["csi"],
            "liq_001_bias": _binary_metrics(liq_24, w, 0.01)["bias"],
            "kuch_mae": float(np.abs(kuch_24[ok] - s[ok]).mean()),
            "kuch_01_hits": int(((kuch_24[ok] >= 0.1) & (s[ok] >= 0.1)).sum()),
            "kuch_10_hits": int(((kuch_24[ok] >= 1.0) & (s[ok] >= 1.0)).sum()),
            "kuch_10_csi": _binary_metrics(kuch_24[ok], s[ok], 1.0)["csi"],
            "kuch_30_csi": _binary_metrics(kuch_24[ok], s[ok], 3.0)["csi"],
        }
    return meta, liq_p, s10_p, kuch_p


def _baseline_stats(traces: np.ndarray) -> dict[int, dict]:
    out = {}
    for lead in LEADS:
        sub = traces[traces["lead"] == lead]
        w = sub["water"].astype(np.float64)
        s = sub["snow"].astype(np.float64)
        ok = np.isfinite(s)
        vl = sub["v2a_liq"].astype(np.float64)
        vk = sub["v2a_kuchera"].astype(np.float64)
        out[lead] = {
            "liq_mae": float(np.abs(vl - w).mean()),
            "liq_050_csi": _binary_metrics(vl, w, 0.50)["csi"],
            "liq_100_csi": _binary_metrics(vl, w, 1.00)["csi"],
            "liq_001_bias": _binary_metrics(vl, w, 0.01)["bias"],
            "kuch_mae": float(np.abs(vk[ok] - s[ok]).mean()),
            "kuch_01_hits": int(((vk[ok] >= 0.1) & (s[ok] >= 0.1)).sum()),
            "kuch_10_hits": int(((vk[ok] >= 1.0) & (s[ok] >= 1.0)).sum()),
            "kuch_10_csi": _binary_metrics(vk[ok], s[ok], 1.0)["csi"],
            "kuch_30_csi": _binary_metrics(vk[ok], s[ok], 3.0)["csi"],
        }
    return out


def tune_and_freeze() -> Path:
    _verify_p3b_parent()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cache_2025 = OUT_ROOT / "cache_2025"
    traces = _extract_traces("2025-01-04", "2025-12-20", cache_2025, "2025-dev")
    assert int(traces["end"].max()) < parse_date("2026-01-01"), "2025 traces leaked into 2026!"
    base = _baseline_stats(traces)
    LOG.info("2025 baseline v2a_live: %s", json.dumps(base))

    # Pre-registered smooth Hermite grid (includes pure zero-floor expectation).
    candidates = [(0.0, 0.0, 1.0), (0.0, 0.0, 0.90), (0.0, 0.0, 1.10)]
    for lo in (0.0, 0.02, 0.04, 0.06, 0.08):
        for hi in (0.06, 0.12, 0.18, 0.25):
            if hi <= lo:
                continue
            for sc in (0.90, 1.00, 1.10, 1.20):
                candidates.append((lo, hi, sc))

    rows_eval = []
    for lo, hi, sc in candidates:
        m, _, _, _ = _eval_params_on_traces(traces, lo, hi, sc)
        # Strict 2025 feasibility checks across all 3 leads.
        strict_ok = all(
            m[l]["kuch_10_hits"] >= base[l]["kuch_10_hits"]
            and m[l]["kuch_10_csi"] >= base[l]["kuch_10_csi"]
            and m[l]["kuch_01_hits"] >= 0.75 * base[l]["kuch_01_hits"]
            and m[l]["liq_mae"] <= base[l]["liq_mae"]
            and m[l]["liq_001_bias"] <= 2.2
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

    # Choose best strictly feasible candidate; fallback to soft feasible; else best obj.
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
        "Selected 2025 v1.1 config (tier=%s, n_strict=%d, n_soft=%d): lo=%.2f hi=%.2f scale=%.2f obj=%+.5f",
        tier, sum(r["strict_ok"] for r in rows_eval), sum(r["soft_ok"] for r in rows_eval),
        chosen["soft_lo"], chosen["soft_hi"], chosen["scale_factor"], chosen["obj"],
    )

    for fn in ("qpf-1.pt", "qpf-2.pt"):
        shutil.copyfile(P3B_DIR / fn, OUT_ROOT / fn)
    cal = {
        "method": "reconstruct_amount_v2",
        "soft_lo": chosen["soft_lo"],
        "soft_hi": chosen["soft_hi"],
        "scale_factor": chosen["scale_factor"],
        "selection_tier_2025": tier,
        "obj_2025": chosen["obj"],
        "dev_period": "2025-01-04..2025-12-20",
    }
    cal_path = OUT_ROOT / "calibration_v11.json"
    cal_path.write_text(json.dumps(cal, indent=2))
    (OUT_ROOT / "grid_2025.json").write_text(json.dumps({
        "baseline_2025": {str(l): base[l] for l in LEADS},
        "top_10": sorted(rows_eval, key=lambda r: (r["strict_ok"], r["soft_ok"], r["obj"]), reverse=True)[:10],
    }, indent=2))

    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "QPFDistNet-v1.1",
        "parent_p3b_selection_sha256": P3B_SEL_SHA,
        "files": {fn: _sha(OUT_ROOT / fn) for fn in ("qpf-1.pt", "qpf-2.pt", "calibration_v11.json")},
        "source_sha256": {
            "qpf_dist.py": _sha(Path(__file__).with_name("qpf_dist.py")),
            "calibrate_qpf_v11.py": _sha(Path(__file__)),
        },
        "calibration": cal,
        "chronology": "weights=2025 hydro disjoint blocks, gate_cal=2025 COOP (end<2026-01-01), test=2026 COOP+test_hydro (untouched)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN p3b_qpf_v11 selection.json SHA-256: %s", _sha(sel_path))
    # Delete 2025 trace cache after freezing to keep Mac tidy.
    shutil.rmtree(cache_2025, ignore_errors=True)
    return sel_path


def _verify_hourly_2026(soft_lo: float, soft_hi: float, scale: float) -> dict:
    device = training_device()
    models = [load_checkpoint(OUT_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]
    rows = np.load(HYDRO_TEST_2026, mmap_mode="r")
    out = {}
    for gname, lo, hi in LEAD_GROUPS:
        gm = np.flatnonzero((rows["lead"] >= lo) & (rows["lead"] <= hi))
        if not len(gm):
            continue
        p_exc_l, c_rate_l = [], []
        with torch.inference_mode():
            for i in range(0, len(gm), 32768):
                sl = slice(i, min(i + 32768, len(gm)))
                sub = rows[gm[sl]]
                xb = torch.from_numpy(sub["x"].astype(np.float32)).to(device)
                pb = torch.from_numpy(sub["prior"].astype(np.float32)).to(device)
                pa = ra = None
                for m in models:
                    lg, rt = m(xb, pb)
                    p_b = lg.softmax(dim=-1)[:, 1:].flip(-1).cumsum(-1).flip(-1)
                    pa = p_b if pa is None else pa + p_b
                    ra = rt if ra is None else ra + rt
                p_exc_l.append((pa / len(models)).cpu().numpy())
                c_rate_l.append((ra / len(models)).cpu().numpy())
        pe = np.concatenate(p_exc_l)
        cr = np.concatenate(c_rate_l)
        sub_all = rows[gm]
        amt = sub_all["y"][:, 4].astype(np.float32)
        p_old = (sub_all["prior"][:, 0].astype(np.float32) * sub_all["prior"][:, 4].astype(np.float32)).clip(0.0, 8.0)
        ok = np.isfinite(amt) & np.isfinite(p_old)
        ao, po = amt[ok], p_old[ok]
        pn = reconstruct_amount_v2(pe[ok], cr[ok], soft_lo=soft_lo, soft_hi=soft_hi, scale_factor=scale)
        ev = {
            f"{t:.2f}in": {
                "v11": _binary_metrics(pn, ao, t),
                "prior": _binary_metrics(po, ao, t),
            }
            for t in (0.01, 0.10, 0.20, 0.50)
        }
        out[gname] = {
            "pairs": int(ok.sum()),
            "mae_prior": round(float(np.abs(po - ao).mean()), 5),
            "mae_v11": round(float(np.abs(pn - ao).mean()), 5),
            "thresholds": ev,
        }
        LOG.info(
            "2026 hourly F%s (n=%d): MAE %.5f->%.5f | 0.01\" CSI %.3f->%.3f (b %.2f->%.2f) | 0.10\" CSI %.4f->%.4f",
            gname, ok.sum(), out[gname]["mae_prior"], out[gname]["mae_v11"],
            ev["0.01in"]["prior"]["csi"], ev["0.01in"]["v11"]["csi"],
            ev["0.01in"]["prior"]["bias"], ev["0.01in"]["v11"]["bias"],
            ev["0.10in"]["prior"]["csi"], ev["0.10in"]["v11"]["csi"],
        )
    return out


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen artifact changed: {fn}")
    cal = json.loads((OUT_ROOT / "calibration_v11.json").read_text())
    lo, hi, sc = float(cal["soft_lo"]), float(cal["soft_hi"]), float(cal["scale_factor"])

    cache_2026 = OUT_ROOT / "cache_2026"
    traces = _extract_traces("2026-01-04", "2026-12-20", cache_2026, "2026-test")
    _, liq_new, s10_new, kuch_new = _eval_params_on_traces(traces, lo, hi, sc)

    scores_24h = {}
    for lead in LEADS:
        sub = traces[traces["lead"] == lead]
        weeks = (sub["end"].astype(np.int64)) // 168
        w = sub["water"].astype(np.float64)
        s = sub["snow"].astype(np.float64)
        ok = np.isfinite(s)
        vl = sub["v2a_liq"].astype(np.float64)
        vs10 = sub["v2a_10to1"].astype(np.float64)
        vk = sub["v2a_kuchera"].astype(np.float64)
        nl = liq_new[lead].astype(np.float64)
        ns10 = s10_new[lead].astype(np.float64)
        nk = kuch_new[lead].astype(np.float64)

        scores_24h[str(lead)] = {
            "liquid_count": int(len(w)),
            "snow_count": int(ok.sum()),
            "weeks": int(len(np.unique(weeks))),
            "liquid": {
                "v2a_live": {
                    "mae_in": round(float(np.abs(vl - w).mean()), 5),
                    "mean_error_in": round(float((vl - w).mean()), 5),
                    "events": {f"{t:.2f}": _binary_metrics(vl, w, t) for t in (0.01, 0.25, 0.50, 1.00)},
                },
                "qpf_v11": {
                    "mae_in": round(float(np.abs(nl - w).mean()), 5),
                    "mean_error_in": round(float((nl - w).mean()), 5),
                    "events": {f"{t:.2f}": _binary_metrics(nl, w, t) for t in (0.01, 0.25, 0.50, 1.00)},
                },
            },
            "liquid_ci95": _bootstrap_diffs(weeks, nl, vl, w, (0.50, 1.00)),
            "snow": {
                "v2a_live_10to1": {
                    "mae_in": round(float(np.abs(vs10[ok] - s[ok]).mean()), 5),
                    "mean_error_in": round(float((vs10[ok] - s[ok]).mean()), 5),
                    "events": {f"{t:.1f}": _binary_metrics(vs10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)},
                },
                "qpf_v11_10to1": {
                    "mae_in": round(float(np.abs(ns10[ok] - s[ok]).mean()), 5),
                    "mean_error_in": round(float((ns10[ok] - s[ok]).mean()), 5),
                    "events": {f"{t:.1f}": _binary_metrics(ns10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)},
                },
                "v2a_live_kuchera": {
                    "mae_in": round(float(np.abs(vk[ok] - s[ok]).mean()), 5),
                    "mean_error_in": round(float((vk[ok] - s[ok]).mean()), 5),
                    "events": {f"{t:.1f}": _binary_metrics(vk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)},
                },
                "qpf_v11_kuchera": {
                    "mae_in": round(float(np.abs(nk[ok] - s[ok]).mean()), 5),
                    "mean_error_in": round(float((nk[ok] - s[ok]).mean()), 5),
                    "events": {f"{t:.1f}": _binary_metrics(nk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)},
                },
            },
            "snow_ci95_kuchera": _bootstrap_diffs(weeks[ok], nk[ok], vk[ok], s[ok], (1.0, 3.0)),
        }
        ld = scores_24h[str(lead)]
        LOG.info(
            "2026 F%02d LIQ MAE %.5f->%.5f | 0.01\" b %.2f->%.2f | 0.50\" CSI %.4f->%.4f | 1.00\" CSI %.4f->%.4f",
            lead, ld["liquid"]["v2a_live"]["mae_in"], ld["liquid"]["qpf_v11"]["mae_in"],
            ld["liquid"]["v2a_live"]["events"]["0.01"]["bias"], ld["liquid"]["qpf_v11"]["events"]["0.01"]["bias"],
            ld["liquid"]["v2a_live"]["events"]["0.50"]["csi"], ld["liquid"]["qpf_v11"]["events"]["0.50"]["csi"],
            ld["liquid"]["v2a_live"]["events"]["1.00"]["csi"], ld["liquid"]["qpf_v11"]["events"]["1.00"]["csi"],
        )
        LOG.info(
            "2026 F%02d SNW Kuchera MAE %.5f->%.5f | 0.1\" %d->%d | 1.0\" %d->%d (CSI %.4f->%.4f) | 3.0\" %d->%d (CSI %.4f->%.4f) | 6.0\" %d->%d",
            lead, ld["snow"]["v2a_live_kuchera"]["mae_in"], ld["snow"]["qpf_v11_kuchera"]["mae_in"],
            ld["snow"]["v2a_live_kuchera"]["events"]["0.1"]["hits"], ld["snow"]["qpf_v11_kuchera"]["events"]["0.1"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"], ld["snow"]["qpf_v11_kuchera"]["events"]["1.0"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"], ld["snow"]["qpf_v11_kuchera"]["events"]["1.0"]["csi"],
            ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["hits"], ld["snow"]["qpf_v11_kuchera"]["events"]["3.0"]["hits"],
            ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"], ld["snow"]["qpf_v11_kuchera"]["events"]["3.0"]["csi"],
            ld["snow"]["v2a_live_kuchera"]["events"]["6.0"]["hits"], ld["snow"]["qpf_v11_kuchera"]["events"]["6.0"]["hits"],
        )

    hourly = _verify_hourly_2026(lo, hi, sc)

    # Strict promotion gate checks.
    mean_h_old = sum(scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    mean_h_new = sum(scores_24h[str(l)]["snow"]["qpf_v11_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
    checks = {
        "hourly_mae_strictly_lower_all_groups": all(
            hourly[g]["mae_v11"] < hourly[g]["mae_prior"] for g in hourly
        ),
        "liq_24h_050_csi_higher_all_leads": all(
            scores_24h[str(l)]["liquid"]["qpf_v11"]["events"]["0.50"]["csi"]
            > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.50"]["csi"]
            for l in LEADS
        ),
        "liq_24h_100_csi_higher_all_leads": all(
            scores_24h[str(l)]["liquid"]["qpf_v11"]["events"]["1.00"]["csi"]
            > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["1.00"]["csi"]
            for l in LEADS
        ),
        "liq_24h_mae_le_v2a_all_leads": all(
            scores_24h[str(l)]["liquid"]["qpf_v11"]["mae_in"]
            <= scores_24h[str(l)]["liquid"]["v2a_live"]["mae_in"]
            for l in LEADS
        ),
        "liq_24h_001_bias_lower_than_v2a": all(
            scores_24h[str(l)]["liquid"]["qpf_v11"]["events"]["0.01"]["bias"]
            < scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.01"]["bias"]
            for l in LEADS
        ),
        "kuchera_1in_mean_hits_ge_v2a": mean_h_new >= mean_h_old,
        "kuchera_1in_no_lead_drop_gt_2pct_or_005_csi": all(
            scores_24h[str(l)]["snow"]["qpf_v11_kuchera"]["events"]["1.0"]["hits"]
            >= 0.98 * scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"]
            and scores_24h[str(l)]["snow"]["qpf_v11_kuchera"]["events"]["1.0"]["csi"]
            >= scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"] - 0.005
            for l in LEADS
        ),
        "kuchera_3in_csi_higher_all_leads": all(
            scores_24h[str(l)]["snow"]["qpf_v11_kuchera"]["events"]["3.0"]["csi"]
            > scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"]
            for l in LEADS
        ),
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
    ap.add_argument("cmd", choices=("tune-freeze", "verify"))
    cmd = ap.parse_args().cmd
    if cmd == "tune-freeze":
        tune_and_freeze()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
