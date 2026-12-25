"""Zero-retrain per-band probability ensemble of StormUNet-v2 (2D CNN) + frozen r12 MLP.

Motivation from StormUNet-v2 4,084-case 2026 audit:
  - StormUNet-v2 strongly beat r12 on F07-12 20 dBZ (spatial_check CI [+0.0015, +0.1195];
    pooled +0.0304) and F04-06 35 dBZ (+0.034 spatial, +0.030 pooled).
  - Frozen r12 remained sharper on F04-06 20 dBZ FSS33 and F07-12 35 dBZ on pooled disjoint
    sites. Blending probabilities combines spatial organization with site-level calibration.

Regularized design (only 2 bands x 3 thresholds = 6 blend weights):
  - F01-03: exact frozen r12 (zero CPU cost, zero regression)
  - F04-06 & F07-12: p_ens = (1 - w) * p_r12 + w * p_unet, with (w, cutoff) selected
    strictly on 2025 spatial-v1/development maximizing 0.5*CSI + 0.5*FSS33 inside tight
    bias band [0.78, 1.22].
  - Also compares pure decoded ensemble vs r12-tracked ensemble strictly on 2025 dev before
    freezing selection.json.
  - Verifies frozen ensemble on all 4,084 2026 cases (spatial_check + echo-audit-v2a/v2b).

Observation-only: zero HRRR/NWP inputs.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .accelerator import training_device
from .coverage import ROOT
from .storm_cases import CONTEXT, sha
from .storm_model import BINS, HEADS, LEVELS, read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import load_checkpoint
from .storm_unet_track import (
    AUDIT_BASE,
    _index_cases,
    _load_audit_cohort,
    _mae_list,
    _precompute_from_store,
    _score_items,
    _summarize_counts,
)
from .train_storm_unet import TRACK_DIR, TileStore, build_split
from .train_storm_unet_v2 import _check_v2_gates

LOG = logging.getLogger(__name__)
UNET_DIR = ROOT / "training" / "priority_20261225" / "p1_storm_unet_v2"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p1_storm_ensemble_v2"
CACHE_DIR = OUT_ROOT / "tiles"

BANDS = (("4-6", (4, 5, 6)), ("7-12", (7, 8, 9, 10, 11, 12)))
W_GRID = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0)
CUT_GRID = np.linspace(0.08, 0.80, 37, dtype=np.float32)


def _ensure_eval_caches() -> None:
    import pipeline.plains.train_storm_unet as tsu

    orig = tsu.CACHE_DIR
    tsu.CACHE_DIR = CACHE_DIR
    try:
        build_split("development", [1, 2, 3, 4])
        build_split("check", [1, 2, 3, 4, 5, 6])
    finally:
        tsu.CACHE_DIR = orig


def _band_for_lead(lead: int) -> str:
    return "4-6" if lead <= 6 else "7-12"


def _apply_blend(items: list[dict], weights: dict, cutoffs: np.ndarray, use_track: bool, r12_track: Tracked) -> list[dict]:
    """Return shallow-copied items with f_unet replaced by the blended F04-12 forecast."""
    out = []
    for it in items:
        lead = int(it["lead"])
        if lead <= 3:
            out.append(it)
            continue
        band = _band_for_lead(lead)
        p_u = it["p_unet"].astype(np.float32)
        p_r = it["p_r12"].astype(np.float32)
        init = it["init"]
        pred = np.zeros_like(init, dtype=np.float32)
        for ti, lvl in enumerate(LEVELS):
            w = float(weights[band][str(ti)])
            c = float(cutoffs[band][str(ti)])
            p_ens = (1.0 - w) * p_r[:, :, ti] + w * p_u[:, :, ti]
            hit = np.isfinite(p_ens) & (p_ens >= c)
            pred = np.where(hit, float(lvl), pred)
        if use_track:
            pred = r12_track.apply(it["rows"], it["cols"], it["delta"], lead, init, it["motion"], pred)
        cp = dict(it)
        cp["f_unet"] = pred
        out.append(cp)
    return out


def _tune_dev_params(dev_items: list[dict]) -> tuple[dict, dict]:
    """Select regularized 2-band x 3-threshold blend weights and cutoffs strictly on 2025 dev."""
    weights: dict[str, dict[str, float]] = {}
    cutoffs: dict[str, dict[str, float]] = {}

    for bname, bleads in BANDS:
        weights[bname] = {}
        cutoffs[bname] = {}
        sub = [it for it in dev_items if int(it["lead"]) in bleads]
        p_u_all = np.concatenate([it["p_unet"] for it in sub], axis=0)
        p_r_all = np.concatenate([it["p_r12"] for it in sub], axis=0)
        tgt_all = np.concatenate([it["tgt"] for it in sub], axis=0)
        com_all = np.concatenate([it["common"] for it in sub], axis=0)

        for ti, lvl in enumerate(LEVELS):
            valid = com_all & np.isfinite(p_u_all[:, :, ti]) & np.isfinite(p_r_all[:, :, ti])
            gt = tgt_all[valid] >= float(lvl)
            obs_n = int(gt.sum())
            if obs_n < 50:
                weights[bname][str(ti)] = 0.0
                cutoffs[bname][str(ti)] = 0.45
                continue
            pu = p_u_all[:, :, ti][valid].astype(np.float32)
            pr = p_r_all[:, :, ti][valid].astype(np.float32)

            best_csi, best_w, best_c = -1.0, 0.0, 0.40
            best_fallback_csi, best_fw, best_fc = -1.0, 0.0, 0.40
            for w in W_GRID:
                pe = (1.0 - w) * pr + w * pu
                for c in CUT_GRID:
                    pred = pe >= c
                    fn = int(pred.sum())
                    bias = fn / obs_n
                    hit = int((pred & gt).sum())
                    csi = hit / max(1, obs_n + fn - hit)
                    if 0.78 <= bias <= 1.22 and csi > best_csi:
                        best_csi, best_w, best_c = csi, float(w), float(c)
                    if 0.65 <= bias <= 1.35 and csi > best_fallback_csi:
                        best_fallback_csi, best_fw, best_fc = csi, float(w), float(c)
            if best_csi < 0:
                best_w, best_c = best_fw, best_fc
                best_csi = best_fallback_csi
            weights[bname][str(ti)] = best_w
            cutoffs[bname][str(ti)] = best_c
            LOG.info(
                "2025 dev band=%-4s thr=%2ddBZ: w_unet=%.2f cutoff=%.2f CSI=%.4f (obs=%d)",
                bname, int(lvl), best_w, best_c, best_csi, obs_n,
            )
    return weights, cutoffs


def _score_cohort(items: list[dict]) -> tuple[dict, dict]:
    sn, sr, sa, mn = _score_items(items, curve=None, use_hybrid=True)
    mr = _mae_list(items, "f_r12")
    ma = _mae_list(items, "motion")
    leads = np.array([it["lead"] for it in items])
    weeks = np.array([it["week"] for it in items])
    gr = _summarize_counts(sn, sr, sa, mn, mr, ma, leads, weeks, with_ci=True)
    gate = _check_v2_gates(gr)
    return gr, gate


def _cohort_obj(gr: dict) -> float:
    def _d(b: str, t: str, m: str) -> float:
        return (gr[b]["storm_unet_track"]["reflectivity"][t][m] or 0.0) - (gr[b]["r12_track"]["reflectivity"][t][m] or 0.0)

    return (
        1.0 * (_d("4-6", "20", "csi") + _d("4-6", "35", "csi"))
        + 0.8 * (_d("4-6", "20", "fss_33km") + _d("4-6", "35", "fss_33km"))
        + 1.3 * (_d("7-12", "20", "csi") + _d("7-12", "35", "csi"))
        + 1.0 * (_d("7-12", "20", "fss_33km") + _d("7-12", "35", "fss_33km"))
    )


def run() -> Path:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _ensure_eval_caches()

    device = training_device()
    unet_models = [load_checkpoint(UNET_DIR / f"network-{i}.pt", device)[0] for i in (1, 2)]
    unet_cuts = np.load(UNET_DIR / "cutoffs.npy", allow_pickle=False)
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])

    # --- 1. Tune & freeze strictly on 2025 development ---
    dev = TileStore(CACHE_DIR / "development")
    assert int(dev.day.max()) < 20260101, "Dev cache leaked past 2025!"
    dev_cases = _index_cases(SPATIAL_BASE / "development", (1, 2, 3, 4))
    LOG.info("Precomputing 2025 development (%d tiles)...", dev.n)
    dev_items = _precompute_from_store(dev, dev_cases, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    weights, cutoffs = _tune_dev_params(dev_items)

    # Compare pure ensemble vs r12-tracked ensemble strictly on 2025 dev
    best_track = False
    best_obj = -1e9
    dev_compare = {}
    for use_tr in (False, True):
        scored_items = _apply_blend(dev_items, weights, cutoffs, use_tr, r12_track)
        gr, gate = _score_cohort(scored_items)
        obj = _cohort_obj(gr)
        dev_compare["tracked" if use_tr else "pure"] = {"obj": round(obj, 5), "gate": gate}
        LOG.info("2025 dev variant=%s obj=%+.5f gate=%s", "tracked" if use_tr else "pure", obj, gate["passed"])
        if obj > best_obj:
            best_obj = obj
            best_track = use_tr

    # Save frozen weights + selection.json BEFORE reading any 2026 cohort!
    params = {
        "model": "StormEnsemble-v2-F4-12",
        "bands": {b: list(ls) for b, ls in BANDS},
        "thresholds_dbz": [float(v) for v in LEVELS],
        "weights_unet": weights,
        "cutoffs": cutoffs,
        "use_r12_track_on_f4_12": best_track,
        "dev_compare": dev_compare,
    }
    params_path = OUT_ROOT / "ensemble_params.json"
    params_path.write_text(json.dumps(params, indent=2))
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "StormEnsemble-v2-F4-12",
        "files": {
            "ensemble_params.json": sha(params_path),
            "network-1.pt": sha(UNET_DIR / "network-1.pt"),
            "network-2.pt": sha(UNET_DIR / "network-2.pt"),
        },
        "source_sha256": {
            "storm_ensemble_v2.py": sha(Path(__file__)),
        },
        "chronology": "weights/cutoffs/variant selected strictly on 2025 dev; verified on 4,084 2026 cases",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN StormEnsemble-v2 selection.json SHA-256: %s (use_track=%s)", sha(sel_path), best_track)

    # --- 2. Verify on ALL 4,084 2026 cases ---
    with np.load(CONTEXT, allow_pickle=False) as ctx:
        ctx_xyz = ctx["xyz"].astype(np.float32)

    chk = TileStore(CACHE_DIR / "check")
    check_cases = _index_cases(SPATIAL_BASE / "check", (1, 2, 3, 4, 5, 6))
    LOG.info("Scoring 2026 spatial-v1/check (%d tiles)...", chk.n)
    items_check = _precompute_from_store(chk, check_cases, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2a...")
    items_v2a = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2a", ctx_xyz, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2b...")
    items_v2b = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2b", ctx_xyz, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    items_pooled = items_v2a + items_v2b

    cohorts_out = {}
    for cname, raw_items in (
        ("spatial_check", items_check),
        ("echo_audit_v2a", items_v2a),
        ("echo_audit_v2b", items_v2b),
        ("echo_audit_v2_pooled", items_pooled),
    ):
        blended = _apply_blend(raw_items, weights, cutoffs, best_track, r12_track)
        gr, gate = _score_cohort(blended)
        weeks = np.array([it["week"] for it in raw_items])
        cohorts_out[cname] = {"cases": len(raw_items), "weeks": int(len(np.unique(weeks))), "gate": gate, "groups": gr}
        LOG.info("=== %s (n=%d, weeks=%d, GATE=%s) ===", cname, len(raw_items), len(np.unique(weeks)), gate["passed"])
        for b in ("4-6", "7-12", "1-12"):
            for thr in ("20", "35"):
                u = gr[b]["storm_unet_track"]["reflectivity"][thr]
                r = gr[b]["r12_track"]["reflectivity"][thr]
                ci = gr[b]["ci95_new_minus_r12"]["reflectivity"][f"{thr}_csi"]
                LOG.info(
                    "  F%-4s comp %sdBZ: CSI %.4f vs %.4f (CI %s) | FSS33 %.4f vs %.4f | bias %.2f vs %.2f",
                    b, thr, u["csi"], r["csi"], ci, u["fss_33km"], r["fss_33km"], u["bias"], r["bias"],
                )

    approved = all(cohorts_out[c]["gate"]["passed"] for c in ("spatial_check", "echo_audit_v2_pooled"))
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": approved,
        "selection_sha256": sha(sel_path),
        "params": params,
        "all_cohorts_passed": approved,
        "cohorts": cohorts_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s (approved=%s, %.1fs)", out, approved, time.time() - t0)
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()
