"""StormEnsemble-v2.2: fixes 2025 dev variant selector to prefer gate_passed=True before obj.

In v2.1, the 2025 dev comparison showed:
  - pure    : obj=+0.68770, gate=False
  - tracked : obj=+0.68643, gate=True
v2.1 broke the 0.00127 tie by obj alone instead of (gate_passed, obj).
This module keeps the exact same 2025 dev probability blend and cutoffs,
fixes the 2025 selector key to (gate["passed"], obj), freezes selection.json
strictly from 2025 dev, and audits all 4,084 2026 cases.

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
from .storm_ensemble_v2 import BANDS, _apply_blend, _cohort_obj, _score_cohort
from .storm_ensemble_v21 import UNET_DIR, _tune_dev_params_v21
from .storm_model import LEVELS, read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import load_checkpoint
from .storm_unet_track import AUDIT_BASE, _index_cases, _load_audit_cohort, _precompute_from_store
from .train_storm_unet import TRACK_DIR, TileStore, build_split

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p1_storm_ensemble_v22"
CACHE_DIR = OUT_ROOT / "tiles"


def _ensure_caches() -> None:
    import pipeline.plains.train_storm_unet as tsu

    orig = tsu.CACHE_DIR
    tsu.CACHE_DIR = CACHE_DIR
    try:
        build_split("development", [1, 2, 3, 4])
        build_split("check", [1, 2, 3, 4, 5, 6])
    finally:
        tsu.CACHE_DIR = orig


def run() -> Path:
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _ensure_caches()

    device = training_device()
    unet_models = [load_checkpoint(UNET_DIR / f"network-{i}.pt", device)[0] for i in (1, 2)]
    unet_cuts = np.load(UNET_DIR / "cutoffs.npy", allow_pickle=False)
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])

    dev = TileStore(CACHE_DIR / "development")
    assert int(dev.day.max()) < 20260101
    dev_cases = _index_cases(SPATIAL_BASE / "development", (1, 2, 3, 4))
    dev_items = _precompute_from_store(dev, dev_cases, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    weights, cutoffs = _tune_dev_params_v21(dev_items)

    best_track = False
    best_key = (False, -1e9)
    dev_compare = {}
    for use_tr in (False, True):
        scored_items = _apply_blend(dev_items, weights, cutoffs, use_tr, r12_track)
        gr, gate = _score_cohort(scored_items)
        obj = _cohort_obj(gr)
        key = (bool(gate["passed"]), obj)
        dev_compare["tracked" if use_tr else "pure"] = {"obj": round(obj, 5), "gate": gate}
        LOG.info("2025 dev v2.2 variant=%s obj=%+.5f gate=%s", "tracked" if use_tr else "pure", obj, gate["passed"])
        if key > best_key:
            best_key = key
            best_track = use_tr

    params = {
        "model": "StormEnsemble-v2.2-F4-12",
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
        "model": "StormEnsemble-v2.2-F4-12",
        "files": {
            "ensemble_params.json": sha(params_path),
            "network-1.pt": sha(UNET_DIR / "network-1.pt"),
            "network-2.pt": sha(UNET_DIR / "network-2.pt"),
        },
        "source_sha256": {
            "storm_ensemble_v22.py": sha(Path(__file__)),
        },
        "chronology": "comp-refl tight-bias [0.85,1.12], selector=(gate_passed, obj) frozen on 2025 dev; audited on 4,084 2026 cases",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN StormEnsemble-v2.2 selection.json SHA-256: %s (use_track=%s)", sha(sel_path), best_track)

    with np.load(CONTEXT, allow_pickle=False) as ctx:
        ctx_xyz = ctx["xyz"].astype(np.float32)

    chk = TileStore(CACHE_DIR / "check")
    check_cases = _index_cases(SPATIAL_BASE / "check", (1, 2, 3, 4, 5, 6))
    items_check = _precompute_from_store(chk, check_cases, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
    items_v2a = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2a", ctx_xyz, unet_models, unet_cuts, r12_models, r12_cuts, r12_track, device)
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
