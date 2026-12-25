"""Layer bounded-advection-v2 tracking onto frozen StormUNet-v1 & audit on 2026.

Strict chronological & spatial protocol:
  - Frozen inputs : p1_storm_unet/{network-1.pt, network-2.pt, cutoffs.npy}
  - Tune & freeze : 2025 spatial-v1/development ONLY -> p1_storm_unet_track/selection.json
  - Verify (2026) : independent head-to-head vs frozen r12 (fart-echo-12-track-v1)
                    and advection-only on:
                      1) spatial-v1/check (site-1..6, 1,742 cases)
                      2) echo-audit-v2a (disjoint 2026 cohort A, site-1..4)
                      3) echo-audit-v2b (disjoint 2026 cohort B, site-1..4)
                      4) pooled echo-audit-v2 (v2a + v2b)

Zero retraining; zero 2026 tuning; zero HRRR/NWP inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import echo_metrics
from .accelerator import training_device
from .coverage import ROOT
from .echo_satellite import MISSING as _ABI_MISS
from .sensors import PAD
from .storm_cases import CONTEXT, align, sha
from .storm_features import ECHO_KEYS, STORM_LEADS, atmosphere, projection
from .storm_model import BINS, HEADS, forecast as mlp_forecast
from .storm_model import probabilities as mlp_probs
from .storm_model import read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import (
    ENV_KEEP,
    TILE,
    assemble_tile,
    center_tile_coords,
    decode_tile,
    load_checkpoint,
    probs_from_logits,
    time_features,
)
from .track_scores import DECAYS
from .train_storm_unet import (
    CACHE_DIR,
    OUT_ROOT as P1_ROOT,
    TRACK_DIR,
    TileStore,
    _bootstrap_diff,
    _predict_store,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p1_storm_unet_track"
AUDIT_BASE = ROOT / "storm_growth"
EXPECTED_P1_SELECTION_SHA256 = "7aae880fa5351fb9aa5c93510fa7cd2bccd4ca41c9935ca7e2ab4873fac10a6a"

# Candidate decay schedules: all 5 proven track_scores.DECAYS plus two
# early-anchor handoff curves that keep F01-03 sharp and hand F04-12 to StormUNet.
FAST_HANDOFF = (0.88, 0.72, 0.56, 0.40, 0.25, 0.14, 0.08, 0.05, 0.03, 0.02, 0.01, 0.00)
STRONG_HANDOFF = (0.94, 0.84, 0.72, 0.54, 0.36, 0.22, 0.13, 0.08, 0.05, 0.03, 0.02, 0.01)
ALL_DECAYS = (*DECAYS, FAST_HANDOFF, STRONG_HANDOFF)


def _candidates() -> dict[str, Tracked | None]:
    trials: dict[str, Tracked | None] = {"untracked": None}
    for i, mean in enumerate(ALL_DECAYS):
        fine = tuple(
            float(min(1.0, max(w + 1.0e-4, w + (1.0 - w) * 0.88 * np.exp(-k / 11.0))))
            for k, w in enumerate(mean)
        )
        for growth in (0.65, 1.0):
            label = f"decay-{i + 1}-growth-{growth}"
            trials[label] = Tracked(mean, fine, growth)
    return trials


def _verify_frozen_p1() -> dict:
    sel_path = P1_ROOT / "selection.json"
    actual = sha(sel_path)
    if actual != EXPECTED_P1_SELECTION_SHA256:
        raise ValueError(f"p1_storm_unet selection.json SHA mismatch: {actual}")
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if sha(P1_ROOT / fn) != exp:
            raise ValueError(f"Frozen p1 file changed: {fn}")
    return receipt


def _index_cases(split_dir: Path, ranks: tuple[int, ...]) -> dict[tuple[int, str], Path]:
    out: dict[tuple[int, str], Path] = {}
    for rank in ranks:
        cdir = split_dir / f"site-{rank}" / "cases-2"
        if not cdir.is_dir():
            continue
        for cp in cdir.glob("*.npz"):
            with np.load(cp, allow_pickle=False) as z:
                out[(int(z["day"]), str(z["site"]))] = cp
    return out


def _score_items(items: list[dict], curve: Tracked | None, use_hybrid: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score list of precomputed per-case records with a candidate tracking curve."""
    st_new, st_r12, st_adv = [], [], []
    mae_new = []
    for it in items:
        lead = it["lead"]
        if use_hybrid and lead <= 3:
            f_new = it["f_r12"]
            p_new = it["p_r12"]
        else:
            f_new = it["f_unet"]
            if curve is not None:
                f_new = curve.apply(it["rows"], it["cols"], it["delta"], lead, it["init"], it["motion"], f_new)
            p_new = it["p_unet"]
        common = it["common"] & np.isfinite(f_new)
        yt = np.where(common, it["tgt"], np.nan)
        fn = np.where(common, f_new, np.nan)
        st_new.append(echo_metrics.counts(it["rows"], it["cols"], yt, fn, p_new))
        st_r12.append(echo_metrics.counts(it["rows"], it["cols"], yt, np.where(common, it["f_r12"], np.nan), it["p_r12"]))
        st_adv.append(echo_metrics.counts(it["rows"], it["cols"], yt, np.where(common, it["motion"], np.nan)))
        row_m = []
        for k in range(3):
            mk = common[:, k]
            if mk.any():
                gt_c = np.maximum(it["tgt"][mk, k], 0.0)
                row_m.append([float(np.abs(np.maximum(f_new[mk, k], 0.0) - gt_c).sum()), int(mk.sum())])
            else:
                row_m.append([0.0, 0])
        mae_new.append(row_m)
    return np.stack(st_new), np.stack(st_r12), np.stack(st_adv), np.array(mae_new)


def _summarize_counts(sn: np.ndarray, sr: np.ndarray, sa: np.ndarray, mn: np.ndarray, mr: np.ndarray, ma: np.ndarray, leads: np.ndarray, weeks: np.ndarray, with_ci: bool = False) -> dict:
    def _mae(m: np.ndarray, mask: np.ndarray) -> dict:
        s = m[mask].sum(0)
        return {ECHO_KEYS[k]: round(float(s[k, 0] / max(1.0, s[k, 1])), 4) for k in range(3)}

    groups = {}
    for gname, (lo, hi) in echo_metrics.HOURS.items():
        gm = (leads >= lo) & (leads <= hi)
        if not gm.any():
            continue
        entry: dict = {
            "cases": int(gm.sum()),
            "storm_unet_track": echo_metrics.summarize(sn[gm].sum(0)),
            "r12_track": echo_metrics.summarize(sr[gm].sum(0)),
            "advection": echo_metrics.summarize(sa[gm].sum(0)),
            "mae_dbz": {
                "storm_unet_track": _mae(mn, gm),
                "r12_track": _mae(mr, gm),
                "advection": _mae(ma, gm),
            },
        }
        if with_ci:
            entry["ci95_new_minus_r12"] = {
                ECHO_KEYS[hk]: {
                    "20_csi": _bootstrap_diff(sn[gm], sr[gm], weeks[gm], "csi", hk, 1),
                    "20_fss": _bootstrap_diff(sn[gm], sr[gm], weeks[gm], "fss", hk, 1),
                    "35_csi": _bootstrap_diff(sn[gm], sr[gm], weeks[gm], "csi", hk, 2),
                    "35_fss": _bootstrap_diff(sn[gm], sr[gm], weeks[gm], "fss", hk, 2),
                }
                for hk in range(3)
            }
        groups[gname] = entry
    return groups


def _precompute_from_store(
    store: TileStore,
    cases_map: dict[tuple[int, str], Path],
    unet_models: list,
    cutoffs: np.ndarray,
    r12_models: list,
    r12_cuts: np.ndarray,
    r12_track: Tracked,
    device: torch.device,
) -> list[dict]:
    unet_probs = _predict_store(unet_models, store, device)
    items: list[dict] = []
    for idx in range(store.n):
        day, site, lead, issue = int(store.day[idx]), store.site[idx], int(store.lead[idx]), int(store.issue[idx])
        r0, c0 = int(store.r0[idx]), int(store.c0[idx])
        cp = cases_map.get((day, site))
        if cp is None:
            continue
        with np.load(cp, allow_pickle=False) as cz:
            if int(cz["lead"]) != lead:
                continue
            rows = cz["rows"].astype(np.int32)
            cols = cz["cols"].astype(np.int32)
            feat = cz["features"].astype(np.float32)
            init = cz["initial"].astype(np.float32)
            mot = cz["motion"].astype(np.float32)
            tgt = cz["target"].astype(np.float32)
        yy = rows - r0
        xx = cols - c0
        if yy.min() < 0 or xx.min() < 0 or yy.max() >= TILE or xx.max() >= TILE:
            continue
        p_r12 = mlp_probs(r12_models, feat)
        f_r12 = r12_track.apply(rows, cols, feat[:, -8:-6], lead, init, mot, mlp_forecast(p_r12, r12_cuts[lead - 1], init))
        u_ok = np.zeros((HEADS, TILE, TILE), bool)
        u_ok[:, yy, xx] = np.isfinite(init).T
        f_unet = decode_tile(unet_probs[idx].astype(np.float32), cutoffs[lead - 1], u_ok)[:, yy, xx].T
        p_unet = unet_probs[idx, :, :, yy, xx].astype(np.float32)
        if p_unet.shape != (len(rows), HEADS, BINS - 1):
            p_unet = p_unet.transpose(2, 0, 1)
        common = np.isfinite(tgt) & np.isfinite(f_r12) & np.isfinite(f_unet) & np.isfinite(mot)
        if common.sum() < 200:
            continue
        items.append({
            "day": day, "issue": issue, "week": issue // 168, "lead": lead, "site": site,
            "rows": rows, "cols": cols, "delta": feat[:, -8:-6],
            "init": init, "motion": mot, "tgt": tgt, "common": common,
            "f_unet": f_unet, "p_unet": p_unet, "f_r12": f_r12, "p_r12": p_r12,
        })
    return items


def _mae_list(items: list[dict], key: str) -> np.ndarray:
    out = []
    for it in items:
        c = it["common"]
        row = []
        for k in range(3):
            mk = c[:, k]
            if mk.any():
                gt_c = np.maximum(it["tgt"][mk, k], 0.0)
                row.append([float(np.abs(np.maximum(it[key][mk, k], 0.0) - gt_c).sum()), int(mk.sum())])
            else:
                row.append([0.0, 0])
        out.append(row)
    return np.array(out)


def _dev_objective(groups: dict) -> tuple[float, bool]:
    """Select strictly on 2025 dev: strong F04-12 gains while protecting F01-03."""
    def _d(band: str, thr: str, metric: str) -> float:
        a = groups[band]["storm_unet_track"]["reflectivity"][thr][metric] or 0.0
        b = groups[band]["r12_track"]["reflectivity"][thr][metric] or 0.0
        return a - b

    e20_csi = _d("1-3", "20", "csi")
    e35_csi = _d("1-3", "35", "csi")
    e20_fss = _d("1-3", "20", "fss_33km")
    e35_fss = _d("1-3", "35", "fss_33km")
    ok_early = (e20_csi >= -0.015) and (e35_csi >= -0.015) and (e20_fss >= -0.020) and (e35_fss >= -0.020)

    obj = (
        0.5 * (_d("1-3", "20", "csi") + _d("1-3", "35", "csi"))
        + 0.4 * (_d("1-3", "20", "fss_33km") + _d("1-3", "35", "fss_33km"))
        + 1.2 * (_d("4-6", "20", "csi") + _d("4-6", "35", "csi"))
        + 0.8 * (_d("4-6", "20", "fss_33km") + _d("4-6", "35", "fss_33km"))
        + 1.4 * (_d("7-12", "20", "csi") + _d("7-12", "35", "csi"))
        + 1.0 * (_d("7-12", "20", "fss_33km") + _d("7-12", "35", "fss_33km"))
    )
    return float(obj), ok_early


def tune() -> Path:
    _verify_frozen_p1()
    device = training_device()
    unet_models = [load_checkpoint(P1_ROOT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    cutoffs = np.load(P1_ROOT / "cutoffs.npy", allow_pickle=False)
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])

    dv = TileStore(CACHE_DIR / "development")
    assert int(dv.day.max()) < 20260101, "Development split must be strictly pre-2026!"
    cases_map = _index_cases(SPATIAL_BASE / "development", (1, 2, 3, 4))
    LOG.info("Precomputing 2025 dev predictions (%d tiles)...", dv.n)
    items = _precompute_from_store(dv, cases_map, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    leads = np.array([it["lead"] for it in items])
    weeks = np.array([it["week"] for it in items])
    mr = _mae_list(items, "f_r12")
    ma = _mae_list(items, "motion")
    LOG.info("Matched %d 2025 dev cases across %d weeks", len(items), len(np.unique(weeks)))

    results = {}
    for name, curve in _candidates().items():
        sn, sr, sa, mn = _score_items(items, curve, use_hybrid=False)
        gr = _summarize_counts(sn, sr, sa, mn, mr, ma, leads, weeks, with_ci=False)
        obj, ok_early = _dev_objective(gr)
        results[name] = {
            "objective": round(obj, 5),
            "passes_early_dev": ok_early,
            "detail": curve.record() if curve is not None else None,
            "summary": {
                b: {
                    thr: {
                        "csi_new": round(gr[b]["storm_unet_track"]["reflectivity"][thr]["csi"] or 0.0, 4),
                        "csi_r12": round(gr[b]["r12_track"]["reflectivity"][thr]["csi"] or 0.0, 4),
                        "fss_new": round(gr[b]["storm_unet_track"]["reflectivity"][thr]["fss_33km"] or 0.0, 4),
                        "fss_r12": round(gr[b]["r12_track"]["reflectivity"][thr]["fss_33km"] or 0.0, 4),
                        "bias_new": round(gr[b]["storm_unet_track"]["reflectivity"][thr]["bias"] or 0.0, 3),
                    }
                    for thr in ("20", "35")
                }
                for b in ("1-3", "4-6", "7-12", "1-12")
            },
        }
        LOG.info(
            "dev %-22s obj=%+.4f early_ok=%-5s | F1-3 20/35=%.3f/%.3f (r12 %.3f/%.3f) | F4-6 20/35=%.3f/%.3f | F7-12 20/35=%.3f/%.3f",
            name, obj, ok_early,
            results[name]["summary"]["1-3"]["20"]["csi_new"], results[name]["summary"]["1-3"]["35"]["csi_new"],
            results[name]["summary"]["1-3"]["20"]["csi_r12"], results[name]["summary"]["1-3"]["35"]["csi_r12"],
            results[name]["summary"]["4-6"]["20"]["csi_new"], results[name]["summary"]["4-6"]["35"]["csi_new"],
            results[name]["summary"]["7-12"]["20"]["csi_new"], results[name]["summary"]["7-12"]["35"]["csi_new"],
        )

    # Also log reference hybrid (r12 F01-03 + best untracked/tracked StormUNet F04-12) for transparency.
    eligible = [k for k, v in results.items() if v["passes_early_dev"] and k != "untracked"]
    best_pure = max(eligible, key=lambda k: results[k]["objective"]) if eligible else max(
        (k for k in results if k != "untracked"), key=lambda k: results[k]["objective"]
    )
    sn_h, sr_h, sa_h, mn_h = _score_items(items, _candidates()[best_pure], use_hybrid=True)
    gr_h = _summarize_counts(sn_h, sr_h, sa_h, mn_h, mr, ma, leads, weeks, with_ci=False)
    obj_h, ok_h = _dev_objective(gr_h)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / "dev_scores.json"
    out.write_text(json.dumps({
        "created_utc": datetime.now(UTC).isoformat(),
        "max_day": int(dv.day.max()),
        "matched_cases": len(items),
        "weeks": int(len(np.unique(weeks))),
        "best_pure": best_pure,
        "best_pure_passes_early": results[best_pure]["passes_early_dev"],
        "hybrid_check_with_best_pure": {
            "objective": round(obj_h, 5),
            "passes_early_dev": ok_h,
            "F1-3_20": round(gr_h["1-3"]["storm_unet_track"]["reflectivity"]["20"]["csi"] or 0.0, 4),
            "F4-6_35": round(gr_h["4-6"]["storm_unet_track"]["reflectivity"]["35"]["csi"] or 0.0, 4),
            "F7-12_20": round(gr_h["7-12"]["storm_unet_track"]["reflectivity"]["20"]["csi"] or 0.0, 4),
        },
        "candidates": results,
    }, indent=2))
    LOG.info("Selected best_pure=%s (early_ok=%s, obj=%+.4f); hybrid obj=%+.4f",
             best_pure, results[best_pure]["passes_early_dev"], results[best_pure]["objective"], obj_h)
    return out


def freeze() -> Path:
    _verify_frozen_p1()
    dev = json.loads((OUT_ROOT / "dev_scores.json").read_text())
    assert dev["max_day"] < 20260101, "Dev tuning must be strictly pre-2026!"
    chosen = dev["best_pure"]
    cand = dev["candidates"][chosen]
    detail = cand["detail"]
    assert detail is not None
    # Validate via Tracked loader.
    Tracked.load(detail)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for fn in ("network-1.pt", "network-2.pt", "cutoffs.npy"):
        shutil.copyfile(P1_ROOT / fn, OUT_ROOT / fn)

    use_hybrid = (not cand["passes_early_dev"]) and bool(dev["hybrid_check_with_best_pure"]["passes_early_dev"])
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "StormUNet-v1+bounded-advection-v2",
        "recipe": chosen,
        "detail": detail,
        "use_hybrid_early": use_hybrid,
        "dev_passes_early": cand["passes_early_dev"],
        "dev_hybrid_passes_early": bool(dev["hybrid_check_with_best_pure"]["passes_early_dev"]),
        "dev_objective": cand["objective"],
        "p1_selection_sha256": EXPECTED_P1_SELECTION_SHA256,
        "files": {fn: sha(OUT_ROOT / fn) for fn in ("network-1.pt", "network-2.pt", "cutoffs.npy")},
        "source_sha256": {
            "storm_unet.py": sha(Path(__file__).with_name("storm_unet.py")),
            "storm_track.py": sha(Path(__file__).with_name("storm_track.py")),
            "storm_detail.py": sha(Path(__file__).with_name("storm_detail.py")),
            "storm_unet_track.py": sha(Path(__file__)),
        },
        "chronology": "weights<=2024, cutoffs+tracking=2025 dev (max_day<20260101), test=2026 spatial-v1/check + echo-audit-v2a/v2b",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN %s (hybrid_early=%s) selection.json SHA-256: %s", chosen, use_hybrid, sha(sel_path))
    return sel_path


def _load_audit_cohort(
    cohort_dir: Path,
    ctx_xyz: np.ndarray,
    unet_models: list,
    cutoffs: np.ndarray,
    r12_models: list,
    r12_cuts: np.ndarray,
    r12_track: Tracked,
    device: torch.device,
) -> list[dict]:
    """Build tiles on the fly for an independent echo-audit-v2* 2026 cohort."""
    with np.load(cohort_dir / "atmosphere.npz", allow_pickle=False) as z:
        design = z["design"]
        a_idx = {(int(d), int(h)): i for i, (d, _, h) in enumerate(design)}
        weather = z["weather"].astype(np.float32)
        balloons = z["balloons"].astype(np.float32)
        aloft = z["aloft"].astype(np.float32)
    _, b_idx = cKDTree(balloons[:, :2]).query(ctx_xyz[:, :2], k=1)
    abi_dir = cohort_dir / "abi"

    xs, envs, tfs, meta_list = [], [], [], []
    t0 = time.time()
    for rank in range(1, 5):
        sdir = cohort_dir / f"site-{rank}"
        vdir, bdir, cdir = sdir / "volume", sdir / "base", sdir / "cases-2"
        if not (vdir.is_dir() and bdir.is_dir() and cdir.is_dir()):
            continue
        for vp in sorted(vdir.glob("*.npz")):
            day = int(vp.stem)
            cp = cdir / f"{day}.npz"
            if not cp.is_file():
                continue
            try:
                with np.load(vp, allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"]))
                    site = str(meta["site"])
                    issue = int(datetime.fromisoformat(meta["issue"]).timestamp()) // 3600
                    lead = int(meta["lead"])
                    if lead not in STORM_LEADS:
                        continue
                    bp = bdir / f"{day}_{site}.npz"
                    if not bp.is_file():
                        continue
                    row, col = z["row"], z["col"]
                    lon, lat = z["lon"], z["lat"]
                    init_vol = z["initial"].astype(np.float32)
                    pair = meta["pair"]
                with np.load(bp, allow_pickle=False) as f:
                    coords = f["coords"]
                    i_b, j_b, km = align(coords, lon, lat)
                    raw_base = f["dbz"][pair].astype(np.float32)[:, i_b, j_b]
                with np.load(cp, allow_pickle=False) as cz:
                    if int(cz["lead"]) != lead or str(cz["site"]) != site:
                        continue
                    c_rows = cz["rows"].astype(np.int32)
                    c_cols = cz["cols"].astype(np.int32)
                    c_feat = cz["features"].astype(np.float32)
                    c_init = cz["initial"].astype(np.float32)
                    c_mot = cz["motion"].astype(np.float32)
                    c_tgt = cz["target"].astype(np.float32)

                y, x, r0, c0 = center_tile_coords(row, col)
                yy = c_rows - r0
                xx = c_cols - c0
                if yy.min() < 0 or xx.min() < 0 or yy.max() >= TILE or xx.max() >= TILE:
                    continue

                base_prev = np.full((TILE, TILE), np.nan, np.float32)
                base_curr = np.full((TILE, TILE), np.nan, np.float32)
                init_comp = np.full((TILE, TILE), np.nan, np.float32)
                init_1km = np.full((TILE, TILE), np.nan, np.float32)
                km_grid = np.full((TILE, TILE), np.nan, np.float32)
                tile_valid = np.zeros((TILE, TILE), bool)
                base_prev[y, x] = raw_base[0]
                base_curr[y, x] = raw_base[1]
                init_comp[y, x] = init_vol[:, 0]
                init_1km[y, x] = init_vol[:, 1]
                km_grid[y, x] = km
                tile_valid[y, x] = True

                ci = a_idx.get((day, lead))
                if ci is None:
                    continue
                env_sites = atmosphere(issue, lead, weather[ci, 0], weather[ci, 1], aloft[ci, b_idx], ctx_xyz)
                pts = np.array([[float(lon.mean()), float(lat.mean()), 0.0]], dtype=np.float32)
                env_full = (projection(ctx_xyz, pts) @ env_sites)[0].astype(np.float32)

                abi_tile = None
                ap = abi_dir / f"{day}.npz"
                if ap.is_file():
                    with np.load(ap, allow_pickle=False) as az:
                        data = az["data"]
                        y0, y1 = r0 + PAD, r0 + PAD + TILE
                        x0, x1 = c0 + PAD, c0 + PAD + TILE
                        h_a, w_a = data.shape[1:]
                        abi_tile = np.full((4, TILE, TILE), np.nan, dtype=np.float32)
                        sy0, sy1 = max(0, y0), min(h_a, y1)
                        sx0, sx1 = max(0, x0), min(w_a, x1)
                        if sy1 > sy0 and sx1 > sx0:
                            crop = data[:, sy0:sy1, sx0:sx1].astype(np.float32)
                            crop[crop <= _ABI_MISS + 0.5] = np.nan
                            abi_tile[:, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = crop

                x_tile, _ = assemble_tile(
                    base_prev, base_curr, init_comp, init_1km, km_grid, tile_valid, env_full, lead, abi_tile
                )
                xs.append(x_tile.astype(np.float16))
                envs.append(env_full[list(ENV_KEEP)].astype(np.float32))
                tfs.append(time_features(issue, lead))
                meta_list.append({
                    "day": day, "issue": issue, "week": issue // 168, "lead": lead, "site": site,
                    "rows": c_rows, "cols": c_cols, "yy": yy, "xx": xx, "feat": c_feat,
                    "init": c_init, "motion": c_mot, "tgt": c_tgt,
                })
            except Exception:
                continue

    LOG.info("%s: prepared %d tiles in %.1fs", cohort_dir.name, len(xs), time.time() - t0)
    if not xs:
        return []

    items: list[dict] = []
    bs = 24
    with torch.inference_mode():
        for i in range(0, len(xs), bs):
            sl = slice(i, min(i + bs, len(xs)))
            xb = torch.from_numpy(np.stack(xs[sl]).astype(np.float32)).to(device)
            eb = torch.from_numpy(np.stack(envs[sl])).to(device)
            tb = torch.from_numpy(np.stack(tfs[sl])).to(device)
            probs = (sum(probs_from_logits(m(xb, eb, tb)) for m in unet_models) / len(unet_models)).cpu().numpy()
            for j, m_rec in enumerate(meta_list[sl]):
                lead = m_rec["lead"]
                c_rows, c_cols = m_rec["rows"], m_rec["cols"]
                yy, xx = m_rec["yy"], m_rec["xx"]
                p_r12 = mlp_probs(r12_models, m_rec["feat"])
                f_r12 = r12_track.apply(
                    c_rows, c_cols, m_rec["feat"][:, -8:-6], lead, m_rec["init"], m_rec["motion"],
                    mlp_forecast(p_r12, r12_cuts[lead - 1], m_rec["init"]),
                )
                u_ok = np.zeros((HEADS, TILE, TILE), bool)
                u_ok[:, yy, xx] = np.isfinite(m_rec["init"]).T
                f_unet = decode_tile(probs[j], cutoffs[lead - 1], u_ok)[:, yy, xx].T
                p_unet = probs[j, :, :, yy, xx].astype(np.float32)
                if p_unet.shape != (len(c_rows), HEADS, BINS - 1):
                    p_unet = p_unet.transpose(2, 0, 1)
                common = np.isfinite(m_rec["tgt"]) & np.isfinite(f_r12) & np.isfinite(f_unet) & np.isfinite(m_rec["motion"])
                if common.sum() < 200:
                    continue
                items.append({
                    "day": m_rec["day"], "issue": m_rec["issue"], "week": m_rec["week"],
                    "lead": lead, "site": m_rec["site"], "rows": c_rows, "cols": c_cols,
                    "delta": m_rec["feat"][:, -8:-6], "init": m_rec["init"],
                    "motion": m_rec["motion"], "tgt": m_rec["tgt"], "common": common,
                    "f_unet": f_unet, "p_unet": p_unet, "f_r12": f_r12, "p_r12": p_r12,
                })
    return items


def _check_gates(groups: dict) -> dict:
    def _d(b: str, thr: str, m: str) -> float:
        return (groups[b]["storm_unet_track"]["reflectivity"][thr][m] or 0.0) - (groups[b]["r12_track"]["reflectivity"][thr][m] or 0.0)

    def _bias(b: str, thr: str) -> float:
        return groups[b]["storm_unet_track"]["reflectivity"][thr]["bias"] or 0.0

    checks = {
        "f1_3_comp20_csi_ge_m015": _d("1-3", "20", "csi") >= -0.015,
        "f1_3_comp35_csi_ge_m015": _d("1-3", "35", "csi") >= -0.015,
        "f1_3_comp20_fss_ge_m020": _d("1-3", "20", "fss_33km") >= -0.020,
        "f1_3_comp35_fss_ge_m020": _d("1-3", "35", "fss_33km") >= -0.020,
        "f4_12_comp20_csi_gt_r12": _d("4-6", "20", "csi") > 0 and _d("7-12", "20", "csi") > 0,
        "f4_12_comp35_csi_gt_r12": _d("4-6", "35", "csi") > 0 and _d("7-12", "35", "csi") > 0,
        "f4_12_comp20_fss_gt_r12": _d("4-6", "20", "fss_33km") > 0 and _d("7-12", "20", "fss_33km") > 0,
        "f4_12_comp35_fss_gt_r12": _d("4-6", "35", "fss_33km") > 0 and _d("7-12", "35", "fss_33km") > 0,
        "f4_12_bias_in_band": all(0.65 <= _bias(b, t) <= 1.35 for b in ("4-6", "7-12") for t in ("20", "35")),
    }
    return {"passed": all(checks.values()), "checks": checks}


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen artifact changed: {fn}")
    curve = Tracked.load(receipt["detail"])

    device = training_device()
    unet_models = [load_checkpoint(OUT_ROOT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    cutoffs = np.load(OUT_ROOT / "cutoffs.npy", allow_pickle=False)
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])

    with np.load(CONTEXT, allow_pickle=False) as ctx:
        ctx_xyz = ctx["xyz"].astype(np.float32)

    chk = TileStore(CACHE_DIR / "check")
    check_cases = _index_cases(SPATIAL_BASE / "check", (1, 2, 3, 4, 5, 6))
    LOG.info("Scoring 2026 spatial-v1/check (%d tiles)...", chk.n)
    items_check = _precompute_from_store(chk, check_cases, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2a...")
    items_v2a = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2a", ctx_xyz, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2b...")
    items_v2b = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2b", ctx_xyz, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    items_pooled = items_v2a + items_v2b

    use_hybrid = bool(receipt.get("use_hybrid_early", False))
    cohorts_out = {}
    for cname, items in (
        ("spatial_check", items_check),
        ("echo_audit_v2a", items_v2a),
        ("echo_audit_v2b", items_v2b),
        ("echo_audit_v2_pooled", items_pooled),
    ):
        if not items:
            continue
        sn, sr, sa, mn = _score_items(items, curve, use_hybrid=use_hybrid)
        mr = _mae_list(items, "f_r12")
        ma = _mae_list(items, "motion")
        leads = np.array([it["lead"] for it in items])
        weeks = np.array([it["week"] for it in items])
        gr = _summarize_counts(sn, sr, sa, mn, mr, ma, leads, weeks, with_ci=True)
        gate = _check_gates(gr)
        entry = {
            "cases": len(items),
            "weeks": int(len(np.unique(weeks))),
            "use_hybrid_early": use_hybrid,
            "gate": gate,
            "groups": gr,
        }
        if use_hybrid:
            sn_p, sr_p, sa_p, mn_p = _score_items(items, curve, use_hybrid=False)
            gr_p = _summarize_counts(sn_p, sr_p, sa_p, mn_p, mr, ma, leads, weeks, with_ci=False)
            entry["pure_summary"] = {
                b: {
                    thr: {
                        "csi": gr_p[b]["storm_unet_track"]["reflectivity"][thr]["csi"],
                        "fss_33km": gr_p[b]["storm_unet_track"]["reflectivity"][thr]["fss_33km"],
                        "bias": gr_p[b]["storm_unet_track"]["reflectivity"][thr]["bias"],
                    }
                    for thr in ("20", "35")
                }
                for b in ("1-3", "4-6", "7-12", "1-12")
            }
        cohorts_out[cname] = entry
        LOG.info("=== %s (n=%d, weeks=%d, hybrid=%s, GATE=%s) ===", cname, len(items), len(np.unique(weeks)), use_hybrid, gate["passed"])
        for b in ("1-3", "4-6", "7-12", "1-12"):
            for thr in ("20", "35"):
                u = gr[b]["storm_unet_track"]["reflectivity"][thr]
                r = gr[b]["r12_track"]["reflectivity"][thr]
                ci = gr[b]["ci95_new_minus_r12"]["reflectivity"][f"{thr}_csi"]
                LOG.info(
                    "  F%-4s comp %sdBZ: CSI %.4f vs %.4f (CI %s) | FSS33 %.4f vs %.4f | bias %.2f vs %.2f",
                    b, thr, u["csi"], r["csi"], ci, u["fss_33km"], r["fss_33km"], u["bias"], r["bias"],
                )

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": sha(sel_path),
        "recipe": receipt["recipe"],
        "detail": receipt["detail"],
        "use_hybrid_early": use_hybrid,
        "all_cohorts_passed": all(
            cohorts_out[c]["gate"]["passed"]
            for c in ("spatial_check", "echo_audit_v2_pooled")
            if c in cohorts_out
        ),
        "cohorts": cohorts_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s (all_cohorts_passed=%s)", out, report["all_cohorts_passed"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("tune", "freeze", "verify"))
    cmd = ap.parse_args().cmd
    if cmd == "tune":
        tune()
    elif cmd == "freeze":
        freeze()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
