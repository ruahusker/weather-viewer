"""Build paired 2020-2026 NEXRAD dataset, train, and verify ReflFlowNet + ReflSharpNet.

Strict chronology:
  - Train: 2020-2024 (Cohort A F01-F12 storm_growth/v1 + Cohort B F13-F60 radar_archive)
  - Dev:   2025      (hyperparameter/checkpoint selection only)
  - Test:  2026      (untouched evaluation, FSS/CSI/bias/edges/PSD/dry_fpr20 + PNG visuals)

100% observation-only inputs: NEXRAD archives + FART's own v2a forecasts & storm-context.
Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN anywhere.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .forecast import Forecaster
from .interpolation import xy
from .motion import STEP_MINUTES, velocity
from .observations import LEVELS, instant
from .records import History, coordinates, target_ids
from .refl_gen import (
    CLEAR_DBZ,
    CLEAR_VAL,
    COND_CH,
    DBZ_SCALE,
    MIN_DBZ,
    SCALAR_DIM,
    TILE,
    ReflFlowNet,
    ReflSharpNet,
    aggregate_tile_stats,
    build_cond_channels,
    correlated_noise_torch,
    coverage_calibration_loss,
    dbz_to_norm,
    dbz_to_norm_torch,
    eval_tile_stats,
    make_scalar_cond,
    norm_to_dbz,
    radial_psd_loss,
    regional_conservation_loss,
    smooth_prior_from_env,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "refl_gen_20261226"
DATA_DIR = OUT_ROOT / "dataset"
V1_DIR = ROOT / "storm_growth" / "v1"
RADAR_DIR = ROOT / "radar_archive"
OVERNIGHT_DIR = ROOT / "radar_overnight"
CTX_PATH = ROOT / "training" / "blend" / "storm-context.npz"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
EXT_LEADS = (13, 18, 24, 30, 36, 48, 60)
I850 = LEVELS.index(850)
I500 = LEVELS.index(500)


def _tile_lonlat(center_lon: float, center_lat: float, size: int = TILE, step_km: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Local north-up 3 km tile coordinates centered on radar antenna."""
    half = (size - 1) * 0.5
    off = (np.arange(size, dtype=np.float32) - half) * step_km
    yy, xx = np.meshgrid(-off, off, indexing="ij")
    dlat = yy / 111.32
    cos_lat = max(0.15, math.cos(math.radians(center_lat)))
    dlon = xx / (111.32 * cos_lat)
    return (center_lon + dlon).astype(np.float32), (center_lat + dlat).astype(np.float32)


def _idw_tile(
    site_xy: np.ndarray,
    vals: np.ndarray,
    tile_xy: np.ndarray,
    k: int = 8,
    radius_km: float = 80.0,
) -> np.ndarray:
    """Fast IDW interpolation of (N, C) station values onto (TILE, TILE, C) on a 16x16 coarse lattice."""
    # Interpolate on 16x16 then bilinearly upsample to 128x128 for ~64x speedup!
    c_sz = 16
    tx = tile_xy.reshape(TILE, TILE, 2)
    ys = np.linspace(0, TILE - 1, c_sz).astype(int)
    xs = np.linspace(0, TILE - 1, c_sz).astype(int)
    q = tx[np.ix_(ys, xs)].reshape(-1, 2)
    tree = cKDTree(site_xy)
    d, idx = tree.query(q, k=min(k, len(site_xy)))
    d = np.asarray(d, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.int64)
    if d.ndim == 1:
        d = d[:, None]
        idx = idx[:, None]
    w = 1.0 / (1.0 + (d / radius_km) ** 2)
    v = vals[idx]  # (Q, K, C)
    ok = np.isfinite(v)
    w_eff = np.where(ok, w[..., None], 0.0)
    num = np.where(ok, v, 0.0) * w_eff
    den = w_eff.sum(axis=1)
    out_c = np.where(den > 1.0e-8, num.sum(axis=1) / np.maximum(den, 1.0e-8), np.nan)
    out_c = out_c.reshape(c_sz, c_sz, -1).astype(np.float32)
    res = np.empty((TILE, TILE, out_c.shape[-1]), dtype=np.float32)
    for c in range(out_c.shape[-1]):
        ch = np.nan_to_num(out_c[..., c], nan=float(np.nanmedian(out_c[..., c])) if np.isfinite(out_c[..., c]).any() else 0.0)
        res[..., c] = cv2.resize(ch, (TILE, TILE), interpolation=cv2.INTER_LINEAR)
    return res


def _crop_center_144_to_128(arr: np.ndarray) -> np.ndarray:
    return arr[..., 8:136, 8:136]


def _advect_comp_tile(base_prev: np.ndarray, base_curr: np.ndarray, init_comp: np.ndarray, lead: int) -> np.ndarray:
    """Single-shot optical-flow advection of initial composite dBZ to `lead` hours."""
    b0 = np.nan_to_num(base_prev, nan=-32.0).astype(np.float32)
    b1 = np.nan_to_num(base_curr, nan=-32.0).astype(np.float32)
    flow = velocity(b0, b1, True, float(STEP_MINUTES), width=21, smoothing=6.0)
    steps = float(lead) * (60.0 / float(STEP_MINUTES))
    dx = np.clip(flow[..., 0], -10.0, 10.0) * steps
    dy = np.clip(flow[..., 1], -10.0, 10.0) * steps
    y, x = np.indices(init_comp.shape, dtype=np.float32)
    src_x = (x - dx).astype(np.float32)
    src_y = (y - dy).astype(np.float32)
    c_in = np.where(np.isfinite(init_comp), np.maximum(init_comp, 0.0), -10.0).astype(np.float32)
    moved = cv2.remap(c_in, src_x, src_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-10.0)
    return np.where(moved >= -0.5, np.where(moved >= MIN_DBZ, moved, CLEAR_DBZ), np.nan).astype(np.float32)


def _load_radar_tile(day: int, site: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    name = f"{day}_{site}.npz"
    for folder in (RADAR_DIR, OVERNIGHT_DIR):
        p = folder / name
        if p.is_file():
            with np.load(p, allow_pickle=False) as z:
                return z["times"].copy(), z["dbz"].copy(), z["coords"].copy()
    return None


def _build_cohort_a(splits: dict[str, dict[str, list]]) -> None:
    """F01-F12 paired tiles from storm_growth/v1 + storm-context.npz."""
    LOG.info("Building Cohort A (F01-F12) from %s + %s", V1_DIR, CTX_PATH)
    with np.load(CTX_PATH, allow_pickle=False) as ctx:
        design = ctx["design"].astype(np.int64)
        s_xyz = ctx["xyz"].astype(np.float32)
        weather = ctx["weather"]  # (N, 2, 1080, 18) float16
        b_xyz = ctx["balloons"].astype(np.float32)
        aloft = ctx["aloft"].astype(np.float32)  # (N, 88, 8, 5)
    ctx_idx = {int(d[0]): i for i, d in enumerate(design)}
    s_xy = xy(s_xyz[:, :2])
    b_xy = xy(b_xyz[:, :2])

    files = sorted(V1_DIR.glob("*.npz"))
    kept = {"train": 0, "dev": 0, "test": 0}
    t0 = time.monotonic()
    for fi, p in enumerate(files, 1):
        day = int(p.stem)
        yr = day // 10000
        if yr <= 2024:
            sp = "train"
        elif yr == 2025:
            sp = "dev"
        else:
            sp = "test"
        ci = ctx_idx.get(day)
        if ci is None:
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                lead = int(meta["lead"])
                issue = int(design[ci, 1])
                site = str(meta["site"])
                pair = [int(meta["pair"][0]), int(meta["pair"][1])]
                rows = z["row"].astype(np.int32)
                cols = z["col"].astype(np.int32)
                lons = z["lon"].astype(np.float32)
                lats = z["lat"].astype(np.float32)
                init_c = z["initial"][:, 0].astype(np.float32)
                tgt_c = z["target"][:, 0].astype(np.float32)
        except Exception:
            continue

        # Map sparse valid disc into centered 128x128 tile
        r0 = int(rows.min())
        c0 = int(cols.min())
        rr = rows - r0
        cc = cols - c0
        span_r = int(rr.max()) + 1
        span_c = int(cc.max()) + 1
        if span_r > TILE or span_c > TILE:
            continue
        off_r = (TILE - span_r) // 2
        off_c = (TILE - span_c) // 2
        rr = rr + off_r
        cc = cc + off_c

        init_grid = np.full((TILE, TILE), np.nan, dtype=np.float32)
        tgt_grid = np.full((TILE, TILE), np.nan, dtype=np.float32)
        init_grid[rr, cc] = init_c
        tgt_grid[rr, cc] = tgt_c
        valid = np.isfinite(tgt_grid)
        if int(valid.sum()) < 2500:
            continue

        # Skip ultra-empty tiles ONLY in train to focus capacity on storms (keep dev/test unbiased!)
        obs_ge20 = int((valid & (tgt_grid >= 20.0)).sum())
        if sp == "train" and obs_ge20 < 20 and (day % 5 != 0):
            continue

        # Center lon/lat for environment interpolation
        clon = float(np.nanmedian(lons))
        clat = float(np.nanmedian(lats))
        tlon, tlat = _tile_lonlat(clon, clat)
        t_xy = xy(np.column_stack((tlon.ravel(), tlat.ravel())))

        # Surface forecast at lead h: [t, td, u, v, pop, wet_amount, thunder]
        w_f = weather[ci, 1].astype(np.float32)
        surf_sel = np.column_stack((w_f[:, 0], w_f[:, 1], w_f[:, 2], w_f[:, 3], w_f[:, 10], w_f[:, 11], w_f[:, 13]))
        surf_t = _idw_tile(s_xy, surf_sel, t_xy, k=8, radius_km=80.0)
        pop = np.clip(surf_t[..., 4], 0.0, 1.0)
        rate = np.clip(pop * np.clip(surf_t[..., 5], 0.0, 8.0), 0.0, 8.0)
        th = np.clip(surf_t[..., 6], 0.0, 1.0)

        # Upper-air forecast at lead h: [t850, t500, shear_kt]
        ua = aloft[ci]
        shear = np.hypot(ua[:, I500, 2] - ua[:, I850, 2], ua[:, I500, 3] - ua[:, I850, 3])
        ua_sel = np.column_stack((ua[:, I850, 0], ua[:, I500, 0], shear))
        ua_t = _idw_tile(b_xy, ua_sel, t_xy, k=6, radius_km=280.0)

        # Optical-flow advection using pre-issue base sweeps if available
        rt = _load_radar_tile(day, site)
        adv_c = None
        if rt is not None and max(pair) < len(rt[1]):
            bp = _crop_center_144_to_128(rt[1][pair[0]].astype(np.float32))
            bc = _crop_center_144_to_128(rt[1][pair[1]].astype(np.float32))
            # Note: rt is centered on antenna (144->128); align flow on init_grid directly
            adv_c = _advect_comp_tile(bp, bc, init_grid, lead)
        if adv_c is None:
            adv_c = init_grid.copy()

        env_prior = smooth_prior_from_env(pop, rate, th)
        # Mimic FART smooth tracked+domain baseline blend at lead h (power ~1.4)
        w_rad = float((1.0 - lead / 13.0) ** 1.4)
        sig = 0.6 + 0.55 * float(lead)
        k_sz = int(max(3, (int(round(sig * 3)) // 2) * 2 + 1))
        adv_pos = np.where(np.isfinite(adv_c) & (adv_c >= MIN_DBZ), adv_c, 0.0).astype(np.float32)
        adv_sm = cv2.GaussianBlur(adv_pos, (k_sz, k_sz), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_CONSTANT)
        env_pos = np.maximum(env_prior, 0.0)
        r_smooth = np.where(np.isfinite(adv_c), w_rad * adv_sm + (1.0 - w_rad) * env_pos, env_pos)
        r_smooth = np.where(r_smooth >= MIN_DBZ, r_smooth, CLEAR_DBZ).astype(np.float32)

        dt = instant(issue + lead)
        doy = float(dt.timetuple().tm_yday)
        sc = make_scalar_cond(lead, 1.0, float(dt.hour), doy)
        cond = build_cond_channels(
            r_smooth, pop, rate, th,
            surf_t[..., 0], surf_t[..., 1], surf_t[..., 2], surf_t[..., 3],
            ua_t[..., 0], ua_t[..., 1], ua_t[..., 2],
            has_radar_prior=1.0,
        )
        splits[sp]["cond"].append(cond.astype(np.float16))
        splits[sp]["scalar"].append(sc.astype(np.float32))
        splits[sp]["target"].append(np.where(valid, tgt_grid, np.nan).astype(np.float16))
        splits[sp]["valid"].append(valid.astype(np.bool_))
        splits[sp]["prior"].append(r_smooth.astype(np.float16))
        splits[sp]["lead"].append(np.int16(lead))
        splits[sp]["day"].append(np.int32(day))
        kept[sp] += 1
        if fi % 500 == 0 or fi == len(files):
            LOG.info("  Cohort A %d/%d kept=%s (%.1fs)", fi, len(files), kept, time.monotonic() - t0)
    LOG.info("Cohort A complete: kept=%s (%.1fs)", kept, time.monotonic() - t0)


def _build_cohort_b(splits: dict[str, dict[str, list]]) -> None:
    """F13-F60 paired tiles from radar_archive + History + v2a Forecaster."""
    LOG.info("Building Cohort B (F13-F60) from %s + v2a Forecaster", RADAR_DIR)
    device = training_device()
    sites = catalog()
    s_coords = coordinates(sites["surface"])
    q_ids = target_ids(sites["surface"])
    s_xy = xy(s_coords[q_ids, :2])
    b_coords = coordinates(sites["balloons"])
    b_xy = xy(b_coords[:, :2])

    # Enumerate valid (day, path, site, coords, times, dbz_idx, issue_h, lead) deterministically
    rng = np.random.default_rng(20261226)
    all_files = sorted(RADAR_DIR.glob("*.npz"))
    jobs = []
    for p in all_files:
        day = int(p.stem.split("_")[0])
        yr = day // 10000
        if yr <= 2024:
            sp = "train"
            if rng.random() > 0.78:  # ~1200+ train cases
                continue
        elif yr == 2025:
            sp = "dev"
        else:
            sp = "test"
        lead = int(EXT_LEADS[int(rng.integers(len(EXT_LEADS)))])
        with np.load(p, allow_pickle=False) as z:
            t_arr = z["times"][:, 0]
            if len(t_arr) == 0:
                continue
            pick = int(rng.integers(len(t_arr)))
            valid_h = int(t_arr[pick] // 3600)
            issue_h = valid_h - lead
            site = str(z["site"])
            clon, clat = float(z["coords"][0]), float(z["coords"][1])
            tgt = _crop_center_144_to_128(z["dbz"][pick].astype(np.float32))
        if issue_h < 438300:  # >= 2020-01-01 roughly; checked against History range below
            continue
        obs_ge20 = int((tgt >= 20.0).sum())
        if sp == "train" and obs_ge20 < 15 and rng.random() > 0.18:
            continue
        jobs.append((sp, day, site, clon, clat, issue_h, lead, tgt))

    # Cap dev/test cleanly for crisp balanced evaluation (~300 each, unbiased calendar sample)
    by_sp = {"train": [], "dev": [], "test": []}
    for j in jobs:
        by_sp[j[0]].append(j)
    for sp, cap in (("dev", 320), ("test", 320)):
        if len(by_sp[sp]) > cap:
            idx = np.linspace(0, len(by_sp[sp]) - 1, cap, dtype=int)
            by_sp[sp] = [by_sp[sp][i] for i in idx]
    selected = by_sp["train"] + by_sp["dev"] + by_sp["test"]
    LOG.info("Cohort B selected: train=%d dev=%d test=%d", len(by_sp["train"]), len(by_sp["dev"]), len(by_sp["test"]))

    # Load History once covering min/max issue_h
    h_min = min(j[5] for j in selected) - 72
    h_max = max(j[5] for j in selected) + 12
    # Clamp strictly to available archive
    obs_years = sorted(int(p.stem.split("-")[1]) for p in (ROOT / "observations").glob("surface-*.npz")) if (ROOT / "observations").is_dir() else []
    LOG.info("Loading History [%d..%d] (obs_years=%s)", h_min, h_max, obs_years[:2] + obs_years[-2:] if obs_years else "?")
    hist = History.load(h_min, h_max)

    # Batch-run v2a Forecaster grouped by lead for fast vectorized inference
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    by_lead: dict[int, list[tuple]] = {}
    for j in selected:
        if j[5] - 48 >= hist.start and j[5] < hist.start + len(hist.surface):
            by_lead.setdefault(j[6], []).append(j)

    kept = {"train": 0, "dev": 0, "test": 0}
    t0 = time.monotonic()
    for lead in sorted(by_lead):
        grp = by_lead[lead]
        a_step = min(max(0, lead // 12), 5)
        for i in range(0, len(grp), 24):
            sub = grp[i : i + 24]
            issues = np.array([j[5] for j in sub], dtype=np.int64)
            sf_all, af_all = v2a.predict(hist.inputs(issues), np.array([lead], dtype=np.int64))
            # sf_all: (B, 1, 1205, 18), af_all: (B, len(UPPER_STEPS), 88, 8, 5)
            for bi, (sp, day, site, clon, clat, issue_h, ld, tgt) in enumerate(sub):
                sf = sf_all[bi, 0].astype(np.float32)
                ai = min(a_step, af_all.shape[1] - 1)
                ua = af_all[bi, ai].astype(np.float32)
                tlon, tlat = _tile_lonlat(clon, clat)
                t_xy = xy(np.column_stack((tlon.ravel(), tlat.ravel())))
                surf_sel = np.column_stack((sf[:, 0], sf[:, 1], sf[:, 2], sf[:, 3], sf[:, 10], sf[:, 11], sf[:, 13]))
                surf_t = _idw_tile(s_xy, surf_sel, t_xy, k=8, radius_km=80.0)
                pop = np.clip(surf_t[..., 4], 0.0, 1.0)
                rate = np.clip(pop * np.clip(surf_t[..., 5], 0.0, 8.0), 0.0, 8.0)
                th = np.clip(surf_t[..., 6], 0.0, 1.0)

                shear = np.hypot(ua[:, I500, 2] - ua[:, I850, 2], ua[:, I500, 3] - ua[:, I850, 3])
                ua_sel = np.column_stack((ua[:, I850, 0], ua[:, I500, 0], shear))
                ua_t = _idw_tile(b_xy, ua_sel, t_xy, k=6, radius_km=280.0)

                r_smooth = smooth_prior_from_env(pop, rate, th)
                valid = np.isfinite(tgt) & (tgt >= -40.0)
                dt = instant(issue_h + ld)
                sc = make_scalar_cond(ld, 0.0, float(dt.hour), float(dt.timetuple().tm_yday))
                cond = build_cond_channels(
                    r_smooth, pop, rate, th,
                    surf_t[..., 0], surf_t[..., 1], surf_t[..., 2], surf_t[..., 3],
                    ua_t[..., 0], ua_t[..., 1], ua_t[..., 2],
                    has_radar_prior=0.0,
                )
                splits[sp]["cond"].append(cond.astype(np.float16))
                splits[sp]["scalar"].append(sc.astype(np.float32))
                splits[sp]["target"].append(np.where(valid, tgt, np.nan).astype(np.float16))
                splits[sp]["valid"].append(valid.astype(np.bool_))
                splits[sp]["prior"].append(r_smooth.astype(np.float16))
                splits[sp]["lead"].append(np.int16(ld))
                splits[sp]["day"].append(np.int32(day))
                kept[sp] += 1
        LOG.info("  Cohort B lead F%02d done (%d cases, total kept=%s, %.1fs)", lead, len(grp), kept, time.monotonic() - t0)
    LOG.info("Cohort B complete: kept=%s (%.1fs)", kept, time.monotonic() - t0)


def cmd_build() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        sp: {"cond": [], "scalar": [], "target": [], "valid": [], "prior": [], "lead": [], "day": []}
        for sp in ("train", "dev", "test")
    }
    _build_cohort_a(splits)
    _build_cohort_b(splits)

    counts = {}
    for sp, d in splits.items():
        if not d["cond"]:
            raise RuntimeError(f"Empty split: {sp}")
        np.savez(
            DATA_DIR / f"{sp}.npz",
            cond=np.stack(d["cond"], axis=0),
            scalar=np.stack(d["scalar"], axis=0),
            target=np.stack(d["target"], axis=0),
            valid=np.stack(d["valid"], axis=0),
            prior=np.stack(d["prior"], axis=0),
            lead=np.array(d["lead"], dtype=np.int16),
            day=np.array(d["day"], dtype=np.int32),
        )
        leads = np.array(d["lead"], dtype=np.int16)
        counts[sp] = {
            "total": int(len(leads)),
            "f01_12": int((leads <= 12).sum()),
            "f13_60": int((leads >= 13).sum()),
        }
    LOG.info("Saved dataset splits: %s", counts)

    # Untouched 2026 baseline blur audit
    with np.load(DATA_DIR / "test.npz", allow_pickle=False) as z:
        prior = z["prior"].astype(np.float32)
        tgt = z["target"].astype(np.float32)
        val = z["valid"].astype(bool)
        cond = z["cond"].astype(np.float32)
        leads = z["lead"]
    st_short, st_ext, st_all = [], [], []
    for i in range(len(leads)):
        dry = (cond[i, 1] < 0.015) & (cond[i, 2] < 0.05) & (cond[i, 4] < 0.09) & (cond[i, 5] < 0.04)
        s = eval_tile_stats(prior[i], tgt[i], val[i], dry_mask=dry)
        st_all.append(s)
        if leads[i] <= 12:
            st_short.append(s)
        else:
            st_ext.append(s)
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "counts": counts,
        "test2026_baseline": {
            "f01_12": aggregate_tile_stats(st_short),
            "f13_60": aggregate_tile_stats(st_ext),
            "all": aggregate_tile_stats(st_all),
        },
    }
    (OUT_ROOT / "baseline_audit_2026.json").write_text(json.dumps(audit, indent=2) + "\n")
    LOG.info("Baseline audit 2026:\n%s", json.dumps(audit, indent=2))


def _load_split(name: str) -> dict[str, np.ndarray]:
    with np.load(DATA_DIR / f"{name}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _augment(cond: np.ndarray, tgt: np.ndarray, valid: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Random dihedral flip/rot90 (keep vector wind components rotated cleanly)
    if rng.random() < 0.5:
        cond = cond[..., ::-1].copy()
        cond[9] = -cond[9]
        tgt = tgt[..., ::-1].copy()
        valid = valid[..., ::-1].copy()
    if rng.random() < 0.5:
        cond = cond[..., ::-1, :].copy()
        cond[10] = -cond[10]
        tgt = tgt[..., ::-1, :].copy()
        valid = valid[..., ::-1, :].copy()
    return cond, tgt, valid


def cmd_train(flow_steps: int, sharp_steps: int, batch_size: int) -> None:
    device = training_device()
    tr = _load_split("train")
    dv = _load_split("dev")
    n_tr = len(tr["lead"])
    rng = np.random.default_rng(20261226)
    torch.manual_seed(20261226)
    noise_scale = 0.65

    # --- 1. Train ReflFlowNet (Rectified Flow + PSD + 33km conservation) ---
    flow = ReflFlowNet().to(device)
    ema_flow = ReflFlowNet().to(device)
    ema_flow.load_state_dict(flow.state_dict())
    opt = torch.optim.AdamW(flow.parameters(), lr=1.2e-3, weight_decay=1e-4)
    n_params = sum(p.numel() for p in flow.parameters())
    LOG.info("ReflFlowNet init (params=%d, device=%s, steps=%d)", n_params, device, flow_steps)

    # Upsample wet tiles slightly in sampling probability
    wet_score = np.array([(tr["target"][i] >= 20.0).sum() for i in range(n_tr)], dtype=np.float64)
    probs = np.where(wet_score >= 50, 2.0, np.where(wet_score >= 10, 1.3, 0.7))
    probs /= probs.sum()

    best_score = float("inf")
    t0 = time.monotonic()
    last_t = t0
    for step in range(1, flow_steps + 1):
        now_t = time.monotonic()
        thermal_backoff(now_t - last_t)
        last_t = now_t
        idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
        cb, tb, vb = [], [], []
        for k in idx:
            c, y, v = _augment(tr["cond"][k].astype(np.float32), tr["target"][k].astype(np.float32), tr["valid"][k].astype(np.float32), rng)
            cb.append(c)
            tb.append(y)
            vb.append(v)
        c_t = torch.from_numpy(np.stack(cb)).to(device)
        s_t = torch.from_numpy(tr["scalar"][idx].astype(np.float32)).to(device)
        y_t = dbz_to_norm_torch(torch.from_numpy(np.stack(tb)[:, None]).to(device))
        v_t = torch.from_numpy(np.stack(vb)[:, None]).to(device)

        z0 = correlated_noise_torch(y_t.shape, device, y_t.dtype)
        x0 = c_t[:, 0:1] + noise_scale * z0
        t_u = torch.rand(batch_size, device=device) * 0.96 + 0.02
        t_b = t_u.view(-1, 1, 1, 1)
        x_t = (1.0 - t_b) * x0 + t_b * y_t
        target_v = y_t - x0

        # LR cosine with 300-step warmup
        lr = 1.2e-3 * min(1.0, step / 300.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / flow_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        flow.train()
        opt.zero_grad(set_to_none=True)
        pred_v = flow(x_t, t_u, c_t, s_t)
        w_pix = v_t * (
            1.0
            + 3.0 * (y_t >= 5.0 / DBZ_SCALE).float()
            + 6.0 * (y_t >= 35.0 / DBZ_SCALE).float()
        )
        mse = ((pred_v - target_v) ** 2 * w_pix).sum() / w_pix.sum().clamp_min(1.0)
        x1_hat = x_t + (1.0 - t_b) * pred_v
        # Weight PSD + conservation + coverage calibration stronger near t->1 where x1_hat is clean
        w_aux = t_u.mean()
        psd = radial_psd_loss(x1_hat, y_t, v_t)
        cons = regional_conservation_loss(x1_hat, y_t, v_t)
        cov = coverage_calibration_loss(x1_hat, y_t, v_t)
        loss = mse + (0.08 * psd + 0.25 * cons + 0.35 * cov) * w_aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            d = 0.995 if step > 500 else 0.97
            for pe, p in zip(ema_flow.parameters(), flow.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)

        if step == 1 or step % 1000 == 0 or step == flow_steps:
            ema_flow.eval()
            ev_losses = []
            with torch.inference_mode():
                dv_n = min(128, len(dv["lead"]))
                dv_idx = np.linspace(0, len(dv["lead"]) - 1, dv_n, dtype=int)
                for i in range(0, dv_n, batch_size):
                    sub = dv_idx[i : i + batch_size]
                    cd = torch.from_numpy(dv["cond"][sub].astype(np.float32)).to(device)
                    sd = torch.from_numpy(dv["scalar"][sub].astype(np.float32)).to(device)
                    yd = dbz_to_norm_torch(torch.from_numpy(dv["target"][sub][:, None].astype(np.float32)).to(device))
                    vd = torch.from_numpy(dv["valid"][sub][:, None].astype(np.float32)).to(device)
                    zd = correlated_noise_torch(yd.shape, device, yd.dtype)
                    pred = ema_flow.sample_flow(cd, sd, z0=zd, steps=4, noise_scale=noise_scale)
                    el = (
                        0.25 * radial_psd_loss(pred, yd, vd)
                        + regional_conservation_loss(pred, yd, vd)
                        + 0.35 * coverage_calibration_loss(pred, yd, vd)
                    )
                    ev_losses.append(float(el.item()))
            sc_val = float(np.mean(ev_losses))
            if sc_val < best_score:
                best_score = sc_val
                torch.save({"model": ema_flow.state_dict(), "step": step, "dev_score": sc_val, "noise_scale": noise_scale}, OUT_ROOT / "flow_best.pt")
            LOG.info("Flow %d/%d loss=%.4f mse=%.4f psd=%.4f cons=%.4f dev=%.4f best=%.4f (%.0fs)",
                     step, flow_steps, float(loss.item()), float(mse.item()), float(psd.item()), float(cons.item()),
                     sc_val, best_score, time.monotonic() - t0)

    # --- 2. Train ReflSharpNet (1-step student distilled from best 4-step ReflFlowNet) ---
    ck = torch.load(OUT_ROOT / "flow_best.pt", map_location=device, weights_only=True)
    ema_flow.load_state_dict(ck["model"])
    ema_flow.eval().requires_grad_(False)

    sharp = ReflSharpNet().to(device)
    ema_sharp = ReflSharpNet().to(device)
    ema_sharp.load_state_dict(sharp.state_dict())
    opt_s = torch.optim.AdamW(sharp.parameters(), lr=1.0e-3, weight_decay=1e-4)
    LOG.info("ReflSharpNet 1-step init (steps=%d, device=%s)", sharp_steps, device)
    best_s = float("inf")
    t1 = time.monotonic()
    last_s = t1
    for step in range(1, sharp_steps + 1):
        now_s = time.monotonic()
        thermal_backoff(now_s - last_s)
        last_s = now_s
        idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
        cb, tb, vb = [], [], []
        for k in idx:
            c, y, v = _augment(tr["cond"][k].astype(np.float32), tr["target"][k].astype(np.float32), tr["valid"][k].astype(np.float32), rng)
            cb.append(c)
            tb.append(y)
            vb.append(v)
        c_t = torch.from_numpy(np.stack(cb)).to(device)
        s_t = torch.from_numpy(tr["scalar"][idx].astype(np.float32)).to(device)
        y_t = dbz_to_norm_torch(torch.from_numpy(np.stack(tb)[:, None]).to(device))
        v_t = torch.from_numpy(np.stack(vb)[:, None]).to(device)
        z0 = correlated_noise_torch(y_t.shape, device, y_t.dtype)
        with torch.inference_mode():
            teacher = ema_flow.sample_flow(c_t, s_t, z0=z0, steps=4, noise_scale=noise_scale)

        lr = 1.0e-3 * min(1.0, step / 200.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / sharp_steps)))
        for pg in opt_s.param_groups:
            pg["lr"] = lr

        sharp.train()
        opt_s.zero_grad(set_to_none=True)
        pred = sharp(z0, c_t, s_t, noise_scale=noise_scale)
        distill = (torch.abs(pred - teacher) * v_t).sum() / v_t.sum().clamp_min(1.0)
        psd = radial_psd_loss(pred, y_t, v_t)
        cons = regional_conservation_loss(pred, y_t, v_t)
        cov = coverage_calibration_loss(pred, y_t, v_t)
        loss = distill + 0.10 * psd + 0.25 * cons + 0.35 * cov
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sharp.parameters(), 1.0)
        opt_s.step()

        with torch.no_grad():
            d = 0.995 if step > 400 else 0.97
            for pe, p in zip(ema_sharp.parameters(), sharp.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)

        if step == 1 or step % 1000 == 0 or step == sharp_steps:
            ema_sharp.eval()
            ev_losses = []
            with torch.inference_mode():
                dv_n = min(128, len(dv["lead"]))
                dv_idx = np.linspace(0, len(dv["lead"]) - 1, dv_n, dtype=int)
                for i in range(0, dv_n, batch_size):
                    sub = dv_idx[i : i + batch_size]
                    cd = torch.from_numpy(dv["cond"][sub].astype(np.float32)).to(device)
                    sd = torch.from_numpy(dv["scalar"][sub].astype(np.float32)).to(device)
                    yd = dbz_to_norm_torch(torch.from_numpy(dv["target"][sub][:, None].astype(np.float32)).to(device))
                    vd = torch.from_numpy(dv["valid"][sub][:, None].astype(np.float32)).to(device)
                    zd = correlated_noise_torch(yd.shape, device, yd.dtype)
                    pred_d = ema_sharp.sample(cd, sd, z0=zd, noise_scale=noise_scale)
                    el = (
                        0.25 * radial_psd_loss(pred_d, yd, vd)
                        + regional_conservation_loss(pred_d, yd, vd)
                        + 0.35 * coverage_calibration_loss(pred_d, yd, vd)
                    )
                    ev_losses.append(float(el.item()))
            sc_val = float(np.mean(ev_losses))
            if sc_val < best_s:
                best_s = sc_val
                torch.save({"model": ema_sharp.state_dict(), "step": step, "dev_score": sc_val, "noise_scale": noise_scale}, OUT_ROOT / "sharp_best.pt")
            LOG.info("Sharp %d/%d loss=%.4f dist=%.4f psd=%.4f cons=%.4f dev=%.4f best=%.4f (%.0fs)",
                     step, sharp_steps, float(loss.item()), float(distill.item()), float(psd.item()), float(cons.item()),
                     sc_val, best_s, time.monotonic() - t1)


@torch.inference_mode()
def cmd_verify() -> None:
    device = training_device()
    te = _load_split("test")
    n_te = len(te["lead"])
    flow = ReflFlowNet().to(device)
    ck_f = torch.load(OUT_ROOT / "flow_best.pt", map_location=device, weights_only=True)
    flow.load_state_dict(ck_f["model"])
    flow.eval()
    sharp = ReflSharpNet().to(device)
    ck_s = torch.load(OUT_ROOT / "sharp_best.pt", map_location=device, weights_only=True)
    sharp.load_state_dict(ck_s["model"])
    sharp.eval()
    ns = float(ck_f.get("noise_scale", 0.65))

    torch.manual_seed(777)
    preds_flow = np.empty((n_te, TILE, TILE), dtype=np.float32)
    preds_sharp = np.empty((n_te, TILE, TILE), dtype=np.float32)
    for i in range(0, n_te, 16):
        sl = slice(i, min(i + 16, n_te))
        ct = torch.from_numpy(te["cond"][sl].astype(np.float32)).to(device)
        st = torch.from_numpy(te["scalar"][sl].astype(np.float32)).to(device)
        zt = correlated_noise_torch((len(ct), 1, TILE, TILE), device, torch.float32)
        preds_flow[sl] = norm_to_dbz(flow.sample_flow(ct, st, z0=zt, steps=4, noise_scale=ns).squeeze(1))
        preds_sharp[sl] = norm_to_dbz(sharp.sample(ct, st, z0=zt, noise_scale=ns).squeeze(1))

    def _score(arr: np.ndarray) -> dict:
        s_sh, s_ex, s_al = [], [], []
        for i in range(n_te):
            c = te["cond"][i].astype(np.float32)
            dry = (c[1] < 0.015) & (c[2] < 0.05) & (c[4] < 0.09) & (c[5] < 0.04)
            st_i = eval_tile_stats(arr[i], te["target"][i].astype(np.float32), te["valid"][i], dry_mask=dry)
            s_al.append(st_i)
            (s_sh if te["lead"][i] <= 12 else s_ex).append(st_i)
        return {"f01_12": aggregate_tile_stats(s_sh), "f13_60": aggregate_tile_stats(s_ex), "all": aggregate_tile_stats(s_al)}

    report = {
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "n_test_tiles": int(n_te),
        "flow_meta": {"step": int(ck_f.get("step", -1)), "dev_score": float(ck_f.get("dev_score", -1.0)), "noise_scale": ns},
        "sharp_meta": {"step": int(ck_s.get("step", -1)), "dev_score": float(ck_s.get("dev_score", -1.0)), "noise_scale": ns},
        "baseline": _score(te["prior"].astype(np.float32)),
        "refl_flow_4step": _score(preds_flow),
        "refl_sharp_1step": _score(preds_sharp),
    }
    (OUT_ROOT / "verification_2026.json").write_text(json.dumps(report, indent=2) + "\n")

    # Side-by-side visual comparisons with pure OpenCV (3 stormiest F01-F12 + 3 stormiest F13-F60 in test2026)
    wet = np.array([(te["valid"][i] & (te["target"][i] >= 30.0)).sum() for i in range(n_te)])
    pick_sh = sorted([i for i in range(n_te) if te["lead"][i] <= 12], key=lambda i: -wet[i])[:3]
    pick_ex = sorted([i for i in range(n_te) if te["lead"][i] >= 13], key=lambda i: -wet[i])[:3]
    picks = pick_sh + pick_ex
    if picks:
        psz, hdr, pad = 256, 26, 4
        rows_img = []
        for idx in picks:
            v = te["valid"][idx].astype(bool)
            panels = [
                (te["target"][idx].astype(np.float32), f"OBS F{int(te['lead'][idx]):02d} {int(te['day'][idx])}"),
                (te["prior"][idx].astype(np.float32), "Baseline (smooth)"),
                (preds_flow[idx], "ReflFlowNet 4-step"),
                (preds_sharp[idx], "ReflSharpNet 1-step"),
            ]
            row_cells = []
            for arr, label in panels:
                mx = float(np.nanmax(arr[v])) if (v & np.isfinite(arr)).any() else -32.0
                mx_txt = "clr" if mx < MIN_DBZ else f"{mx:.0f}"
                u8 = np.clip(np.nan_to_num(arr, nan=0.0) / 60.0 * 255.0, 0.0, 255.0).astype(np.uint8)
                rgb = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
                echo = v & np.isfinite(arr) & (arr >= MIN_DBZ)
                rgb[~echo] = (34, 26, 22)  # BGR dark slate for clear air
                rgb[~v] = (16, 12, 10)  # BGR darker for outside radar disc
                rgb = cv2.resize(rgb, (psz, psz), interpolation=cv2.INTER_NEAREST)
                header = np.full((hdr, psz, 3), (40, 34, 30), dtype=np.uint8)
                cv2.putText(header, f"{label} [{mx_txt}]", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1, cv2.LINE_AA)
                cell = np.vstack((header, rgb))
                row_cells.append(cell)
            sep = np.full((hdr + psz, pad, 3), (90, 90, 95), dtype=np.uint8)
            row = np.hstack([x for pair in zip(row_cells, [sep] * 4) for x in pair][:-1])
            rows_img.append(row)
        hsep = np.full((pad, rows_img[0].shape[1], 3), (90, 90, 95), dtype=np.uint8)
        canvas = np.vstack([x for pair in zip(rows_img, [hsep] * len(rows_img)) for x in pair][:-1])
        cv2.imwrite(str(OUT_ROOT / "visual_compare_2026.png"), canvas)
    LOG.info("VERIFICATION 2026 DONE:\n%s", json.dumps(report, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("build", "train", "verify", "all"), default="all")
    p.add_argument("--flow-steps", type=int, default=12000)
    p.add_argument("--sharp-steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()
    if args.stage in ("build", "all"):
        cmd_build()
    if args.stage in ("train", "all"):
        cmd_train(args.flow_steps, args.sharp_steps, args.batch_size)
    if args.stage in ("verify", "all"):
        cmd_verify()


if __name__ == "__main__":
    main()
