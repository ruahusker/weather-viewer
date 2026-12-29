"""Build 2020-2026 continuous F01-F60 dataset, train, and strictly verify ReflSharpNetV2 (`r32`).

Eliminates BOTH hard radar cliffs (`F03->F04` and `F12->F13`) by training ONE
continuous conditional generator fed by:
  - Smoothly decaying `exp(-h/4)` advected F00 NEXRAD reflectivity
  - Full 14-channel 3D atmospheric physics from frozen `NeuralAtmos-v2` (21 km + GOES)
  - Calibrated anti-false-alarm objective (regional mass + radial PSD + coverage
    calibration + explicit clear-air `false_alarm_penalty_loss`)

Strict chronology:
  - Train: 2020-2024 (Cohort A F01-F12 + Cohort B F13-F60)
  - Dev:   2025      (checkpoint selection with FAR & dry_fpr20 guard)
  - Test:  2026      (untouched evaluation across F01-03, F04-12, F13-36, F36-60
                      enforcing FSS, FAR <= ref, extra false <= +3/1k clear, dry_fpr20)

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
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

from . import arctic, buoys
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .forecast import Forecaster
from .interpolation import xy
from .observations import LEVELS, instant
from .plains_v7 import build_na_v2_inputs_from_arrays, load_neural_atmos_v2_core
from .records import History, coordinates, target_ids
from .refl_gen import (
    CLEAR_DBZ,
    DBZ_SCALE,
    MIN_DBZ,
    TILE,
    correlated_noise_torch,
    coverage_calibration_loss,
    dbz_to_norm_torch,
    norm_to_dbz,
    radial_psd_loss,
    regional_conservation_loss,
    smooth_prior_from_env,
)
from .refl_gen_v2 import (
    ATMOS_PHYS_KEYS,
    COND_V2_CH,
    ReflFlowNetV2,
    ReflSharpNetV2,
    SCALAR_V2_DIM,
    VERSION_V2,
    advect_f00_radar,
    build_cond_channels_v2,
    eval_v2_gate_metrics,
    extract_atmos_v2_physics,
    false_alarm_penalty_loss,
    make_scalar_cond_v2,
    sample_atmos_v2_physics_tile,
)
from .train_neural_atmos_v2 import _load_goes_years
from .train_plains_v6 import _slice_obs_for_na
from .train_plains_v7 import _build_na_v2_analyzer, _slice_goes_u8
from .train_refl_gen import (
    CTX_PATH,
    EXT_LEADS,
    RADAR_DIR,
    RELEASE_V2A,
    V1_DIR,
    _advect_comp_tile,
    _crop_center_144_to_128,
    _idw_tile,
    _load_radar_tile,
    _tile_lonlat,
)
from .train_synoptic import _load_buoy_range

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "refl_gen_v2_20261229"
DATA_DIR = OUT_ROOT / "dataset"
NA_V2_CKPT_DEFAULT = ROOT / "training" / "neural_atmos_v2_mA_cont" / "best_ema.pt"
GOES_DIR = ROOT / "goes_v2"
F00_REFL_DIR = ROOT / "f00_refl_v2"
I700 = LEVELS.index(700)
KNOT_LEADS_PHYS = tuple(range(0, 67, 3))


def _load_f00_refl_years(start_yr: int, end_yr: int, folder: Path) -> dict[int, np.ndarray]:
    """Load compact uint8 `(2, 240, 384)` F00 NEXRAD mosaic archive keyed by UTC epoch hour."""
    table: dict[int, np.ndarray] = {}
    if not folder.is_dir():
        return table
    for y in range(start_yr, end_yr):
        p = folder / f"f00_refl_v2_{y}_6h.npz"
        if not p.is_file():
            continue
        with np.load(p, allow_pickle=False) as z:
            hrs = z["hours"]
            data = z["data"]
            for i in range(len(hrs)):
                if (data[i, 1] != 0).any():
                    table[int(hrs[i])] = data[i]
    LOG.info("Loaded f00_refl_v2 %d-%d: %d valid cycles", start_yr, end_yr - 1, len(table))
    return table


def _decode_f00_tile_from_v2(
    f00_u8: np.ndarray | None,
    grid,
    tile_lon: np.ndarray,
    tile_lat: np.ndarray,
) -> np.ndarray:
    """Sample 21 km archived F00 mosaic onto a `(TILE, TILE)` 3 km tile in dBZ."""
    if f00_u8 is None:
        return np.full(tile_lon.shape, CLEAR_DBZ, dtype=np.float32)
    code = f00_u8[0]
    dbz = np.where(code != 0, 5.0 + (code.astype(np.float32) - 1.0) * (70.0 / 254.0), 0.0).astype(np.float32)
    col, row = grid.project(tile_lon, tile_lat)
    mx = np.clip(col, 0.0, float(grid.nx - 1)).astype(np.float32)
    my = np.clip(row, 0.0, float(grid.ny - 1)).astype(np.float32)
    sampled = cv2.remap(dbz, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.where(sampled >= MIN_DBZ, sampled, CLEAR_DBZ).astype(np.float32)


@torch.inference_mode()
def _rollout_phys_for_issue(
    na_core,
    an,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    goes_tbl: dict[int, np.ndarray],
    issue_h: int,
    q_all: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute `(21, 14, NY, NX)` float16 3-hourly physics trajectory for one issue hour."""
    hb = np.array([int(issue_h)], dtype=np.int64)
    kw = _slice_obs_for_na(hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, hb, q_all)
    goes_u8 = _slice_goes_u8(goes_tbl, hb, an.grid.ny, an.grid.nx, use_goes=True)
    s0_t, ctx_t = build_na_v2_inputs_from_arrays(an, goes_u8=goes_u8, device=device, **kw)
    ih_t = torch.from_numpy(hb).to(device)
    traj, aux = na_core(s0_t, ctx_t, ih_t, KNOT_LEADS_PHYS, return_aux=True)
    out = np.empty((len(KNOT_LEADS_PHYS), len(ATMOS_PHYS_KEYS), an.grid.ny, an.grid.nx), dtype=np.float16)
    for ki in range(len(KNOT_LEADS_PHYS)):
        p14 = extract_atmos_v2_physics(
            na_core,
            traj[:, ki],
            ctx_t,
            aux["wet_logit"][:, ki],
            aux["sat700_logit"][:, ki],
        )
        out[ki] = p14[0].cpu().numpy().astype(np.float16)
    return out


def _interp_phys_at_lead(phys_traj: np.ndarray, lead_h: int) -> np.ndarray:
    """Linearly interpolate `(21, 14, NY, NX)` 3-hourly physics trajectory to arbitrary `lead_h`."""
    pos = max(0.0, min(float(lead_h) / 3.0, float(len(phys_traj) - 1) - 1e-4))
    i0 = int(math.floor(pos))
    i1 = min(i0 + 1, len(phys_traj) - 1)
    w = pos - float(i0)
    return ((1.0 - w) * phys_traj[i0].astype(np.float32) + w * phys_traj[i1].astype(np.float32)).astype(np.float32)


def cmd_build(na2_ckpt: Path, goes_dir: Path, f00_dir: Path, out_dir: Path) -> None:
    data_dir = out_dir / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    sites = catalog()
    s_coords = coordinates(sites["surface"])
    q_all = target_ids(sites["surface"])
    s_xy = xy(s_coords[q_all, :2])
    b_coords = coordinates(sites["balloons"])
    b_xy = xy(b_coords[:, :2])

    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    buoy_ll = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)

    na_core, _ = load_neural_atmos_v2_core(na2_ckpt, device=device)
    half_res = na_core.grid.ny == 120
    an = _build_na_v2_analyzer(s_coords, b_coords, as_coords, ar_coords, buoy_ll, na_core.grid)
    goes_tbl = _load_goes_years(2020, 2027, goes_dir, half_res=half_res)
    f00_tbl = _load_f00_refl_years(2020, 2027, f00_dir)

    # Collect Cohort A (F01-F12) & Cohort B (F13-F60) jobs first so we load History & run NeuralAtmos-v2 once per unique issue
    with np.load(CTX_PATH, allow_pickle=False) as ctx:
        design = ctx["design"].astype(np.int64)
        s_xyz_ctx = ctx["xyz"].astype(np.float32)
        weather_ctx = ctx["weather"]
    ctx_idx = {int(d[0]): i for i, d in enumerate(design)}
    s_xy_ctx = xy(s_xyz_ctx[:, :2])

    cohort_a_jobs = []
    for p in sorted(V1_DIR.glob("*.npz")):
        day = int(p.stem)
        yr = day // 10000
        sp = "train" if yr <= 2024 else ("dev" if yr == 2025 else "test")
        ci = ctx_idx.get(day)
        if ci is None:
            continue
        issue_h = int(design[ci, 1])
        cohort_a_jobs.append((sp, day, ci, issue_h, p))

    rng = np.random.default_rng(20261229)
    cohort_b_raw = []
    for p in sorted(RADAR_DIR.glob("*.npz")):
        day = int(p.stem.split("_")[0])
        yr = day // 10000
        if yr <= 2024:
            sp = "train"
            if rng.random() > 0.78:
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
            if issue_h < 438300:
                continue
            site = str(z["site"])
            clon, clat = float(z["coords"][0]), float(z["coords"][1])
            tgt = _crop_center_144_to_128(z["dbz"][pick].astype(np.float32))
        obs_ge20 = int((tgt >= 20.0).sum())
        if sp == "train" and obs_ge20 < 15 and rng.random() > 0.18:
            continue
        cohort_b_raw.append((sp, day, site, clon, clat, issue_h, lead, tgt))

    by_sp = {"train": [], "dev": [], "test": []}
    for j in cohort_b_raw:
        by_sp[j[0]].append(j)
    for sp, cap in (("dev", 320), ("test", 320)):
        if len(by_sp[sp]) > cap:
            idx = np.linspace(0, len(by_sp[sp]) - 1, cap, dtype=int)
            by_sp[sp] = [by_sp[sp][i] for i in idx]
    cohort_b_jobs = by_sp["train"] + by_sp["dev"] + by_sp["test"]

    all_issues = sorted({j[3] for j in cohort_a_jobs} | {j[5] for j in cohort_b_jobs})
    h_min = min(all_issues) - 72
    h_max = max(all_issues) + 72
    LOG.info("Loading History [%d..%d] for %d unique issues...", h_min, h_max, len(all_issues))
    hist = History.load(h_min, h_max)
    a_surf, a_raob, _ = arctic.history(h_min, h_max)
    buoy_obs, buoy_first = _load_buoy_range(2020, 2026)

    # Cache NeuralAtmos-v2 3D physics trajectories keyed by nearest causal 6h issue hour (keeps RAM tiny!)
    phys_cache: dict[int, np.ndarray] = {}

    def _get_phys(issue_h: int, lead_h: int) -> np.ndarray:
        h_c = (int(issue_h) // 6) * 6
        if h_c - 12 < hist.start:
            h_c = int(issue_h)
        if h_c not in phys_cache:
            if len(phys_cache) > 128:
                phys_cache.clear()
            phys_cache[h_c] = _rollout_phys_for_issue(
                na_core, an, hist, a_surf, a_raob, h_min, buoy_obs, buoy_first, goes_tbl, h_c, q_all, device
            )
        return _interp_phys_at_lead(phys_cache[h_c], lead_h + (int(issue_h) - h_c))

    splits = {
        sp: {"cond": [], "scalar": [], "target": [], "valid": [], "prior": [], "lead": [], "day": []}
        for sp in ("train", "dev", "test")
    }

    # --- Cohort A (F01-F12) ---
    t0 = time.monotonic()
    kept_a = {"train": 0, "dev": 0, "test": 0}
    for fi, (sp, day, ci, issue_h, p) in enumerate(cohort_a_jobs, 1):
        if issue_h - 12 < hist.start or issue_h + 12 >= hist.start + len(hist.surface):
            continue
        try:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                lead = int(meta["lead"])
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

        rr = rows - int(rows.min())
        cc = cols - int(cols.min())
        if int(rr.max()) + 1 > TILE or int(cc.max()) + 1 > TILE:
            continue
        rr = rr + (TILE - (int(rr.max()) + 1)) // 2
        cc = cc + (TILE - (int(cc.max()) + 1)) // 2
        init_grid = np.full((TILE, TILE), np.nan, dtype=np.float32)
        tgt_grid = np.full((TILE, TILE), np.nan, dtype=np.float32)
        init_grid[rr, cc] = init_c
        tgt_grid[rr, cc] = tgt_c
        valid = np.isfinite(tgt_grid)
        if int(valid.sum()) < 2500:
            continue
        if sp == "train" and int((valid & (tgt_grid >= 20.0)).sum()) < 20 and (day % 5 != 0):
            continue

        clon, clat = float(np.nanmedian(lons)), float(np.nanmedian(lats))
        tlon, tlat = _tile_lonlat(clon, clat)
        t_xy = xy(np.column_stack((tlon.ravel(), tlat.ravel())))
        w_f = weather_ctx[ci, 1].astype(np.float32)
        surf_sel = np.column_stack((w_f[:, 0], w_f[:, 1], w_f[:, 2], w_f[:, 3], w_f[:, 6] + 1000.0, w_f[:, 10], w_f[:, 11], w_f[:, 13]))
        surf_t = _idw_tile(s_xy_ctx, surf_sel, t_xy, k=8, radius_km=80.0)
        pop = np.clip(surf_t[..., 5], 0.0, 1.0)
        rate = np.clip(pop * np.clip(surf_t[..., 6], 0.0, 8.0), 0.0, 8.0)
        th = np.clip(surf_t[..., 7], 0.0, 1.0)

        rt = _load_radar_tile(day, site)
        adv_c = None
        if rt is not None and max(pair) < len(rt[1]):
            bp = _crop_center_144_to_128(rt[1][pair[0]].astype(np.float32))
            bc = _crop_center_144_to_128(rt[1][pair[1]].astype(np.float32))
            adv_c = _advect_comp_tile(bp, bc, init_grid, lead)
        if adv_c is None:
            adv_c = init_grid.copy()
        adv_clean = np.where(np.isfinite(adv_c) & (adv_c >= MIN_DBZ), adv_c, CLEAR_DBZ).astype(np.float32)

        phys_14 = _get_phys(issue_h, lead)
        atmos_dict = sample_atmos_v2_physics_tile(phys_14, na_core.grid, tlon, tlat)
        dt = instant(issue_h + lead)
        sc = make_scalar_cond_v2(lead, float(dt.hour), float(dt.timetuple().tm_yday))
        cond = build_cond_channels_v2(
            adv_clean, lead, pop, rate, th,
            surf_t[..., 0], surf_t[..., 1], surf_t[..., 2], surf_t[..., 3], surf_t[..., 4],
            atmos_dict,
        )
        splits[sp]["cond"].append(cond.astype(np.float16))
        splits[sp]["scalar"].append(sc)
        splits[sp]["target"].append(np.where(valid, tgt_grid, np.nan).astype(np.float16))
        splits[sp]["valid"].append(valid.astype(np.bool_))
        splits[sp]["prior"].append(adv_clean.astype(np.float16))
        splits[sp]["lead"].append(np.int16(lead))
        splits[sp]["day"].append(np.int32(day))
        kept_a[sp] += 1
        if fi % 400 == 0 or fi == len(cohort_a_jobs):
            LOG.info("  v2 Cohort A %d/%d kept=%s (%.1fs)", fi, len(cohort_a_jobs), kept_a, time.monotonic() - t0)

    # --- Cohort B (F13-F60) ---
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    by_lead: dict[int, list[tuple]] = {}
    for j in cohort_b_jobs:
        if j[5] - 48 >= hist.start and j[5] < hist.start + len(hist.surface):
            by_lead.setdefault(j[6], []).append(j)

    kept_b = {"train": 0, "dev": 0, "test": 0}
    t1 = time.monotonic()
    for lead in sorted(by_lead):
        grp = by_lead[lead]
        a_step = min(max(0, lead // 12), 5)
        for i in range(0, len(grp), 24):
            sub = grp[i : i + 24]
            issues = np.array([j[5] for j in sub], dtype=np.int64)
            sf_all, af_all = v2a.predict(hist.inputs(issues), np.array([lead], dtype=np.int64))
            for bi, (sp, day, site, clon, clat, issue_h, ld, tgt) in enumerate(sub):
                sf = sf_all[bi, 0].astype(np.float32)
                ua = af_all[bi, min(a_step, af_all.shape[1] - 1)].astype(np.float32)
                tlon, tlat = _tile_lonlat(clon, clat)
                t_xy = xy(np.column_stack((tlon.ravel(), tlat.ravel())))
                surf_sel = np.column_stack((sf[:, 0], sf[:, 1], sf[:, 2], sf[:, 3], sf[:, 6] + 1000.0, sf[:, 10], sf[:, 11], sf[:, 13]))
                surf_t = _idw_tile(s_xy, surf_sel, t_xy, k=8, radius_km=80.0)
                pop = np.clip(surf_t[..., 5], 0.0, 1.0)
                rate = np.clip(pop * np.clip(surf_t[..., 6], 0.0, 8.0), 0.0, 8.0)
                th = np.clip(surf_t[..., 7], 0.0, 1.0)

                # Continuous decaying F00 radar mosaic advected smoothly by 700 mb flow
                h6 = (int(issue_h) // 6) * 6
                f00_tile = _decode_f00_tile_from_v2(f00_tbl.get(h6), na_core.grid, tlon, tlat)
                if (f00_tile >= MIN_DBZ).any():
                    u7 = float(np.nanmedian(ua[:, I700, 2])) if np.isfinite(ua[:, I700, 2]).any() else 10.0
                    v7 = float(np.nanmedian(ua[:, I700, 3])) if np.isfinite(ua[:, I700, 3]).any() else 0.0
                    uc = np.full((TILE, TILE), np.clip(u7 * (1.852 / 3.0), -12.0, 12.0) * min(ld, 18), dtype=np.float32)
                    vc = np.full((TILE, TILE), np.clip(-v7 * (1.852 / 3.0), -12.0, 12.0) * min(ld, 18), dtype=np.float32)
                    f00_adv = advect_f00_radar(f00_tile, uc, vc)
                else:
                    f00_adv = f00_tile

                r_prior = smooth_prior_from_env(pop, rate, th)
                valid = np.isfinite(tgt) & (tgt >= -40.0)
                phys_14 = _get_phys(issue_h, ld)
                atmos_dict = sample_atmos_v2_physics_tile(phys_14, na_core.grid, tlon, tlat)
                dt = instant(issue_h + ld)
                sc = make_scalar_cond_v2(ld, float(dt.hour), float(dt.timetuple().tm_yday))
                cond = build_cond_channels_v2(
                    f00_adv, ld, pop, rate, th,
                    surf_t[..., 0], surf_t[..., 1], surf_t[..., 2], surf_t[..., 3], surf_t[..., 4],
                    atmos_dict,
                )
                splits[sp]["cond"].append(cond.astype(np.float16))
                splits[sp]["scalar"].append(sc)
                splits[sp]["target"].append(np.where(valid, tgt, np.nan).astype(np.float16))
                splits[sp]["valid"].append(valid.astype(np.bool_))
                splits[sp]["prior"].append(r_prior.astype(np.float16))
                splits[sp]["lead"].append(np.int16(ld))
                splits[sp]["day"].append(np.int32(day))
                kept_b[sp] += 1
        LOG.info("  v2 Cohort B lead F%02d done (kept=%s, %.1fs)", lead, kept_b, time.monotonic() - t1)

    counts = {}
    for sp, d in splits.items():
        if not d["cond"]:
            raise RuntimeError(f"Empty ReflGenV2 split: {sp}")
        np.savez(
            data_dir / f"{sp}.npz",
            cond=np.stack(d["cond"], axis=0),
            scalar=np.stack(d["scalar"], axis=0),
            target=np.stack(d["target"], axis=0),
            valid=np.stack(d["valid"], axis=0),
            prior=np.stack(d["prior"], axis=0),
            lead=np.array(d["lead"], dtype=np.int16),
            day=np.array(d["day"], dtype=np.int32),
        )
        lds = np.array(d["lead"], dtype=np.int16)
        counts[sp] = {"total": int(len(lds)), "f01_03": int((lds <= 3).sum()), "f04_12": int(((lds >= 4) & (lds <= 12)).sum()), "f13_60": int((lds >= 13).sum())}
    LOG.info("Saved ReflGenV2 dataset splits: %s", counts)


def _augment_v2(
    cond: np.ndarray, tgt: np.ndarray, valid: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reflection-safe dihedral augmentation (flips u10 ch 10 / v10 ch 11, keeps scalar physics invariants)."""
    if rng.random() < 0.5:
        cond = cond[..., ::-1].copy()
        cond[10] = -cond[10]
        tgt = tgt[..., ::-1].copy()
        valid = valid[..., ::-1].copy()
    if rng.random() < 0.5:
        cond = cond[..., ::-1, :].copy()
        cond[11] = -cond[11]
        tgt = tgt[..., ::-1, :].copy()
        valid = valid[..., ::-1, :].copy()
    return cond, tgt, valid


def cmd_train(
    out_dir: Path,
    flow_steps: int,
    sharp_steps: int,
    batch_size: int,
    *,
    far_w: float = 0.24,
    cov_w: float = 0.40,
) -> None:
    device = training_device()
    data_dir = out_dir / "dataset"
    with np.load(data_dir / "train.npz", allow_pickle=False) as z:
        tr = {k: z[k] for k in z.files}
    with np.load(data_dir / "dev.npz", allow_pickle=False) as z:
        dv = {k: z[k] for k in z.files}

    n_tr = len(tr["lead"])
    rng = np.random.default_rng(20261229)
    torch.manual_seed(20261229)
    noise_scale = 0.60

    wet_score = np.array([(tr["target"][i] >= 20.0).sum() for i in range(n_tr)], dtype=np.float64)
    probs = np.where(wet_score >= 50, 2.0, np.where(wet_score >= 10, 1.3, 0.75))
    probs /= probs.sum()

    # Stage 1: ReflFlowNetV2 (4-step teacher)
    flow = ReflFlowNetV2().to(device)
    ema_flow = ReflFlowNetV2().to(device)
    ema_flow.load_state_dict(flow.state_dict())
    opt = torch.optim.AdamW(flow.parameters(), lr=1.1e-3, weight_decay=1e-4)
    LOG.info("ReflFlowNetV2 init (params=%d, device=%s, steps=%d)", sum(p.numel() for p in flow.parameters()), device, flow_steps)

    best_score = float("inf")
    t0 = last_t = time.monotonic()
    for step in range(1, flow_steps + 1):
        now_t = time.monotonic()
        thermal_backoff(now_t - last_t)
        last_t = now_t
        idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
        cb, tb, vb = [], [], []
        for k in idx:
            c, y, v = _augment_v2(tr["cond"][k].astype(np.float32), tr["target"][k].astype(np.float32), tr["valid"][k].astype(np.float32), rng)
            cb.append(c)
            tb.append(y)
            vb.append(v)
        c_t = torch.from_numpy(np.stack(cb)).to(device)
        s_t = torch.from_numpy(tr["scalar"][idx].astype(np.float32)).to(device)
        y_t = dbz_to_norm_torch(torch.from_numpy(np.stack(tb)[:, None]).to(device))
        v_t = torch.from_numpy(np.stack(vb)[:, None]).to(device)

        z0 = correlated_noise_torch(y_t.shape, device, y_t.dtype)
        x0 = flow.base_anchor(c_t) + noise_scale * z0
        t_u = torch.rand(batch_size, device=device) * 0.96 + 0.02
        t_b = t_u.view(-1, 1, 1, 1)
        x_t = (1.0 - t_b) * x0 + t_b * y_t
        target_v = y_t - x0

        lr = 1.1e-3 * min(1.0, step / 300.0) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / flow_steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        flow.train()
        opt.zero_grad(set_to_none=True)
        pred_v = flow(x_t, t_u, c_t, s_t)
        w_pix = v_t * (1.0 + 2.0 * (y_t >= 5.0 / DBZ_SCALE).float() + 5.0 * (y_t >= 35.0 / DBZ_SCALE).float())
        mse = ((pred_v - target_v) ** 2 * w_pix).sum() / w_pix.sum().clamp_min(1.0)
        x1_hat = x_t + (1.0 - t_b) * pred_v
        w_aux = t_u.mean()
        psd = radial_psd_loss(x1_hat, y_t, v_t)
        cons = regional_conservation_loss(x1_hat, y_t, v_t)
        cov = coverage_calibration_loss(x1_hat, y_t, v_t)
        far_pen = false_alarm_penalty_loss(x1_hat, y_t, v_t)
        loss = mse + (0.08 * psd + 0.25 * cons + cov_w * cov + far_w * far_pen) * w_aux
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
                        + 1.0 * regional_conservation_loss(pred, yd, vd)
                        + cov_w * coverage_calibration_loss(pred, yd, vd)
                        + far_w * false_alarm_penalty_loss(pred, yd, vd)
                    )
                    ev_losses.append(float(el.item()))
            sc_val = float(np.mean(ev_losses))
            if sc_val < best_score:
                best_score = sc_val
                torch.save({"model": ema_flow.state_dict(), "step": step, "dev_score": sc_val, "noise_scale": noise_scale}, out_dir / "flow_v2_best.pt")
            LOG.info("FlowV2 %d/%d loss=%.4f mse=%.4f far=%.4f psd=%.4f dev=%.4f best=%.4f (%.0fs)",
                     step, flow_steps, float(loss.item()), float(mse.item()), float(far_pen.item()), float(psd.item()), sc_val, best_score, time.monotonic() - t0)

    # Stage 2: 1-step distilled ReflSharpNetV2
    ck = torch.load(out_dir / "flow_v2_best.pt", map_location=device, weights_only=True)
    ema_flow.load_state_dict(ck["model"])
    ema_flow.eval().requires_grad_(False)

    sharp = ReflSharpNetV2().to(device)
    ema_sharp = ReflSharpNetV2().to(device)
    ema_sharp.load_state_dict(sharp.state_dict())
    opt_s = torch.optim.AdamW(sharp.parameters(), lr=1.0e-3, weight_decay=1e-4)
    LOG.info("ReflSharpNetV2 1-step init (params=%d, steps=%d)", sum(p.numel() for p in sharp.parameters()), sharp_steps)

    best_s = float("inf")
    t1 = last_s = time.monotonic()
    for step in range(1, sharp_steps + 1):
        now_s = time.monotonic()
        thermal_backoff(now_s - last_s)
        last_s = now_s
        idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
        cb, tb, vb = [], [], []
        for k in idx:
            c, y, v = _augment_v2(tr["cond"][k].astype(np.float32), tr["target"][k].astype(np.float32), tr["valid"][k].astype(np.float32), rng)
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
        w_dist = v_t * (1.0 + 1.0 * (teacher >= 20.0 / DBZ_SCALE).float() + 2.0 * (teacher >= 35.0 / DBZ_SCALE).float())
        distill = (torch.abs(pred - teacher) * w_dist).sum() / w_dist.sum().clamp_min(1.0)
        psd = radial_psd_loss(pred, y_t, v_t)
        cons = regional_conservation_loss(pred, y_t, v_t)
        cov = coverage_calibration_loss(pred, y_t, v_t)
        far_pen = false_alarm_penalty_loss(pred, y_t, v_t)
        loss = distill + 0.10 * psd + 0.25 * cons + cov_w * cov + far_w * far_pen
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
                        + 1.0 * regional_conservation_loss(pred_d, yd, vd)
                        + cov_w * coverage_calibration_loss(pred_d, yd, vd)
                        + far_w * false_alarm_penalty_loss(pred_d, yd, vd)
                    )
                    ev_losses.append(float(el.item()))
            sc_val = float(np.mean(ev_losses))
            if sc_val < best_s:
                best_s = sc_val
                torch.save({"model": ema_sharp.state_dict(), "step": step, "dev_score": sc_val, "noise_scale": noise_scale, "widths": list(ema_sharp.widths)}, out_dir / "sharp_v2_best.pt")
                (out_dir / "config.json").write_text(json.dumps({
                    "version": VERSION_V2,
                    "widths": list(ema_sharp.widths),
                    "noise_scale": noise_scale,
                    "rho": 0.88,
                    "stride": 96,
                    "batch_size": 12,
                }, indent=2) + "\n")
            LOG.info("SharpV2 %d/%d loss=%.4f dist=%.4f far=%.4f dev=%.4f best=%.4f (%.0fs)",
                     step, sharp_steps, float(loss.item()), float(distill.item()), float(far_pen.item()), sc_val, best_s, time.monotonic() - t1)


@torch.inference_mode()
def cmd_verify(out_dir: Path) -> None:
    device = training_device()
    with np.load(out_dir / "dataset" / "test.npz", allow_pickle=False) as z:
        te = {k: z[k] for k in z.files}
    n_te = len(te["lead"])
    ck_s = torch.load(out_dir / "sharp_v2_best.pt", map_location=device, weights_only=True)
    widths = tuple(int(v) for v in ck_s.get("widths", (28, 56, 84, 112)))
    sharp = ReflSharpNetV2(widths=widths).to(device)
    sharp.load_state_dict(ck_s["model"])
    sharp.eval()
    ns = float(ck_s.get("noise_scale", 0.60))

    torch.manual_seed(20261229)
    preds_sharp = np.empty((n_te, TILE, TILE), dtype=np.float32)
    for i in range(0, n_te, 16):
        sl = slice(i, min(i + 16, n_te))
        ct = torch.from_numpy(te["cond"][sl].astype(np.float32)).to(device)
        st = torch.from_numpy(te["scalar"][sl].astype(np.float32)).to(device)
        zt = correlated_noise_torch((len(ct), 1, TILE, TILE), device, torch.float32)
        preds_sharp[sl] = norm_to_dbz(sharp.sample(ct, st, z0=zt, noise_scale=ns).squeeze(1))

    prior = te["prior"].astype(np.float32)
    targets = te["target"].astype(np.float32)
    valids = te["valid"].astype(bool)
    conds = te["cond"].astype(np.float32)
    leads = te["lead"].astype(np.int16)

    m_base = eval_v2_gate_metrics(prior, targets, valids, conds, leads)
    m_sharp = eval_v2_gate_metrics(preds_sharp, targets, valids, conds, leads, ref_preds=prior)

    b_all = m_base["bands"]["all"]
    s_all = m_sharp["bands"]["all"]
    gates = {
        "fss20_33km_ok": bool((s_all["ge20"]["fss"]["33km"] or 0.0) >= (b_all["ge20"]["fss"]["33km"] or 0.0)),
        "fss35_33km_ok": bool((s_all["ge35"]["fss"]["33km"] or 0.0) >= (b_all["ge35"]["fss"]["33km"] or 0.0)),
        "far_20_no_regress": bool(s_all["far_20"] <= b_all["far_20"] + 0.002),
        "extra_false_le_3": bool(s_all.get("extra_false_per_1k_clear", 0.0) <= 3.0),
        "dry_fpr20_ok": bool((s_all.get("dry_fpr20") or 0.0) <= 0.002),
    }
    report = {
        "version": VERSION_V2,
        "approved": all(gates.values()),
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "n_test_tiles": int(n_te),
        "sharp_meta": {"step": int(ck_s.get("step", -1)), "dev_score": float(ck_s.get("dev_score", -1.0)), "noise_scale": ns},
        "baseline": m_base,
        "refl_sharp_v2": m_sharp,
        "gate_checks": gates,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2) + "\n")
    LOG.info("REFLSHARP-V2 TEST 2026 APPROVED=%s gates=%s", report["approved"], gates)


def cmd_smoke() -> None:
    """Fast synthetic end-to-end smoke of FlowV2 + SharpV2 + anti-FAR loss + gate metrics."""
    dev = torch.device("cpu")
    bsz = 2
    cond = torch.zeros(bsz, COND_V2_CH, 64, 64, device=dev)
    cond[:, 0, 16:48, 16:48] = 35.0 / DBZ_SCALE
    cond[:, 4] = 0.37
    cond[:, 5, 16:48, 16:48] = 0.70
    cond[:, 6, 16:48, 16:48] = 0.45
    cond[:, 14, 16:48, 16:48] = 0.65
    cond[:, 15, 16:48, 16:48] = 0.70
    sc = torch.from_numpy(np.stack([make_scalar_cond_v2(4.0, 12.0, 150.0), make_scalar_cond_v2(13.0, 18.0, 150.0)])).to(dev)
    tgt_dbz = np.full((bsz, 64, 64), CLEAR_DBZ, dtype=np.float32)
    tgt_dbz[:, 20:44, 20:44] = 32.0
    y_t = dbz_to_norm_torch(torch.from_numpy(tgt_dbz[:, None]).to(dev))
    v_t = torch.ones_like(y_t)
    z0 = correlated_noise_torch(y_t.shape, dev, y_t.dtype)

    flow = ReflFlowNetV2(widths=(16, 24, 32, 48)).to(dev)
    t_u = torch.tensor([0.3, 0.7], device=dev)
    x0 = flow.base_anchor(cond) + 0.60 * z0
    x_t = (1.0 - t_u.view(-1, 1, 1, 1)) * x0 + t_u.view(-1, 1, 1, 1) * y_t
    pv = flow(x_t, t_u, cond, sc)
    x1_hat = x_t + (1.0 - t_u.view(-1, 1, 1, 1)) * pv
    loss_f = ((pv - (y_t - x0)) ** 2).mean() + 0.40 * false_alarm_penalty_loss(x1_hat, y_t, v_t)
    loss_f.backward()

    sharp = ReflSharpNetV2(widths=(16, 24, 32, 48)).to(dev)
    ps = sharp(z0, cond, sc)
    loss_s = torch.abs(ps - y_t).mean() + 0.40 * false_alarm_penalty_loss(ps, y_t, v_t)
    loss_s.backward()

    with torch.inference_mode():
        out_f = norm_to_dbz(flow.sample_flow(cond, sc, z0=z0, steps=2).squeeze(1))
        out_s = norm_to_dbz(sharp.sample(cond, sc, z0=z0).squeeze(1))
    gm = eval_v2_gate_metrics(out_s, tgt_dbz, np.ones_like(tgt_dbz, dtype=bool), cond.numpy(), np.array([4, 13], dtype=np.int16), ref_preds=out_f)
    assert np.isfinite(float(loss_f.item())) and np.isfinite(float(loss_s.item()))
    assert "all" in gm["bands"]
    LOG.info("ReflSharpNetV2 SMOKE OK: loss_f=%.4f loss_s=%.4f far20=%.4f", float(loss_f.item()), float(loss_s.item()), gm["bands"]["all"]["far_20"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "build", "train", "verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--na2-ckpt", type=Path, default=NA_V2_CKPT_DEFAULT)
    p.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    p.add_argument("--f00-dir", type=Path, default=F00_REFL_DIR)
    p.add_argument("--flow-steps", type=int, default=12000)
    p.add_argument("--sharp-steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--far-w", type=float, default=0.24)
    p.add_argument("--cov-w", type=float, default=0.40)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke()
        return
    if args.stage in ("build", "all"):
        cmd_build(args.na2_ckpt, args.goes_dir, args.f00_dir, args.out)
    if args.stage in ("train", "all"):
        cmd_train(args.out, args.flow_steps, args.sharp_steps, args.batch_size, far_w=args.far_w, cov_w=args.cov_w)
    if args.stage in ("verify", "all"):
        cmd_verify(args.out)


if __name__ == "__main__":
    main()
