"""Build tile-matched 2020-2026 F01-F60 dataset, train, and strictly verify ReflSharpNetV3.

Upgrades `train_refl_gen_v2.py` with:
  - Frozen `NeuralAtmos-v3` 1h/3h dual-rate 3D physics (`F00..F18` at 1h,
    `F21..F66` at 3h; 38 ocean buoys, raw GOES ABI, F00 NEXRAD, NOAA-20/21 ATMS).
  - Offshore-capable pure-3D synoptic reflectivity anchor (`marshall_palmer_anchor_v3`)
    so Pacific NW & East Coast offshore storms stay crisp while dry air stays -32 dBZ.
  - Exact tile-for-tile matched `train/dev/test` splits (`1772 / 659 / 659`) with
    `refl_gen_v2_20261229/dataset/` so head-to-head untouched-2026 verification
    directly compares `ReflSharpNetV3` against live `fart-refl-gen-v2`.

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

import numpy as np
import torch

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .forecast import Forecaster
from .interpolation import xy
from .observations import LEVELS, instant
from .plains_v8 import (
    build_na_v3_inputs_from_arrays,
    load_neural_atmos_v3_core,
)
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
    ReflSharpNetV2,
    advect_f00_radar,
    build_cond_channels_v2,
    eval_v2_gate_metrics,
    extract_atmos_v2_physics,
    false_alarm_penalty_loss,
    make_scalar_cond_v2,
    sample_atmos_v2_physics_tile,
)
from .refl_gen_v3 import (
    KNOT_LEADS_PHYS_V3,
    ReflFlowNetV3,
    ReflSharpNetV3,
    VERSION_V3,
    interp_phys_knots,
    marshall_palmer_anchor_v3,
)
from .train_neural_atmos_v2 import _load_goes_years
from .train_neural_atmos_v3 import _load_atms_years, _load_f00_refl_years
from .train_plains_v7 import _build_na_v2_analyzer, _slice_goes_u8
from .train_plains_v8 import (
    _buoy_coords_38,
    _load_buoy_range_38,
    _slice_obs_for_na_v3,
    _slice_sensor_u8,
)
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
from .train_refl_gen_v2 import _augment_v2, _decode_f00_tile_from_v2

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "refl_gen_v3_20261230"
NA_V3_CKPT_DEFAULT = ROOT / "training" / "neural_atmos_v3_mA_20261229" / "best_ema.pt"
V2_CKPT_DEFAULT = ROOT / "training" / "refl_gen_v2_mp_20261229" / "sharp_v2_best.pt"
V2_DEV_DEFAULT = ROOT / "training" / "refl_gen_v2_20261229" / "dataset" / "dev.npz"
V2_TEST_DEFAULT = ROOT / "training" / "refl_gen_v2_20261229" / "dataset" / "test.npz"
GOES_DIR = ROOT / "goes_v2"
F00_REFL_DIR = ROOT / "f00_refl_v2"
ATMS_DIR = ROOT / "atms_v2"
I700 = LEVELS.index(700)


@torch.inference_mode()
def _rollout_phys_for_issue_v3(
    na_core,
    an,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs_38: np.ndarray,
    buoy_first: int,
    goes_tbl: dict[int, np.ndarray],
    refl_tbl: dict[int, np.ndarray],
    atms_tbl: dict[int, np.ndarray],
    issue_h: int,
    q_all: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute `(35, 14, NY, NX)` float16 1h/3h physics trajectory from `NeuralAtmos-v3`."""
    ny, nx = an.grid.ny, an.grid.nx
    hb = np.array([int(issue_h)], dtype=np.int64)
    kw = _slice_obs_for_na_v3(hist, a_surf, a_raob, s_lo, buoy_obs_38, buoy_first, hb, q_all)
    goes_u8 = _slice_goes_u8(goes_tbl, hb, ny, nx, use_goes=True)
    refl_u8 = _slice_sensor_u8(refl_tbl, hb, 2, ny, nx, enabled=True)
    atms_u8 = _slice_sensor_u8(atms_tbl, hb, 6, ny, nx, enabled=True)
    s0_t, ctx_t = build_na_v3_inputs_from_arrays(
        an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw
    )
    ih_t = torch.from_numpy(hb).to(device)
    traj, aux = na_core(
        s0_t, ctx_t, ih_t, KNOT_LEADS_PHYS_V3, short_1h_until=18, return_aux=True
    )
    out = np.empty((len(KNOT_LEADS_PHYS_V3), len(ATMOS_PHYS_KEYS), ny, nx), dtype=np.float16)
    for ki in range(len(KNOT_LEADS_PHYS_V3)):
        p14 = extract_atmos_v2_physics(
            na_core,
            traj[:, ki],
            ctx_t,
            aux["wet_logit"][:, ki],
            aux["sat700_logit"][:, ki],
        )
        out[ki] = p14[0].cpu().numpy().astype(np.float16)
    return out


def cmd_build(
    na3_ckpt: Path,
    goes_dir: Path,
    f00_dir: Path,
    atms_dir: Path,
    out_dir: Path,
) -> None:
    data_dir = out_dir / "dataset"
    data_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    sites = catalog()
    s_coords = coordinates(sites["surface"])
    q_all = target_ids(sites["surface"])
    s_xy = xy(s_coords[q_all, :2])
    b_coords = coordinates(sites["balloons"])

    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    buoy_ll_38 = _buoy_coords_38()

    na_core, _ = load_neural_atmos_v3_core(na3_ckpt, device=device)
    half_res = na_core.grid.ny == 120
    an = _build_na_v2_analyzer(s_coords, b_coords, as_coords, ar_coords, buoy_ll_38, na_core.grid)
    goes_tbl = _load_goes_years(2020, 2027, goes_dir, half_res=half_res)
    f00_tbl = _load_f00_refl_years(2020, 2027, f00_dir, half_res=half_res)
    atms_tbl = _load_atms_years(2020, 2027, atms_dir, half_res=half_res)

    # Exact same Cohort A & Cohort B selection RNG & filtering as train_refl_gen_v2.py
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
    buoy_obs_38, _, buoy_first = _load_buoy_range_38(2020, 2026)

    phys_cache: dict[int, np.ndarray] = {}

    def _get_phys(issue_h: int, lead_h: int) -> np.ndarray:
        h_c = (int(issue_h) // 6) * 6
        if h_c - 12 < hist.start:
            h_c = int(issue_h)
        if h_c not in phys_cache:
            if len(phys_cache) > 96:
                phys_cache.clear()
            phys_cache[h_c] = _rollout_phys_for_issue_v3(
                na_core, an, hist, a_surf, a_raob, h_min,
                buoy_obs_38, buoy_first, goes_tbl, f00_tbl, atms_tbl,
                h_c, q_all, device,
            )
        return interp_phys_knots(phys_cache[h_c], KNOT_LEADS_PHYS_V3, float(lead_h + (int(issue_h) - h_c)))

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
            LOG.info("  v3 Cohort A %d/%d kept=%s (%.1fs)", fi, len(cohort_a_jobs), kept_a, time.monotonic() - t0)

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
        LOG.info("  v3 Cohort B lead F%02d done (kept=%s, %.1fs)", lead, kept_b, time.monotonic() - t1)

    counts = {}
    for sp, d in splits.items():
        if not d["cond"]:
            raise RuntimeError(f"Empty ReflGenV3 split: {sp}")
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
        counts[sp] = {
            "total": int(len(lds)),
            "f01_03": int((lds <= 3).sum()),
            "f04_12": int(((lds >= 4) & (lds <= 12)).sum()),
            "f13_60": int((lds >= 13).sum()),
        }
    LOG.info("Saved ReflGenV3 dataset splits: %s", counts)


@torch.inference_mode()
def _eval_dev_fss_far(
    model,
    dv: dict[str, np.ndarray],
    device: torch.device,
    *,
    is_flow: bool,
    noise_scale: float,
    v2_dev_far20: float,
    v2_dev_fp1k: float,
    batch_size: int = 16,
    max_n: int | None = None,
) -> tuple[float, dict]:
    """Deterministic higher-is-better 2025-dev FSS/FAR/fp1k selection objective."""
    n_all = len(dv["lead"])
    if max_n is not None and max_n < n_all:
        idx = np.linspace(0, n_all - 1, max_n, dtype=int)
    else:
        idx = np.arange(n_all, dtype=int)
    n_ev = len(idx)
    preds = np.empty((n_ev, TILE, TILE), dtype=np.float32)
    conds = dv["cond"][idx].astype(np.float32)
    scalars = dv["scalar"][idx].astype(np.float32)
    targets = dv["target"][idx].astype(np.float32)
    valids = dv["valid"][idx].astype(bool)
    leads = dv["lead"][idx].astype(np.int16)

    torch.manual_seed(20261230)
    was_training = model.training
    model.eval()
    for i in range(0, n_ev, batch_size):
        sl = slice(i, min(i + batch_size, n_ev))
        cd = torch.from_numpy(conds[sl]).to(device)
        sd = torch.from_numpy(scalars[sl]).to(device)
        zd = correlated_noise_torch((len(cd), 1, TILE, TILE), device, torch.float32)
        if is_flow:
            out = model.sample_flow(cd, sd, z0=zd, steps=4, noise_scale=noise_scale)
        else:
            out = model.sample(cd, sd, z0=zd, noise_scale=noise_scale)
        preds[sl] = norm_to_dbz(out.squeeze(1))
    if was_training:
        model.train()

    gm = eval_v2_gate_metrics(preds, targets, valids, conds, leads)
    a = gm["bands"]["all"]
    fss20 = float(a["ge20"]["fss"]["33km"] or 0.0)
    fss35 = float(a["ge35"]["fss"]["33km"] or 0.0)
    far20 = float(a["far_20"])
    fp1k = float(a["false_per_1k_clear"])
    dry = float(a.get("dry_fpr20") or 0.0)
    score = (
        fss20
        + 0.70 * fss35
        - 1.50 * max(0.0, far20 - float(v2_dev_far20))
        - 0.04 * max(0.0, fp1k - float(v2_dev_fp1k))
        - 5.00 * max(0.0, dry - 0.001)
    )
    return float(score), {
        "n": int(n_ev),
        "fss20": round(fss20, 4),
        "fss35": round(fss35, 4),
        "far20": round(far20, 4),
        "fp1k": round(fp1k, 2),
        "dry": round(dry, 5),
    }


def cmd_train(
    out_dir: Path,
    flow_steps: int,
    sharp_steps: int,
    batch_size: int,
    *,
    far_w: float = 0.18,
    cov_w: float = 0.40,
    v2_ckpt: Path = V2_CKPT_DEFAULT,
    v2_dev: Path = V2_DEV_DEFAULT,
    flow_ckpt: Path | None = None,
) -> None:
    device = training_device()
    data_dir = out_dir / "dataset"
    with np.load(data_dir / "train.npz", allow_pickle=False) as z:
        tr = {k: z[k] for k in z.files}
    with np.load(data_dir / "dev.npz", allow_pickle=False) as z:
        dv = {k: z[k] for k in z.files}

    v2_dev_far20, v2_dev_fp1k = 0.75, 13.0
    if v2_ckpt.is_file() and v2_dev.is_file():
        with np.load(v2_dev, allow_pickle=False) as z:
            dv_v2 = {k: z[k] for k in z.files}
        ck_ref = torch.load(v2_ckpt, map_location=device, weights_only=True)
        w_ref = tuple(int(v) for v in ck_ref.get("widths", (28, 56, 84, 112)))
        ref_m = ReflSharpNetV2(widths=w_ref).to(device)
        ref_m.load_state_dict(ck_ref["model"])
        ref_m.eval()
        ns_ref = float(ck_ref.get("noise_scale", 0.60))
        ref_sc, ref_info = _eval_dev_fss_far(
            ref_m, dv_v2, device, is_flow=False, noise_scale=ns_ref,
            v2_dev_far20=0.75, v2_dev_fp1k=13.0, batch_size=batch_size,
        )
        v2_dev_far20 = float(ref_info["far20"])
        v2_dev_fp1k = float(ref_info["fp1k"])
        LOG.info(
            "V2 2025-dev ref (n=%d): fss20=%.4f fss35=%.4f far20=%.4f fp1k=%.2f dry=%.5f (raw_sc=%.4f)",
            ref_info["n"], ref_info["fss20"], ref_info["fss35"],
            v2_dev_far20, v2_dev_fp1k, ref_info["dry"], ref_sc,
        )
        del ref_m, dv_v2
    else:
        LOG.warning("V2 dev ref unavailable (ckpt=%s dev=%s); using fallback far20=%.2f fp1k=%.1f",
                    v2_ckpt, v2_dev, v2_dev_far20, v2_dev_fp1k)

    n_tr = len(tr["lead"])
    rng = np.random.default_rng(20261230)
    torch.manual_seed(20261230)
    noise_scale = 0.60

    wet_score = np.array([(tr["target"][i] >= 20.0).sum() for i in range(n_tr)], dtype=np.float64)
    probs = np.where(wet_score >= 50, 2.0, np.where(wet_score >= 10, 1.3, 0.75))
    probs /= probs.sum()

    # Stage 1: ReflFlowNetV3 (4-step teacher) — reuse existing checkpoint when provided
    ema_flow = ReflFlowNetV3().to(device)
    if flow_ckpt is not None and flow_ckpt.is_file():
        ck = torch.load(flow_ckpt, map_location=device, weights_only=True)
        ema_flow.load_state_dict(ck["model"])
        ema_flow.eval().requires_grad_(False)
        LOG.info(
            "Reusing FlowV3 teacher from %s (step=%s, dev_score=%s)",
            flow_ckpt, ck.get("step", "?"), ck.get("dev_score", "?"),
        )
    else:
        flow = ReflFlowNetV3().to(device)
        ema_flow.load_state_dict(flow.state_dict())
        opt = torch.optim.AdamW(flow.parameters(), lr=1.1e-3, weight_decay=1e-4)
        LOG.info(
            "ReflFlowNetV3 init (params=%d, device=%s, steps=%d, far_w=%.3f, cov_w=%.3f)",
            sum(p.numel() for p in flow.parameters()), device, flow_steps, far_w, cov_w,
        )

        best_score = float("inf")
        t0 = last_t = time.monotonic()
        for step in range(1, flow_steps + 1):
            now_t = time.monotonic()
            thermal_backoff(now_t - last_t)
            last_t = now_t
            idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
            cb, tb, vb = [], [], []
            for k in idx:
                c, y, v = _augment_v2(
                    tr["cond"][k].astype(np.float32),
                    tr["target"][k].astype(np.float32),
                    tr["valid"][k].astype(np.float32),
                    rng,
                )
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
                if not math.isfinite(sc_val):
                    raise RuntimeError(f"Non-finite FlowV3 dev score at step {step}")
                if sc_val < best_score:
                    best_score = sc_val
                    torch.save(
                        {"model": ema_flow.state_dict(), "step": step, "dev_score": sc_val, "noise_scale": noise_scale},
                        out_dir / "flow_v3_best.pt",
                    )
                LOG.info(
                    "FlowV3 %d/%d loss=%.4f mse=%.4f far=%.4f psd=%.4f dev=%.4f best=%.4f (%.0fs)",
                    step, flow_steps, float(loss.item()), float(mse.item()), float(far_pen.item()), float(psd.item()),
                    sc_val, best_score, time.monotonic() - t0,
                )

        ck = torch.load(out_dir / "flow_v3_best.pt", map_location=device, weights_only=True)
        ema_flow.load_state_dict(ck["model"])
        ema_flow.eval().requires_grad_(False)

    # Stage 2: 1-step distilled ReflSharpNetV3

    sharp = ReflSharpNetV3().to(device)
    ema_sharp = ReflSharpNetV3().to(device)
    ema_sharp.load_state_dict(sharp.state_dict())
    opt_s = torch.optim.AdamW(sharp.parameters(), lr=1.0e-3, weight_decay=1e-4)
    LOG.info("ReflSharpNetV3 1-step init (params=%d, steps=%d)", sum(p.numel() for p in sharp.parameters()), sharp_steps)

    best_s = float("-inf")
    t1 = last_s = time.monotonic()
    for step in range(1, sharp_steps + 1):
        now_s = time.monotonic()
        thermal_backoff(now_s - last_s)
        last_s = now_s
        idx = rng.choice(n_tr, size=batch_size, replace=True, p=probs)
        cb, tb, vb = [], [], []
        for k in idx:
            c, y, v = _augment_v2(
                tr["cond"][k].astype(np.float32),
                tr["target"][k].astype(np.float32),
                tr["valid"][k].astype(np.float32),
                rng,
            )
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

        if step == 1 or (step >= 1000 and step % 500 == 0) or step == sharp_steps:
            sc_val, ev_info = _eval_dev_fss_far(
                ema_sharp, dv, device, is_flow=False, noise_scale=noise_scale,
                v2_dev_far20=v2_dev_far20, v2_dev_fp1k=v2_dev_fp1k,
                batch_size=batch_size, max_n=None,
            )
            if not math.isfinite(sc_val):
                raise RuntimeError(f"Non-finite SharpV3 dev score at step {step}")
            if sc_val > best_s:
                best_s = sc_val
                torch.save(
                    {
                        "model": ema_sharp.state_dict(),
                        "step": step,
                        "dev_score": sc_val,
                        "dev_metrics": ev_info,
                        "noise_scale": noise_scale,
                        "widths": list(ema_sharp.widths),
                    },
                    out_dir / "sharp_v3_best.pt",
                )
                (out_dir / "config.json").write_text(
                    json.dumps(
                        {
                            "version": VERSION_V3,
                            "widths": list(ema_sharp.widths),
                            "noise_scale": noise_scale,
                            "rho": 0.88,
                            "stride": 96,
                            "batch_size": 12,
                            "knot_leads": list(KNOT_LEADS_PHYS_V3),
                        },
                        indent=2,
                    )
                    + "\n"
                )
            LOG.info(
                "SharpV3 %d/%d loss=%.4f dist=%.4f far=%.4f fss20=%.4f fss35=%.4f far20=%.4f fp1k=%.2f dry=%.5f dev=%.4f best=%.4f (%.0fs)",
                step, sharp_steps, float(loss.item()), float(distill.item()), float(far_pen.item()),
                ev_info["fss20"], ev_info["fss35"], ev_info["far20"], ev_info["fp1k"], ev_info["dry"],
                sc_val, best_s, time.monotonic() - t1,
            )


@torch.inference_mode()
def cmd_verify(out_dir: Path, v2_ckpt: Path, v2_test: Path) -> None:
    device = training_device()
    with np.load(out_dir / "dataset" / "test.npz", allow_pickle=False) as z:
        te = {k: z[k] for k in z.files}
    with np.load(v2_test, allow_pickle=False) as z:
        te_v2 = {k: z[k] for k in z.files}

    if not (np.array_equal(te["lead"], te_v2["lead"]) and np.array_equal(te["day"], te_v2["day"])):
        raise ValueError(
            f"Tile mismatch vs v2 test set: v3={len(te['lead'])} v2={len(te_v2['lead'])}"
        )

    n_te = len(te["lead"])
    ck_v3 = torch.load(out_dir / "sharp_v3_best.pt", map_location=device, weights_only=True)
    w_v3 = tuple(int(v) for v in ck_v3.get("widths", (28, 56, 84, 112)))
    sharp_v3 = ReflSharpNetV3(widths=w_v3).to(device)
    sharp_v3.load_state_dict(ck_v3["model"])
    sharp_v3.eval()
    ns_v3 = float(ck_v3.get("noise_scale", 0.60))

    ck_v2 = torch.load(v2_ckpt, map_location=device, weights_only=True)
    w_v2 = tuple(int(v) for v in ck_v2.get("widths", (28, 56, 84, 112)))
    sharp_v2 = ReflSharpNetV2(widths=w_v2).to(device)
    sharp_v2.load_state_dict(ck_v2["model"])
    sharp_v2.eval()
    ns_v2 = float(ck_v2.get("noise_scale", 0.60))

    torch.manual_seed(20261229)
    preds_v3 = np.empty((n_te, TILE, TILE), dtype=np.float32)
    for i in range(0, n_te, 16):
        sl = slice(i, min(i + 16, n_te))
        ct = torch.from_numpy(te["cond"][sl].astype(np.float32)).to(device)
        st = torch.from_numpy(te["scalar"][sl].astype(np.float32)).to(device)
        zt = correlated_noise_torch((len(ct), 1, TILE, TILE), device, torch.float32)
        preds_v3[sl] = norm_to_dbz(sharp_v3.sample(ct, st, z0=zt, noise_scale=ns_v3).squeeze(1))

    torch.manual_seed(20261229)
    preds_v2 = np.empty((n_te, TILE, TILE), dtype=np.float32)
    for i in range(0, n_te, 16):
        sl = slice(i, min(i + 16, n_te))
        ct = torch.from_numpy(te_v2["cond"][sl].astype(np.float32)).to(device)
        st = torch.from_numpy(te_v2["scalar"][sl].astype(np.float32)).to(device)
        zt = correlated_noise_torch((len(ct), 1, TILE, TILE), device, torch.float32)
        preds_v2[sl] = norm_to_dbz(sharp_v2.sample(ct, st, z0=zt, noise_scale=ns_v2).squeeze(1))

    prior = te["prior"].astype(np.float32)
    targets = te["target"].astype(np.float32)
    valids = te["valid"].astype(bool)
    conds = te["cond"].astype(np.float32)
    leads = te["lead"].astype(np.int16)

    m_base = eval_v2_gate_metrics(prior, targets, valids, conds, leads)
    m_v2 = eval_v2_gate_metrics(preds_v2, targets, valids, te_v2["cond"].astype(np.float32), leads, ref_preds=prior)
    m_v3_vs_v2 = eval_v2_gate_metrics(preds_v3, targets, valids, conds, leads, ref_preds=preds_v2)
    m_v3_vs_prior = eval_v2_gate_metrics(preds_v3, targets, valids, conds, leads, ref_preds=prior)

    head_to_head: dict[str, dict] = {}
    for bname in ("f01_03", "f04_12", "f01_12", "f13_36", "f36_60", "f13_60", "all"):
        if bname not in m_v2["bands"] or bname not in m_v3_vs_v2["bands"]:
            continue
        r = m_v2["bands"][bname]
        c = m_v3_vs_v2["bands"][bname]
        v2_20 = r["ge20"]["fss"]["33km"] or 0.0
        v3_20 = c["ge20"]["fss"]["33km"] or 0.0
        v2_35 = r["ge35"]["fss"]["33km"] or 0.0
        v3_35 = c["ge35"]["fss"]["33km"] or 0.0
        head_to_head[bname] = {
            "v2_ge20": v2_20,
            "v3_ge20": v3_20,
            "d_ge20": round(v3_20 - v2_20, 4),
            "v2_ge35": v2_35,
            "v3_ge35": v3_35,
            "d_ge35": round(v3_35 - v2_35, 4),
            "v2_far20": r["far_20"],
            "v3_far20": c["far_20"],
            "v2_fp1k": r["false_per_1k_clear"],
            "v3_fp1k": c["false_per_1k_clear"],
            "d_fp1k": c.get("extra_false_per_1k_clear", 0.0),
            "dry_fpr20": c.get("dry_fpr20", 0.0),
        }

    r_all = m_v2["bands"]["all"]
    s_all = m_v3_vs_v2["bands"]["all"]
    gates = {
        "fss20_33km_ok": bool((s_all["ge20"]["fss"]["33km"] or 0.0) >= (r_all["ge20"]["fss"]["33km"] or 0.0)),
        "fss35_33km_ok": bool((s_all["ge35"]["fss"]["33km"] or 0.0) >= (r_all["ge35"]["fss"]["33km"] or 0.0)),
        "far_20_no_regress": bool(s_all["far_20"] <= r_all["far_20"] + 0.002),
        "extra_false_le_1": bool(s_all.get("extra_false_per_1k_clear", 0.0) <= 1.0),
        "dry_fpr20_ok": bool((s_all.get("dry_fpr20") or 0.0) <= 0.002),
    }
    report = {
        "version": VERSION_V3,
        "approved": all(gates.values()),
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "n_test_tiles": int(n_te),
        "v2_ckpt": str(v2_ckpt),
        "v3_meta": {
            "step": int(ck_v3.get("step", -1)),
            "dev_score": float(ck_v3.get("dev_score", -1.0)),
            "noise_scale": ns_v3,
        },
        "head_to_head_vs_v2": head_to_head,
        "continuity": m_v3_vs_v2["continuity"],
        "gate_checks": gates,
        "baseline": m_base,
        "refl_sharp_v2": m_v2,
        "refl_sharp_v3_vs_v2": m_v3_vs_v2,
        "refl_sharp_v3_vs_prior": m_v3_vs_prior,
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2) + "\n")
    LOG.info("REFLSHARP-V3 TEST 2026 APPROVED=%s gates=%s", report["approved"], gates)
    LOG.info("H2H ALL vs V2: %s", head_to_head.get("all"))


def cmd_smoke() -> None:
    """Fast CPU smoke verifying V3 models, offshore 3D anchor, knot interp, and gate metrics."""
    dev = torch.device("cpu")
    bsz = 2

    # 1. Verify interp_phys_knots exactness on 1h knots and linear interp on 3h knots
    p_traj = np.stack([np.full((14, 4, 4), float(h), dtype=np.float16) for h in KNOT_LEADS_PHYS_V3], axis=0)
    assert np.allclose(interp_phys_knots(p_traj, KNOT_LEADS_PHYS_V3, 7.0), 7.0)
    assert np.allclose(interp_phys_knots(p_traj, KNOT_LEADS_PHYS_V3, 18.0), 18.0)
    assert np.allclose(interp_phys_knots(p_traj, KNOT_LEADS_PHYS_V3, 22.0), 22.0)

    # 2. Verify offshore synoptic anchor: dry air -> 0.0, strong offshore 3D forcing (pop=0, rate=0) -> > 0
    c_anc = torch.zeros(2, COND_V2_CH, 16, 16, device=dev)
    c_anc[1, 14] = 0.85  # wet_logit_p
    c_anc[1, 15] = 0.90  # sat700_p85
    c_anc[1, 20] = 0.60  # mfc_850
    c_anc[1, 21] = 0.40  # fronto_850
    anc_out = marshall_palmer_anchor_v3(c_anc)
    assert float(anc_out[0].max().item()) == 0.0, "Dry air must produce exact zero anchor"
    assert float(anc_out[1].min().item()) > (15.0 / DBZ_SCALE), "Strong offshore 3D forcing must produce positive dBZ anchor"

    # 3. Verify FlowV3 + SharpV3 train step + sample + eval metrics
    cond = torch.zeros(bsz, COND_V2_CH, 64, 64, device=dev)
    cond[:, 0, 16:48, 16:48] = 35.0 / DBZ_SCALE
    cond[:, 4] = 0.37
    cond[:, 5, 16:48, 16:48] = 0.70
    cond[:, 6, 16:48, 16:48] = 0.45
    cond[:, 14, 16:48, 16:48] = 0.65
    cond[:, 15, 16:48, 16:48] = 0.70
    sc = torch.from_numpy(
        np.stack([make_scalar_cond_v2(4.0, 12.0, 150.0), make_scalar_cond_v2(13.0, 18.0, 150.0)])
    ).to(dev)
    tgt_dbz = np.full((bsz, 64, 64), CLEAR_DBZ, dtype=np.float32)
    tgt_dbz[:, 20:44, 20:44] = 32.0
    y_t = dbz_to_norm_torch(torch.from_numpy(tgt_dbz[:, None]).to(dev))
    v_t = torch.ones_like(y_t)
    z0 = correlated_noise_torch(y_t.shape, dev, y_t.dtype)

    flow = ReflFlowNetV3(widths=(16, 24, 32, 48)).to(dev)
    t_u = torch.tensor([0.3, 0.7], device=dev)
    x0 = flow.base_anchor(cond) + 0.60 * z0
    x_t = (1.0 - t_u.view(-1, 1, 1, 1)) * x0 + t_u.view(-1, 1, 1, 1) * y_t
    pv = flow(x_t, t_u, cond, sc)
    x1_hat = x_t + (1.0 - t_u.view(-1, 1, 1, 1)) * pv
    loss_f = ((pv - (y_t - x0)) ** 2).mean() + 0.40 * false_alarm_penalty_loss(x1_hat, y_t, v_t)
    loss_f.backward()

    sharp = ReflSharpNetV3(widths=(16, 24, 32, 48)).to(dev)
    ps = sharp(z0, cond, sc)
    loss_s = torch.abs(ps - y_t).mean() + 0.40 * false_alarm_penalty_loss(ps, y_t, v_t)
    loss_s.backward()

    with torch.inference_mode():
        out_f = norm_to_dbz(flow.sample_flow(cond, sc, z0=z0, steps=2).squeeze(1))
        out_s = norm_to_dbz(sharp.sample(cond, sc, z0=z0).squeeze(1))
    gm = eval_v2_gate_metrics(
        out_s, tgt_dbz, np.ones_like(tgt_dbz, dtype=bool), cond.numpy(), np.array([4, 13], dtype=np.int16), ref_preds=out_f
    )
    assert np.isfinite(float(loss_f.item())) and np.isfinite(float(loss_s.item()))
    assert "all" in gm["bands"]
    LOG.info(
        "ReflSharpNetV3 SMOKE OK: anc_offshore=%.1fdBZ loss_f=%.4f loss_s=%.4f far20=%.4f",
        float(anc_out[1].mean().item() * DBZ_SCALE),
        float(loss_f.item()),
        float(loss_s.item()),
        gm["bands"]["all"]["far_20"],
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "build", "train", "verify", "train_verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--na3-ckpt", type=Path, default=NA_V3_CKPT_DEFAULT)
    p.add_argument("--v2-ckpt", type=Path, default=V2_CKPT_DEFAULT)
    p.add_argument("--v2-dev", type=Path, default=V2_DEV_DEFAULT)
    p.add_argument("--v2-test", type=Path, default=V2_TEST_DEFAULT)
    p.add_argument("--flow-ckpt", type=Path, default=None)
    p.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    p.add_argument("--f00-dir", type=Path, default=F00_REFL_DIR)
    p.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    p.add_argument("--flow-steps", type=int, default=12000)
    p.add_argument("--sharp-steps", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--far-w", type=float, default=0.18)
    p.add_argument("--cov-w", type=float, default=0.40)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke()
        return
    if args.stage in ("build", "all"):
        cmd_build(args.na3_ckpt, args.goes_dir, args.f00_dir, args.atms_dir, args.out)
    if args.stage in ("train", "train_verify", "all"):
        cmd_train(
            args.out, args.flow_steps, args.sharp_steps, args.batch_size,
            far_w=args.far_w, cov_w=args.cov_w, v2_ckpt=args.v2_ckpt, v2_dev=args.v2_dev,
            flow_ckpt=args.flow_ckpt,
        )
    if args.stage in ("verify", "train_verify", "all"):
        cmd_verify(args.out, args.v2_ckpt, args.v2_test)


if __name__ == "__main__":
    main()
