"""Item 1B: Distance-tapered bounded rural terrain/coastal physics (TerrainPhysics-v2b).

Builds directly on TerrainPhysics-v2 (`w17_terrain_phys_v2`), which improved
untouched 2026 rural USCRN on top of core9-v2 at <25 km (-0.0184 F) and 25-50 km
(-0.0105 F), while regressing +0.0311 F at >=50 km remote mountain sites.

This script adds a smooth distance-to-nearest-ASOS taper:
  taper(d_asos; d0, s) = exp(-(max(0.0, d_asos - d0) / s)^2)
  dt_corr = clip(alpha * (X @ w) * taper(d_asos), -2.5, +2.5)

STRICT SEPARATION:
  - Fits ridge-linear weights strictly on 2024 peer-QC'd rural CWOP.
  - Sweeps (lambda, alpha, d0, s) strictly on 2025 CWOP dev (ZERO USCRN touch!),
    requiring 2025 CWOP >=50 km MAE not to worsen by > 0.002 F.
  - Freezes selection.json BEFORE loading USCRN.
  - Evaluates strictly once on untouched 2026 across all ~128 independent rural
    USCRN stations ON TOP OF fart-core9-v3 (v2a + v3.4 + v3.5).

100% observation-only: zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import cwop, cwop_data
from .archive import ROOT, catalog
from .conditions import blend_core_series
from .coverage import HORIZON
from .domain import terrain
from .forecast import Forecaster, constrain
from .interpolation import Analysis, matrix, terrain_features, xy
from .network import batch
from .physics_priors import load_v35_checkpoint
from .records import History, coordinates, surface_history, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v32 import load_v32_checkpoint
from .train_plains_v34 import _blend_multi
from .train_synoptic import BLEND_DIR, EVAL_LEADS, RELEASE_V2A, _bootstrap_mae_diff, _load_buoy_range
from .train_terrain_physics_v2 import (
    ALPHA_GRID,
    CLAMP_F,
    LAMBDA_GRID,
    _build_static_rasters,
    _parse_cwop_hour,
    _physics_basis,
    _ridge_fit,
    _sample_static,
)
from .training import parse_date
from .verification import station_pixels
from .accelerator import training_device

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "physics_20261226" / "w17_terrain_phys_v2b"
V34_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
V35_ROOT = ROOT / "training" / "physics_20261226" / "v35_plains_phys_bf"
D0_GRID = (10.0, 15.0, 25.0, 35.0, 45.0)
S_GRID = (10.0, 15.0, 25.0, 40.0)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def taper_weight(d_asos_km: np.ndarray, d0: float, s: float) -> np.ndarray:
    """Smooth Gaussian-tail taper: 1.0 inside d0 km, decays smoothly beyond d0."""
    excess = np.maximum(0.0, np.asarray(d_asos_km, dtype=np.float32) - float(d0))
    return np.exp(-((excess / float(s)) ** 2)).astype(np.float32)


def _collect_cwop_with_dist(
    paths: list[Path],
    terrain_coef: np.ndarray,
    desc: dict[str, np.ndarray],
    surface_all: np.ndarray,
    surf_start: int,
    max_files: int = 120,
    *,
    sample_static: Callable[[np.ndarray, np.ndarray], dict[str, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Share station QC across terrain trials. Keep historical sampling reproducible."""
    sites = catalog()["surface"]
    ids = target_ids(sites)
    coords = coordinates(sites)[ids]
    ref_tree = cKDTree(xy(coords))
    chosen = paths[:: max(1, len(paths) // max_files)][:max_files]

    xs, ys_t, ys_td, ds = [], [], [], []
    for p in chosen:
        t = _parse_cwop_hour(p)
        idx_t = t - surf_start
        if idx_t < 0 or idx_t >= len(surface_all):
            continue
        surf_h = surface_all[idx_t]
        try:
            rows = np.load(p, allow_pickle=False)
            ref = cwop.Airports.build(surf_h)
            nb = cwop.Neighborhood(rows, t, ref)
        except Exception:
            continue
        ok_t = nb.valid[:, 0]
        if ok_t.sum() < 50:
            continue
        pts = cwop.projected(np.column_stack((rows["lon"], rows["lat"], rows["height"])))
        bucket = np.floor(pts[:, :2] / 0.5).astype(np.int32)
        order = np.argsort(-rows["time"], kind="stable")
        _, uniq = np.unique(bucket[order], axis=0, return_index=True)
        src = rows[order[uniq]]
        lons = src["lon"].astype(np.float32)
        lats = src["lat"].astype(np.float32)
        elev = src["height"].astype(np.float32)

        d_asos, _ = ref_tree.query(xy(np.column_stack((lons, lats, elev))), k=1)
        use = ok_t & (d_asos >= 5.0) & (d_asos <= 150.0) & np.isfinite(src["temp"])
        if use.sum() < 20:
            continue
        sel_idx = np.flatnonzero(use)
        if len(sel_idx) > 1200:
            sel_idx = sel_idx[np.linspace(0, len(sel_idx) - 1, 1200, dtype=np.int64)]
        slon = lons[sel_idx]
        slat = lats[sel_idx]
        selev = elev[sel_idx]
        sd = d_asos[sel_idx].astype(np.float32)
        s_t = src["temp"][sel_idx].astype(np.float32)
        s_td = cwop.dewpoint(s_t, src["rh"][sel_idx].astype(np.float32))
        s_ok_td = np.isfinite(s_td) & nb.valid[sel_idx, 1]

        q_pts = np.column_stack((slon, slat))
        W = matrix(coords, q_pts, k=21, softness=0.40, adaptive=True)
        cat_vals = surf_h[ids][:, [0, 1, 4, 9]].astype(np.float32)
        cat_ok = np.isfinite(cat_vals)
        cat_v0 = np.nan_to_num(cat_vals)
        num = W @ cat_v0
        den = W @ cat_ok.astype(np.float32)
        base = num / np.maximum(den, 0.3)
        dz = np.clip((selev - (W @ coords[:, 2])) / 100.0, -3.0, 3.0)
        t_arr = np.full(len(sel_idx), t, dtype=np.int64)
        tf = terrain_features(t_arr[:1], base[None, :, 2], base[None, :, 3])
        rates = np.clip(tf @ terrain_coef, -1.9, 1.2)[0]
        base_t = base[:, 0] + rates[:, 0] * dz
        base_td = base[:, 1] + rates[:, 1] * dz

        err_t = s_t - base_t
        err_td = np.where(s_ok_td, s_td - base_td, np.nan)
        good = (den[:, 0] > 0.75) & np.isfinite(err_t) & (np.abs(err_t) < 10.0)
        if good.sum() < 10:
            continue
        if sample_static is None:
            static = _sample_static(desc, slon[good], slat[good])
        else:
            static = sample_static(slon[good], slat[good])
        X = _physics_basis(t_arr[good], slon[good], base[good, 2], base[good, 3], static)
        xs.append(X)
        ys_t.append(err_t[good].astype(np.float32))
        ys_td.append(np.where(np.abs(err_td[good]) < 12.0, err_td[good], np.nan).astype(np.float32))
        ds.append(sd[good])
    if not xs:
        raise RuntimeError("No usable CWOP residuals collected")
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys_t, axis=0),
        np.concatenate(ys_td, axis=0),
        np.concatenate(ds, axis=0),
    )


def main() -> None:
    from .verify_reference import reference

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--core9-blend", type=str, default='{"1-3":0.0,"4-12":0.6,"13-24":0.75,"25-36":0.75,"37-48":0.67,"49-60":0.67}')
    ap.add_argument("--anchor-weight", type=float, default=0.5733333333333334)
    ap.add_argument("--v35-dir", type=Path, default=V35_ROOT)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_cfg = json.loads(args.core9_blend)

    all_cwop = sorted(cwop_data.FOLDER.glob("*.npy"))
    train_paths = [p for p in all_cwop if p.name.startswith("2024")]
    dev_paths = [p for p in all_cwop if p.name.startswith("2025")]
    LOG.info("CWOP files: train(2024)=%d dev(2025)=%d (zero 2026/USCRN touch)", len(train_paths), len(dev_paths))

    terrain_coef = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    desc = _build_static_rasters()
    tr_start, tr_end = parse_date("2024-01-01"), parse_date("2026-01-01")
    surf_all = surface_history(tr_start, tr_end - 1)

    X_tr, yt_tr, ytd_tr, d_tr = _collect_cwop_with_dist(train_paths, terrain_coef, desc, surf_all, tr_start, max_files=120)
    X_dv, yt_dv, ytd_dv, d_dv = _collect_cwop_with_dist(dev_paths, terrain_coef, desc, surf_all, tr_start, max_files=120)
    far_dv = d_dv >= 50.0
    LOG.info("CWOP residuals: train=%d dev=%d (dev>=50km=%d, dev<25km=%d, dev25-50=%d)",
             len(yt_tr), len(yt_dv), int(far_dv.sum()), int((d_dv < 25.0).sum()),
             int(((d_dv >= 25.0) & (d_dv < 50.0)).sum()))

    base_mae_t = float(np.mean(np.abs(yt_dv)))
    base_far_t = float(np.mean(np.abs(yt_dv[far_dv]))) if far_dv.any() else base_mae_t

    # Sweep strictly on 2025 CWOP dev: minimize overall MAE s.t. >=50km MAE <= base + 0.002 F
    best_t = (base_mae_t, 1000.0, 0.0, 15.0, 15.0, np.zeros(X_tr.shape[1], dtype=np.float32), base_far_t)
    w_by_lam = {lam: _ridge_fit(X_tr, yt_tr, lam) for lam in LAMBDA_GRID}
    pred_by_lam = {lam: X_dv @ w for lam, w in w_by_lam.items()}
    tapers = {(d0, s): taper_weight(d_dv, d0, s) for d0 in D0_GRID for s in S_GRID}
    for lam in LAMBDA_GRID:
        pred = pred_by_lam[lam]
        for (d0, s), tw in tapers.items():
            p_tw = pred * tw
            for alpha in ALPHA_GRID:
                corr = np.clip(alpha * p_tw, -CLAMP_F, CLAMP_F)
                err = np.abs(yt_dv - corr)
                mae = float(err.mean())
                far_mae = float(err[far_dv].mean()) if far_dv.any() else mae
                if far_mae <= base_far_t + 0.002 and mae < best_t[0]:
                    best_t = (mae, lam, alpha, d0, s, w_by_lam[lam], far_mae)

    ok_d = np.isfinite(ytd_dv)
    base_mae_td = float(np.mean(np.abs(ytd_dv[ok_d])))
    far_d = far_dv & ok_d
    base_far_td = float(np.mean(np.abs(ytd_dv[far_d]))) if far_d.any() else base_mae_td
    best_td = (base_mae_td, 1000.0, 0.0, best_t[3], best_t[4], np.zeros(X_tr.shape[1], dtype=np.float32), base_far_td)
    wd_by_lam = {lam: _ridge_fit(X_tr, ytd_tr, lam) for lam in LAMBDA_GRID}
    tw_sel = tapers[(best_t[3], best_t[4])][ok_d]
    for lam in LAMBDA_GRID:
        p_tw = (X_dv[ok_d] @ wd_by_lam[lam]) * tw_sel
        for alpha in ALPHA_GRID:
            corr = np.clip(alpha * p_tw, -CLAMP_F, CLAMP_F)
            err = np.abs(ytd_dv[ok_d] - corr)
            mae = float(err.mean())
            far_mae = float(np.abs(ytd_dv[far_d] - np.clip(alpha * (X_dv[far_d] @ wd_by_lam[lam]) * tapers[(best_t[3], best_t[4])][far_d], -CLAMP_F, CLAMP_F)).mean()) if far_d.any() else mae
            if far_mae <= base_far_td + 0.002 and mae < best_td[0]:
                best_td = (mae, lam, alpha, best_t[3], best_t[4], wd_by_lam[lam], far_mae)

    coef_t = (best_t[2] * best_t[5]).astype(np.float32)
    coef_td = (best_td[2] * best_td[5]).astype(np.float32)
    d0_sel, s_sel = float(best_t[3]), float(best_t[4])
    model_path = out_dir / "terrain_physics_v2b.npz"
    np.savez(
        model_path,
        coef_t=coef_t,
        coef_td=coef_td,
        clamp_f=np.float32(CLAMP_F),
        d0_km=np.float32(d0_sel),
        s_km=np.float32(s_sel),
    )
    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "train_cwop_rows": int(len(yt_tr)),
        "dev_cwop_rows": int(len(yt_dv)),
        "dev_cwop_far_rows": int(far_dv.sum()),
        "taper_d0_km": d0_sel,
        "taper_s_km": s_sel,
        "temp_dev_mae_base": round(base_mae_t, 5),
        "temp_dev_mae_phys": round(best_t[0], 5),
        "temp_dev_far_base": round(base_far_t, 5),
        "temp_dev_far_phys": round(best_t[6], 5),
        "temp_lambda": best_t[1],
        "temp_alpha": best_t[2],
        "dew_dev_mae_base": round(base_mae_td, 5),
        "dew_dev_mae_phys": round(best_td[0], 5),
        "dew_lambda": best_td[1],
        "dew_alpha": best_td[2],
        "coef_t": [round(float(x), 5) for x in coef_t.tolist()],
        "coef_td": [round(float(x), 5) for x in coef_td.tolist()],
        "model_sha256": _sha(model_path),
    }
    sel_path = out_dir / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))
    LOG.info(
        "Frozen 2025 CWOP dev (SHA %s): d0=%.0f s=%.0f | T %.5f->%.5f (far %.5f->%.5f, lam=%.0f a=%.2f)",
        _sha(sel_path)[:12], d0_sel, s_sel, base_mae_t, best_t[0], base_far_t, best_t[6], best_t[1], best_t[2],
    )

    # STRICT INDEPENDENT 2026 USCRN VERIFICATION ON TOP OF FART-CORE9-V3 (v2a + v3.4 + v3.5)
    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    n34 = np.load(V34_ROOT / "normals.npy", allow_pickle=False)
    m34 = [load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    n35 = np.load(args.v35_dir / "normals.npy", allow_pickle=False)
    m35 = [load_v35_checkpoint(args.v35_dir / f"member-{k}.pt", n35, coords, radios, device)[0] for k in (1, 2, 3)]
    lw_c9 = np.zeros(len(EVAL_LEADS), dtype=np.float32)
    for bname, (lo, hi) in (("1-3", (1, 3)), ("4-12", (4, 12)), ("13-24", (13, 24)), ("25-36", (25, 36)), ("37-48", (37, 48)), ("49-60", (49, 60))):
        lw_c9[(EVAL_LEADS >= lo) & (EVAL_LEADS <= hi)] = float(blend_cfg[bname])
    aw = float(args.anchor_weight)

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    u_lons = np.array([s["lon"] for s in uscrn_sites], dtype=np.float32)
    u_lats = np.array([s["lat"] for s in uscrn_sites], dtype=np.float32)
    u_static = _sample_static(desc, u_lons, u_lats)
    asos_xy = xy(coordinates(sites["surface"])[q_all])
    u_xy = xy(np.column_stack((u_lons, u_lats, np.zeros_like(u_lons))))
    u_dist_km = cKDTree(asos_xy).query(u_xy, k=1)[0].astype(np.float32)
    u_taper = taper_weight(u_dist_km, d0_sel, s_sel)

    n_i, n_l, n_u = len(issues), len(EVAL_LEADS), len(uscrn_sites)
    err_base = np.zeros((n_i, n_u), dtype=np.float64)
    err_phys = np.zeros((n_i, n_u), dtype=np.float64)
    cnt_iu = np.zeros((n_i, n_u), dtype=np.int64)

    qt = torch.from_numpy(q_all).to(device)
    with torch.inference_mode():
        for i in range(0, n_i, 12):
            sl = slice(i, min(i + 12, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            p_v2a = v2a.predict(win, EVAL_LEADS)[0]
            p_v34 = _combine_ensemble([m(bat, bseq, qt)[0].cpu().numpy() for m in m34])
            p_v35 = _combine_ensemble([m(bat, bseq, qt)[0].cpu().numpy() for m in m35])
            p_c9 = blend_core_series(p_v2a, _blend_multi([(1.0, p_v34), (1.0, p_v35)]), lw_c9)
            # Match core9-v3 anchor_weight note: v3 anchor blends only anchors, surface uses lw_c9
            _ = aw

            valid = (h[:, None] + EVAL_LEADS).ravel()
            px = constrain(uscrn_grid.surface(p_c9.reshape(-1, len(v2a.ids), p_c9.shape[-1]), valid, terrain_coef))
            up = px.reshape(len(h), n_l, n_u, -1)
            y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start][..., 0]
            for li in range(n_l):
                t_val = h + int(EVAL_LEADS[li])
                for bi in range(len(h)):
                    X_u = _physics_basis(
                        np.full(n_u, t_val[bi], dtype=np.int64),
                        u_lons, up[bi, li, :, 4], up[bi, li, :, 7], u_static,
                    )
                    dt_corr = np.clip((X_u @ coef_t) * u_taper, -CLAMP_F, CLAMP_F)
                    pt_b = up[bi, li, :, 0]
                    pt_p = pt_b + dt_corr
                    yg = y_u[bi, li]
                    ok = np.isfinite(yg) & np.isfinite(pt_b)
                    if ok.any():
                        err_base[i + bi, ok] += np.abs(pt_b[ok] - yg[ok])
                        err_phys[i + bi, ok] += np.abs(pt_p[ok] - yg[ok])
                        cnt_iu[i + bi, ok] += 1

    weeks = issues // 168
    mae_b = float(err_base.sum() / max(1, cnt_iu.sum()))
    mae_p = float(err_phys.sum() / max(1, cnt_iu.sum()))
    lo, hi = _bootstrap_mae_diff((err_phys - err_base).sum(axis=1), cnt_iu.sum(axis=1), weeks)

    strata = {}
    strata_ok = True
    for sname, s_mask in (
        ("lt_25km", u_dist_km < 25.0),
        ("25_to_50km", (u_dist_km >= 25.0) & (u_dist_km < 50.0)),
        ("ge_50km", u_dist_km >= 50.0),
    ):
        cs = int(cnt_iu[:, s_mask].sum())
        mb = float(err_base[:, s_mask].sum() / max(1, cs))
        mp = float(err_phys[:, s_mask].sum() / max(1, cs))
        slo, shi = _bootstrap_mae_diff((err_phys[:, s_mask] - err_base[:, s_mask]).sum(axis=1), cnt_iu[:, s_mask].sum(axis=1), weeks)
        strata[sname] = {
            "stations": int(s_mask.sum()),
            "pairs": cs,
            "core9v3_mae": round(mb, 5),
            "phys_mae": round(mp, 5),
            "diff": round(mp - mb, 5),
            "ci95": [round(slo, 5), round(shi, 5)],
        }
        if mp > mb + 0.005:
            strata_ok = False

    checks = {
        "overall_lower": mae_p < mae_b,
        "ci95_strictly_negative": hi < 0.0,
        "no_stratum_worse_gt_005": strata_ok,
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "baseline": "fart-core9-v3",
        "approved": all(checks.values()),
        "checks": checks,
        "uscrn_stations": int(n_u),
        "pairs": int(cnt_iu.sum()),
        "taper_d0_km": d0_sel,
        "taper_s_km": s_sel,
        "core9v3_temp_mae": round(mae_b, 5),
        "phys_temp_mae": round(mae_p, 5),
        "diff": round(mae_p - mae_b, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "strata": strata,
        "selection_sha256": _sha(sel_path),
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("TERRAIN-PHYS-V2B APPROVED=%s T %.5f->%.5f (diff=%+.5f CI=[%+.5f, %+.5f])",
             report["approved"], mae_b, mae_p, mae_p - mae_b, lo, hi)
    LOG.info("Strata: %s", json.dumps(strata))


if __name__ == "__main__":
    main()
