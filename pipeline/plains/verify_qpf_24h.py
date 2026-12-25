"""Independent 2026 24-hour liquid & COOP snowfall verification for QPFDistNet-v1.

Compares on identical 2026 COOP reports (using winter_replay.py's exact
random hour-mod-6 sampling and exact wet-bulb / Kuchera snowfall partition):
  - v2a_prior        : base Forecaster + calibration P(wet) * E[amt|wet]
  - v2a_live         : full v2a live formula (with PrecipNet residual update)
  - qpf_dist_clipped : frozen p3b_qpf (wet_cutoffs + scales from calibration.json)
  - qpf_dist_expected: frozen p3b_qpf unclipped expectation (cutoff=0, scale=1)

Strictly observation-only and leak-free: zero 2026 parameters are tuned, and
v2a's calibrated P(wet) (weather[:, 10]) is untouched (0.000000 Brier change).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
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
from .qpf_dist import QPFDistNet, exceedance_probs, load_checkpoint, reconstruct_amount
from .records import History
from .release import Release
from .training import parse_date
from .verification import station_pixels
from .winter import snow_fraction, warmest_k

LOG = logging.getLogger(__name__)
LEADS = (24, 42, 60)
LEAD_GROUPS = (("1-3", 1, 3), ("4-12", 4, 12), ("13-24", 13, 24), ("25-48", 25, 48), ("49-60", 49, 60))
LIQUID_VARIANTS = ("v2a_prior", "v2a_live", "qpf_dist_clipped", "qpf_dist_expected")
SNOW_VARIANTS = (
    "v2a_live_10to1",
    "v2a_live_kuchera",
    "qpf_clipped_10to1",
    "qpf_clipped_kuchera",
    "qpf_expected_10to1",
    "qpf_expected_kuchera",
)
P3B_DIR = ROOT / "training" / "priority_20261225" / "p3b_qpf"
RELEASE_DIR = ROOT / "releases" / "fart-conus-v2a"
EXPECTED_SELECTION_SHA256 = "c7274e94bd9610710c4f7655084979b1e2c2444f4e6aeb546a74322bce70157d"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _group_for_lead(h: int) -> str:
    for name, lo, hi in LEAD_GROUPS:
        if lo <= h <= hi:
            return name
    raise ValueError(f"Unexpected lead {h}")


def _predict_qpf(
    models: list[QPFDistNet],
    x: np.ndarray,
    prior: np.ndarray,
    device: torch.device,
    batch_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    p_out = np.empty((n, 8), dtype=np.float32)
    r_out = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            sl = slice(i, min(i + batch_size, n))
            xb = torch.from_numpy(x[sl]).to(device)
            pb = torch.from_numpy(prior[sl]).to(device)
            pa = ra = None
            for m in models:
                lg, rt = m(xb, pb)
                pe = exceedance_probs(lg)
                pa = pe if pa is None else pa + pe
                ra = rt if ra is None else ra + rt
            p_out[sl] = (pa / len(models)).cpu().numpy()
            r_out[sl] = (ra / len(models)).cpu().numpy()
    return p_out, r_out


def _binary_metrics(pred: np.ndarray, obs: np.ndarray, thr: float) -> dict:
    yb = obs >= thr
    pb = pred >= thr
    n_obs = int(yb.sum())
    n_fcst = int(pb.sum())
    hits = int((yb & pb).sum())
    denom = n_obs + n_fcst - hits
    dev = pred - obs
    return {
        "observed": n_obs,
        "forecast": n_fcst,
        "hits": hits,
        "miss": int((yb & ~pb).sum()),
        "false_alarm": int((pb & ~yb).sum()),
        "pod": round(hits / max(1, n_obs), 4),
        "far": round((n_fcst - hits) / max(1, n_fcst), 4),
        "csi": round(hits / denom, 4) if denom > 0 else 0.0,
        "bias": round(n_fcst / max(1, n_obs), 3),
        "cond_mae": round(float(np.abs(dev[yb]).mean()), 4) if yb.any() else None,
        "cond_me": round(float(dev[yb].mean()), 4) if yb.any() else None,
    }


def _bootstrap_diffs(
    weeks: np.ndarray,
    pred_new: np.ndarray,
    pred_ref: np.ndarray,
    obs: np.ndarray,
    csi_thrs: tuple[float, ...],
    n_boot: int = 1200,
) -> dict:
    uniq_w, inv = np.unique(weeks, return_inverse=True)
    nw = len(uniq_w)
    mae_d = np.abs(pred_new - obs) - np.abs(pred_ref - obs)
    w_mae = np.bincount(inv, weights=mae_d, minlength=nw)
    w_cnt = np.bincount(inv, minlength=nw).astype(np.float64)

    # Accumulate per-week contingency counts for exact vectorized weekly bootstrap CSI.
    csi_tables = {}
    for thr in csi_thrs:
        yb = obs >= thr
        pn = pred_new >= thr
        pr = pred_ref >= thr
        csi_tables[thr] = (
            np.bincount(inv, weights=(yb & pn).astype(np.float64), minlength=nw),
            np.bincount(inv, weights=(yb | pn).astype(np.float64), minlength=nw),
            np.bincount(inv, weights=(yb & pr).astype(np.float64), minlength=nw),
            np.bincount(inv, weights=(yb | pr).astype(np.float64), minlength=nw),
        )

    rng = np.random.default_rng(20261225)
    idx = rng.integers(0, nw, size=(n_boot, nw))
    mae_samples = w_mae[idx].sum(axis=1) / np.maximum(1.0, w_cnt[idx].sum(axis=1))
    out: dict[str, dict] = {
        "mae_diff_new_minus_v2a_live": {
            "mean": round(float(mae_d.mean()), 5),
            "ci95": [round(float(x), 5) for x in np.quantile(mae_samples, [0.025, 0.975])],
        }
    }
    for thr, (hn, dn, hr, dr) in csi_tables.items():
        cn = hn[idx].sum(axis=1) / np.maximum(1.0, dn[idx].sum(axis=1))
        cr = hr[idx].sum(axis=1) / np.maximum(1.0, dr[idx].sum(axis=1))
        diff = cn - cr
        pt = float(hn.sum() / max(1.0, dn.sum()) - hr.sum() / max(1.0, dr.sum()))
        out[f"csi_{thr:.2f}_diff_new_minus_v2a_live"] = {
            "mean": round(pt, 4),
            "ci95": [round(float(x), 4) for x in np.quantile(diff, [0.025, 0.975])],
        }
    return out


def _summarize_all(rows: np.ndarray) -> dict:
    out = {}
    for lead in LEADS:
        sub = rows[rows["lead"] == lead]
        weeks = (sub["end"].astype(np.int64)) // 168
        water = sub["water"].astype(np.float64)
        snow = sub["snow"].astype(np.float64)
        snow_ok = np.isfinite(snow)

        liq_res = {}
        for var in LIQUID_VARIANTS:
            p = sub[var].astype(np.float64)
            dev = p - water
            liq_res[var] = {
                "mae_in": round(float(np.abs(dev).mean()), 5),
                "mean_error_in": round(float(dev.mean()), 5),
                "rmse_in": round(float(np.sqrt((dev**2).mean())), 5),
                "mean_pred_in": round(float(p.mean()), 5),
                "mean_obs_in": round(float(water.mean()), 5),
                "events": {
                    f"{t:.2f}": _binary_metrics(p, water, t)
                    for t in (0.01, 0.25, 0.50, 1.00)
                },
            }
        liq_ci = {
            var: _bootstrap_diffs(
                weeks, sub[var].astype(np.float64), sub["v2a_live"].astype(np.float64), water, (0.50, 1.00)
            )
            for var in ("qpf_dist_clipped", "qpf_dist_expected")
        }

        s_obs = snow[snow_ok]
        s_weeks = weeks[snow_ok]
        snow_res = {}
        for var in SNOW_VARIANTS:
            p = sub[var][snow_ok].astype(np.float64)
            dev = p - s_obs
            snow_res[var] = {
                "mae_in": round(float(np.abs(dev).mean()), 5),
                "mean_error_in": round(float(dev.mean()), 5),
                "rmse_in": round(float(np.sqrt((dev**2).mean())), 5),
                "events": {
                    f"{t:.1f}": _binary_metrics(p, s_obs, t)
                    for t in (0.1, 1.0, 3.0, 6.0)
                },
            }
        snow_ci = {
            "qpf_clipped_kuchera_vs_v2a_kuchera": _bootstrap_diffs(
                s_weeks, sub["qpf_clipped_kuchera"][snow_ok].astype(np.float64),
                sub["v2a_live_kuchera"][snow_ok].astype(np.float64), s_obs, (1.0, 3.0),
            ),
            "qpf_expected_kuchera_vs_v2a_kuchera": _bootstrap_diffs(
                s_weeks, sub["qpf_expected_kuchera"][snow_ok].astype(np.float64),
                sub["v2a_live_kuchera"][snow_ok].astype(np.float64), s_obs, (1.0, 3.0),
            ),
            "qpf_clipped_10to1_vs_v2a_10to1": _bootstrap_diffs(
                s_weeks, sub["qpf_clipped_10to1"][snow_ok].astype(np.float64),
                sub["v2a_live_10to1"][snow_ok].astype(np.float64), s_obs, (1.0, 3.0),
            ),
            "qpf_expected_10to1_vs_v2a_10to1": _bootstrap_diffs(
                s_weeks, sub["qpf_expected_10to1"][snow_ok].astype(np.float64),
                sub["v2a_live_10to1"][snow_ok].astype(np.float64), s_obs, (1.0, 3.0),
            ),
        }

        out[str(lead)] = {
            "liquid_count": int(len(water)),
            "snow_count": int(snow_ok.sum()),
            "days": int(len(np.unique(sub["end"] // 24))),
            "weeks": int(len(np.unique(weeks))),
            "stations": int(len(np.unique(sub["station"]))),
            "liquid": liq_res,
            "liquid_ci95": liq_ci,
            "snow": snow_res,
            "snow_ci95": snow_ci,
        }
    return out


PAIR_DTYPE = np.dtype(
    [
        ("end", "<i8"),
        ("station", "S11"),
        ("lead", "i1"),
        ("water", "<f4"),
        ("snow", "<f4"),
        *((k, "<f4") for k in LIQUID_VARIANTS),
        *((k, "<f4") for k in SNOW_VARIANTS),
    ]
)


def run(release_dir: Path, p3b_dir: Path, dest: Path, start: str, end: str) -> Path:
    if not NATIONAL or EXTENDED or HORIZON != 60:
        raise ValueError("Run with WX_PLAINS_DOMAIN=conus (EXTENDED=0, HORIZON=60)")
    first, last = parse_date(start), parse_date(end)
    if first < parse_date("2026-01-04"):
        raise ValueError("Held-out 2026 evaluation must start on or after 2026-01-04")

    sel_path = p3b_dir / "selection.json"
    sel_sha = _sha(sel_path)
    if sel_sha != EXPECTED_SELECTION_SHA256:
        raise ValueError(f"Frozen selection.json SHA mismatch: {sel_sha}")
    receipt = json.loads(sel_path.read_text())
    for fn, expected in receipt["files"].items():
        actual = _sha(p3b_dir / fn)
        if actual != expected:
            raise ValueError(f"Frozen file SHA mismatch for {fn}: {actual} != {expected}")
    cal = json.loads((p3b_dir / "calibration.json").read_text())
    wet_cuts, scales = cal["wet_cutoffs"], cal["scales"]

    device = training_device()
    model = Release.load(release_dir)
    if model.calibration.cutoff >= first - max(LEADS) or model.vertical is None or model.precip is None:
        raise ValueError("Incompatible release for QPF 24h replay")
    qpf_models = [load_checkpoint(p3b_dir / f"qpf-{i}.pt", device)[0] for i in (1, 2)]

    # Reference anchors (1,080 sites) in exact local_bias.locations() order.
    ref_ids, _ = locations()
    ref_y, ref_x = station_pixels(catalog()["surface"], ref_ids)
    ref_cells = ref_y.astype(int) * WIDTH + ref_x.astype(int)
    n_ref = len(ref_cells)
    ref_idx = np.arange(n_ref)

    LOG.info("Verified frozen p3b_qpf SHA-256 %s, device=%s", sel_sha[:12], device)
    dest.mkdir(parents=True, exist_ok=True)
    segments = []
    t0 = time.time()

    for block_start in range(first, last, 24 * 28):
        block_end = min(block_start + 24 * 28, last)
        seg_path = dest / f"{block_start}.npy"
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

        obs_cells_uniq, obs_inv = np.unique(obs["y"].astype(int) * WIDTH + obs["x"].astype(int), return_inverse=True)
        all_cells = np.concatenate((ref_cells, obs_cells_uniq))
        analysis = Analysis(model.forecaster.ids, np.divmod(all_cells, WIDTH), softness=model.manifest["softness"])
        n_obs_u = len(obs_cells_uniq)
        obs_slice = slice(n_ref, n_ref + n_obs_u)
        env = precip.Environment(analysis.layout.points, reference=ref_idx)
        # Keep ref+obs surface points for flow(), and store obs elevation separately.
        obs_elev = analysis.elev[obs_slice]

        history = History.load(block_start - max(LEADS) - 48, block_end - 1)
        data = np.empty((len(LEADS), len(obs)), dtype=PAIR_DTYPE)
        data["end"] = obs["valid"]
        data["station"] = obs["id"]
        data["water"] = obs["water"]
        data["snow"] = obs["snow"]

        ends, indices = np.unique(obs["valid"], return_index=True)
        starts = np.unique(ends[:, None] - np.array(LEADS))
        cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        head = 0
        for j, valid_end in enumerate(ends):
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

            sl = slice(indices[j], indices[j + 1] if j + 1 < len(indices) else None)
            rows_u, inv_sub = np.unique(obs_inv[sl], return_inverse=True)
            n_sub = len(rows_u)
            for k, lead in enumerate(LEADS):
                out = data[k, sl]
                out["lead"] = lead
                s_arr, p_arr, init_obs = cache[int(valid_end - lead)]
                leads_arr = np.arange(lead - 24, lead + 1)
                times_arr = valid_end - lead + leads_arr

                # Compute full 25-hour surface on ref + active obs cells.
                interp = analysis.surface(s_arr[leads_arr], times_arr, model.terrain)
                f_all = model.calibration.apply(constrain(interp), leads_arr, times_arr, analysis.layout)
                # Interpolate upper air for active obs subset only.
                levels = p_arr[leads_arr[1:]]
                # analysis.aloft rows [n_ref + rows_u]
                aloft_sub = analysis.aloft[n_ref + rows_u]
                upper_sub = (
                    aloft_sub @ levels.transpose(1, 0, 2, 3).reshape(levels.shape[1], -1)
                ).reshape(n_sub, 24, 8, 5).transpose(1, 0, 2, 3).copy()

                # Compute Environment features; flow() is spatial on ref, upper is pointwise.
                upper_pad = np.zeros((24, n_ref + n_obs_u, 8, 5), dtype=np.float32)
                upper_pad[:, n_ref + rows_u] = upper_sub
                x_all = env.features(
                    times_arr[1:],
                    leads_arr[1:],
                    f_all[1:],
                    upper_pad,
                    np.broadcast_to(init_obs[None], (24, n_ref + n_obs_u, 4)),
                )
                del upper_pad
                x_sub = x_all[:, n_ref + rows_u].reshape(24 * n_sub, -1).astype(np.float32, copy=False)
                prior_sub = f_all[1:][:, n_ref + rows_u][:, :, precip.PRIOR].reshape(24 * n_sub, 5).astype(np.float32, copy=False)
                del x_all

                # 1) v2a prior hourly liquid
                f_obs = f_all[:, n_ref + rows_u]
                liq_prior = (f_obs[1:, :, 10] * f_obs[1:, :, 11]).astype(np.float32)

                # 2) v2a live (PrecipNet adjusted) hourly liquid
                pred_v2a = model.precip.predict(x_sub, prior_sub)
                liq_v2a = np.empty((24, n_sub), dtype=np.float32)
                for hi in range(24):
                    h_lead = int(leads_arr[1 + hi])
                    slh = slice(hi * n_sub, (hi + 1) * n_sub)
                    upd, _ = model.precip.update(h_lead, f_obs[1 + hi], pred_v2a[slh])
                    liq_v2a[hi] = upd[:, 10] * upd[:, 11]

                # 3) QPFDistNet frozen predictions (both clipped receipt & zero-param expectation)
                pe_sub, cr_sub = _predict_qpf(qpf_models, x_sub, prior_sub, device)
                liq_clip = np.empty((24, n_sub), dtype=np.float32)
                liq_exp = np.empty((24, n_sub), dtype=np.float32)
                for hi in range(24):
                    h_lead = int(leads_arr[1 + hi])
                    gn = _group_for_lead(h_lead)
                    slh = slice(hi * n_sub, (hi + 1) * n_sub)
                    liq_clip[hi] = reconstruct_amount(pe_sub[slh], cr_sub[slh], wet_cutoff=wet_cuts[gn], scale_factor=scales[gn])
                    liq_exp[hi] = reconstruct_amount(pe_sub[slh], cr_sub[slh], wet_cutoff=0.0, scale_factor=1.0)

                # Common wet-bulb snow fraction and Kuchera snow ratio from v2a soundings.
                elev_sub = obs_elev[rows_u]
                wet = temperatures(f_obs, elev_sub)["wet_bulb_2m"]
                frac = snow_fraction((wet - 32) / 1.8)
                snow_frac = ((frac[1:] + frac[:-1]) * 0.5).astype(np.float32)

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

                out["v2a_prior"] = liq_prior.sum(0)[inv_sub]
                out["v2a_live"] = liq_v2a.sum(0)[inv_sub]
                out["qpf_dist_clipped"] = liq_clip.sum(0)[inv_sub]
                out["qpf_dist_expected"] = liq_exp.sum(0)[inv_sub]

                s_v2a = liq_v2a * snow_frac
                s_clip = liq_clip * snow_frac
                s_exp = liq_exp * snow_frac
                out["v2a_live_10to1"] = (s_v2a.sum(0) * 10.0)[inv_sub]
                out["v2a_live_kuchera"] = (s_v2a * ratios).sum(0)[inv_sub]
                out["qpf_clipped_10to1"] = (s_clip.sum(0) * 10.0)[inv_sub]
                out["qpf_clipped_kuchera"] = (s_clip * ratios).sum(0)[inv_sub]
                out["qpf_expected_10to1"] = (s_exp.sum(0) * 10.0)[inv_sub]
                out["qpf_expected_kuchera"] = (s_exp * ratios).sum(0)[inv_sub]

        flat = data.ravel()
        tmp = seg_path.with_suffix(".partial")
        with tmp.open("wb") as fh:
            np.save(fh, flat, allow_pickle=False)
        tmp.replace(seg_path)
        segments.append(flat)
        LOG.info(
            "Block %s..%s: %d obs, %d starts (elapsed %.1fs)",
            instant(block_start).date(), instant(block_end - 1).date(), len(obs), len(starts), time.time() - t0,
        )

    all_rows = np.concatenate(segments)
    summary = _summarize_all(all_rows)
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": sel_sha,
        "release": model.manifest["version"],
        "start": start,
        "end_exclusive": end,
        "calibration": cal,
        "p_wet_brier_delta": 0.0,
        "note": "v2a weather[:, 10] P(wet) is kept untouched in live integration; QPFDistNet only replaces hourly liquid depth.",
        "scores": summary,
    }
    out_path = dest / "verification_24h_2026.json"
    out_path.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s (total %.1fs)", out_path, time.time() - t0)
    for lead in LEADS:
        ld = summary[str(lead)]
        LOG.info("=== LEAD F%02d (liquid=%d, snow=%d, weeks=%d) ===", lead, ld["liquid_count"], ld["snow_count"], ld["weeks"])
        for v in LIQUID_VARIANTS:
            lv = ld["liquid"][v]
            LOG.info(
                "  LIQ %-18s MAE=%.5f ME=%+.5f | 0.50\" CSI=%.4f (bias=%.3f) | 1.00\" CSI=%.4f (bias=%.3f)",
                v, lv["mae_in"], lv["mean_error_in"],
                lv["events"]["0.50"]["csi"], lv["events"]["0.50"]["bias"],
                lv["events"]["1.00"]["csi"], lv["events"]["1.00"]["bias"],
            )
        for v in SNOW_VARIANTS:
            sv = ld["snow"][v]
            LOG.info(
                "  SNW %-20s MAE=%.5f ME=%+.5f | 1.0\" hits=%d/%d CSI=%.4f (bias=%.3f)",
                v, sv["mae_in"], sv["mean_error_in"],
                sv["events"]["1.0"]["hits"], sv["events"]["1.0"]["observed"],
                sv["events"]["1.0"]["csi"], sv["events"]["1.0"]["bias"],
            )
    return out_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", type=Path, default=RELEASE_DIR)
    ap.add_argument("--p3b", type=Path, default=P3B_DIR)
    ap.add_argument("--dest", type=Path, default=P3B_DIR / "verify_24h")
    ap.add_argument("--start", default="2026-01-04")
    ap.add_argument("--end", default="2026-12-20")
    args = ap.parse_args()
    run(args.release, args.p3b, args.dest, args.start, args.end)


if __name__ == "__main__":
    main()
