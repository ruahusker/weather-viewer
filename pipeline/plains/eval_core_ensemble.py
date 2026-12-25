"""Freeze & verify 6-member PlainsNet core ensemble (v2a 3m + v3.2 3m bias-free).

Evaluates strictly on 2025 ASOS dev (120 starts, zero 2026 touch) to compare:
  - equal_6: equal 50/50 blend of v2a (3 members) and v3.2 (3 members) at all leads
  - lead_blend_6: per-lead-band weight w_v32 in {0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0}
    minimizing normalized multi-variable MAE (T/3 + Td/3 + W/3 + MSLP/2) on 2025 dev

Then verifies the frozen choice (and equal_6) on untouched 2026 holdout (288 starts,
ALL ASOS + ALL 128 independent rural USCRN sites) with weekly block-bootstrap 95% CIs.

Observation-only: zero HRRR, NWP, reanalysis, or USCRN in selection.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .accelerator import training_device
from .archive import ROOT, catalog
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .network import batch
from .observations import instant
from .records import History, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v32 import OUT_ROOT as V32_ROOT, load_v32_checkpoint
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import parse_date
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v32_v2a_ens6"
WEIGHT_GRID = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
LEAD_BANDS = (
    ("1-3", (1, 3)),
    ("4-12", (4, 12)),
    ("13-24", (13, 24)),
    ("25-36", (25, 36)),
    ("37-48", (37, 48)),
    ("49-60", (49, 60)),
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _blend_pair(p_v2a: np.ndarray, p_v32: np.ndarray, w_v32: float | np.ndarray) -> np.ndarray:
    """Exact Forecaster-equivalent blend of two 3-member ensembles."""
    fa = p_v2a.copy()
    fb = p_v32.copy()
    for f in (fa, fb):
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
    w = np.asarray(w_v32, dtype=np.float32)
    out = (1.0 - w) * fa + w * fb
    out[..., 9] = np.sqrt(np.maximum(0.0, out[..., 9] - out[..., 0] ** 2))
    out[..., 11] /= np.maximum(1.0e-9, out[..., 10])
    return constrain(out)


def _load_models(device: torch.device):
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    normals = np.load(V32_ROOT / "normals.npy", allow_pickle=False)
    v32_members = [load_v32_checkpoint(V32_ROOT / f"member-{m}.pt", normals, coords, radios, device)[0] for m in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{m}.pt" for m in (1, 2, 3)])
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    return v2a, v32_members, terrain, q_all


def _norm_obj(mae_dict: dict[str, float]) -> float:
    return (
        mae_dict["temp_f"] / 3.0
        + mae_dict["dew_f"] / 3.0
        + mae_dict["wind_mph"] / 3.0
        + mae_dict["pressure_hpa"] / 2.0
    )


def _score_asos_slice(pred: np.ndarray, truth: np.ndarray) -> tuple[dict[str, float], dict[str, int]]:
    mae, cnt = {}, {}
    for k, col in FIELDS_MAP:
        ok = np.isfinite(truth[..., col])
        c = int(ok.sum())
        cnt[k] = c
        mae[k] = float((np.abs(pred[..., col] - np.nan_to_num(truth[..., col])) * ok).sum(dtype=np.float64) / max(1, c))
    return mae, cnt


def freeze_dev() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    v2a, v32_members, _, q_all = _load_models(device)
    qt = torch.from_numpy(q_all).to(device)

    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    dev_issues = np.linspace(split_h + 48, end_h - (HORIZON + 24), 120, dtype=np.int64)
    hist = History.load(int(dev_issues.min()) - 72, int(dev_issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2025)

    n_i, n_l = len(dev_issues), len(EVAL_LEADS)
    sums = {w: {li: {k: 0.0 for k, _ in FIELDS_MAP} for li in range(n_l)} for w in WEIGHT_GRID}
    cnts = {li: {k: 0 for k, _ in FIELDS_MAP} for li in range(n_l)}

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = dev_issues[sl]
            win = hist.inputs(h)
            b_on = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            p_v32 = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in v32_members])
            p_v2a, _ = v2a.predict(win, EVAL_LEADS)
            truth, _ = hist.labels(h, EVAL_LEADS, q_all)

            for li in range(n_l):
                for k, col in FIELDS_MAP:
                    cnts[li][k] += int(np.isfinite(truth[:, li, :, col]).sum())
                for w in WEIGHT_GRID:
                    pb = p_v2a[:, li] if w == 0.0 else (p_v32[:, li] if w == 1.0 else _blend_pair(p_v2a[:, li], p_v32[:, li], w))
                    for k, col in FIELDS_MAP:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            sums[w][li][k] += float((np.abs(pb[..., col] - np.nan_to_num(truth[:, li, :, col])) * ok).sum(dtype=np.float64))
            if (i // 8) % 5 == 0:
                LOG.info("Dev 2025: %d/%d starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weights_by_band: dict[str, float] = {}
    weights_by_lead: dict[str, float] = {}
    dev_table: dict[str, dict] = {}
    eq_objs, lb_objs, v2a_objs, v32_objs = [], [], [], []
    for bname, (lo, hi) in LEAD_BANDS:
        lis = [li for li, lead in enumerate(EVAL_LEADS) if lo <= int(lead) <= hi]
        best_w, best_obj = 0.5, float("inf")
        scores_w = {}
        for w in WEIGHT_GRID:
            maes = {
                k: sum(sums[w][li][k] for li in lis) / max(1, sum(cnts[li][k] for li in lis))
                for k, _ in FIELDS_MAP
            }
            obj = _norm_obj(maes)
            scores_w[str(w)] = round(obj, 6)
            if obj < best_obj:
                best_obj, best_w = obj, w
        weights_by_band[bname] = best_w
        for li in lis:
            weights_by_lead[str(int(EVAL_LEADS[li]))] = best_w
        eq_objs.append(scores_w["0.5"])
        lb_objs.append(round(best_obj, 6))
        v2a_objs.append(scores_w["0.0"])
        v32_objs.append(scores_w["1.0"])
        dev_table[bname] = {"chosen_w_v32": best_w, "obj_by_w": scores_w}
        LOG.info("2025 dev F%-5s | v2a=%.5f v32=%.5f eq6=%.5f best=%.5f (w=%.2f)", bname, scores_w["0.0"], scores_w["1.0"], scores_w["0.5"], best_obj, best_w)

    mean_eq = float(np.mean(eq_objs))
    mean_lb = float(np.mean(lb_objs))
    mean_v2a = float(np.mean(v2a_objs))
    mean_v32 = float(np.mean(v32_objs))
    # Prefer lead_blend_6 only if it beats equal_6 meaningfully (> 0.0005), else keep simpler equal_6.
    chosen = "lead_blend_6" if mean_lb < mean_eq - 0.0005 else "equal_6"
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "chosen": chosen,
        "dev_starts": int(n_i),
        "dev_mean_obj": {"v2a": round(mean_v2a, 6), "v32": round(mean_v32, 6), "equal_6": round(mean_eq, 6), "lead_blend_6": round(mean_lb, 6)},
        "weights_by_band": weights_by_band,
        "weights_by_lead": weights_by_lead,
        "dev_table": dev_table,
        "v2a_manifest_sha256": _sha(RELEASE_V2A / "manifest.json"),
        "v32_selection_sha256": _sha(V32_ROOT / "selection.json"),
        "chronology": "dev=2025 (120 starts, zero 2026 touch), test=2026 (288 starts ASOS+USCRN)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN ens6 selection.json SHA-256: %s (chosen=%s, mean_obj=%s)", _sha(sel_path), chosen, receipt["dev_mean_obj"])
    return receipt


def verify_2026() -> Path:
    from .verify_reference import reference

    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    w_lead = np.array([receipt["weights_by_lead"][str(int(l))] for l in EVAL_LEADS], dtype=np.float32)

    device = training_device()
    v2a, v32_members, terrain, q_all = _load_models(device)
    qt = torch.from_numpy(q_all).to(device)

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    t_start = int(issues.min())
    t_end = int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)

    n_i, n_l, n_u = len(issues), len(EVAL_LEADS), len(uscrn_sites)
    names = [k for k, _ in FIELDS_MAP] + ["pop_brier"]

    def _blank(keys: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {k: (np.zeros((n_i, n_l), np.float64), np.zeros((n_i, n_l), np.int64)) for k in keys}

    variants = ("v2a_core", "v32", "equal_6", "lead_blend_6")
    asos = {v: _blank(names) for v in variants}
    uscrn = {v: _blank(["temp_f", "pop_brier"]) for v in variants}

    def _proj_uscrn(arr: np.ndarray, h: np.ndarray) -> np.ndarray:
        valid = (h[:, None] + EVAL_LEADS).ravel()
        px = uscrn_grid.surface(arr.reshape(-1, len(v2a.ids), arr.shape[-1]), valid, terrain)
        return constrain(px.reshape(len(h), n_l, n_u, -1))

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            p_v32 = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in v32_members])
            p_v2a, _ = v2a.predict(win, EVAL_LEADS)
            p_eq = _blend_pair(p_v2a, p_v32, 0.5)
            p_lb = _blend_pair(p_v2a, p_v32, w_lead[None, :, None, None])

            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            preds_a = {"v2a_core": p_v2a, "v32": p_v32, "equal_6": p_eq, "lead_blend_6": p_lb}
            for vn, pred in preds_a.items():
                st = asos[vn]
                for li in range(n_l):
                    for k, col in FIELDS_MAP:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            st[k][0][sl, li] = (np.abs(pred[:, li, :, col] - np.nan_to_num(truth[:, li, :, col])) * ok).sum(-1)
                            st[k][1][sl, li] = ok.sum(-1)
                    r = truth[:, li, :, 8]
                    okr = np.isfinite(r)
                    if okr.any():
                        yb = (np.nan_to_num(r) >= 0.01).astype(np.float32)
                        st["pop_brier"][0][sl, li] = ((pred[:, li, :, 10] - yb) ** 2 * okr).sum(-1)
                        st["pop_brier"][1][sl, li] = okr.sum(-1)

            y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start]
            for vn, pred in preds_a.items():
                up = _proj_uscrn(pred, h)
                st = uscrn[vn]
                for li in range(n_l):
                    tg = y_u[:, li, :, 0]
                    okt = np.isfinite(tg)
                    if okt.any():
                        st["temp_f"][0][sl, li] = (np.abs(up[:, li, :, 0] - np.nan_to_num(tg)) * okt).sum(-1)
                        st["temp_f"][1][sl, li] = okt.sum(-1)
                    rg = y_u[:, li, :, 1]
                    okr = np.isfinite(rg)
                    if okr.any():
                        yb = (np.nan_to_num(rg) >= 0.01).astype(np.float32)
                        st["pop_brier"][0][sl, li] = ((up[:, li, :, 10] - yb) ** 2 * okr).sum(-1)
                        st["pop_brier"][1][sl, li] = okr.sum(-1)
            if (i // 8) % 10 == 0:
                LOG.info("Verified 2026: %d/%d starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weeks = issues // 168

    def _summarize(stores: dict, keys: list[str]) -> dict:
        out = {}
        for li, lead in enumerate(EVAL_LEADS):
            row = {}
            for k in keys:
                er, cr = stores["v2a_core"][k][0][:, li], stores["v2a_core"][k][1][:, li]
                e32, c32 = stores["v32"][k][0][:, li], stores["v32"][k][1][:, li]
                eeq, ceq = stores["equal_6"][k][0][:, li], stores["equal_6"][k][1][:, li]
                elb, clb = stores["lead_blend_6"][k][0][:, li], stores["lead_blend_6"][k][1][:, li]
                row[k] = {
                    "pairs": int(cr.sum()),
                    "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                    "v32": round(float(e32.sum() / max(1, c32.sum())), 5),
                    "equal_6": round(float(eeq.sum() / max(1, ceq.sum())), 5),
                    "lead_blend_6": round(float(elb.sum() / max(1, clb.sum())), 5),
                    "ci95_eq6_minus_v2a": _bootstrap_mae_diff(eeq - er, cr, weeks),
                    "ci95_lb6_minus_v2a": _bootstrap_mae_diff(elb - er, cr, weeks),
                }
            out[str(int(lead))] = row
        return out

    asos_out = _summarize(asos, names)
    uscrn_out = _summarize(uscrn, ["temp_f", "pop_brier"])
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "chosen": receipt["chosen"],
        "weights_by_band": receipt["weights_by_band"],
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(n_u),
        "asos": asos_out,
        "uscrn": uscrn_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s (chosen=%s)", out, receipt["chosen"])
    for l in ("1", "6", "12", "24", "36", "48", "60"):
        ta, da, wa, pa, ba = (asos_out[l][k] for k in ("temp_f", "dew_f", "wind_mph", "pressure_hpa", "pop_brier"))
        tu = uscrn_out[l]["temp_f"]
        LOG.info(
            "F%02d ASOS T %.3f->%.3f (lb %.3f) %s | Td %.3f->%.3f | W %.3f->%.3f | P %.3f->%.3f | PoP %.5f->%.5f | USCRN T %.3f->%.3f %s",
            int(l), ta["v2a_core"], ta["equal_6"], ta["lead_blend_6"], ta["ci95_eq6_minus_v2a"],
            da["v2a_core"], da["equal_6"], wa["v2a_core"], wa["equal_6"], pa["v2a_core"], pa["equal_6"],
            ba["v2a_core"], ba["equal_6"], tu["v2a_core"], tu["equal_6"], tu["ci95_eq6_minus_v2a"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    freeze_dev()
    verify_2026()


if __name__ == "__main__":
    main()
