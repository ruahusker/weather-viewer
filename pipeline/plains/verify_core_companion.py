"""End-to-end 2026 verification & bundle builder for core6/core9 companions.

Verifies the full live blending path (including v2a's calibration and upper-air
anchors vs radiosondes!) on untouched 2026 holdouts (288 starts, ALL ASOS + ALL
128 independent rural USCRN sites) and writes blend.json, verification_2026.json,
and verification.json ready for `companions.py package {core6,core9}`.

Observation-only: zero HRRR, NWP, reanalysis, or USCRN in selection.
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

from .accelerator import training_device
from .archive import ROOT, catalog
from .conditions import blend_core_series
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .network import batch
from .observations import LEVELS
from .records import History, UPPER_STEPS, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v32 import load_v32_checkpoint
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .verification import station_pixels

LOG = logging.getLogger(__name__)
V32_ROOT = ROOT / "training" / "priority_20261225" / "v32_plains_11yr_bf"
V33_ROOT = ROOT / "training" / "priority_20261225" / "v33_plains_11yr_bf"
ENS6_SEL = ROOT / "training" / "priority_20261225" / "v32_v2a_ens6" / "selection.json"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def verify(kind: str, out_dir: Path, equal_weights: bool = False) -> Path:
    from .verify_reference import reference

    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "core6":
        n_extra = 3
        sel = json.loads(ENS6_SEL.read_text()) if ENS6_SEL.is_file() else {}
        if equal_weights or not sel:
            weights_by_band = {b: 0.5 for b in ("1-3", "4-12", "13-24", "25-36", "37-48", "49-60")}
        else:
            weights_by_band = {k: float(v) for k, v in sel["weights_by_band"].items()}
        src_paths = [V32_ROOT / f"member-{k}.pt" for k in (1, 2, 3)]
        normals_src = V32_ROOT / "normals.npy"
    else:
        n_extra = 6
        weights_by_band = {b: round(2.0 / 3.0, 6) for b in ("1-3", "4-12", "13-24", "25-36", "37-48", "49-60")}
        src_paths = [
            *(V32_ROOT / f"member-{k}.pt" for k in (1, 2, 3)),
            *(V33_ROOT / f"member-{k}.pt" for k in (4, 5, 6)),
        ]
        normals_src = V32_ROOT / "normals.npy"

    # Copy exact member payloads into out_dir so companions.py package finds member-1..N.pt.
    files = {}
    for k, src in enumerate(src_paths, start=1):
        dst = out_dir / f"member-{k}.pt"
        if not dst.exists() or _sha(dst) != _sha(src):
            shutil.copyfile(src, dst)
        files[dst.name] = _sha(dst)
    dst_norm = out_dir / "normals.npy"
    if not dst_norm.exists() or _sha(dst_norm) != _sha(normals_src):
        shutil.copyfile(normals_src, dst_norm)
    files["normals.npy"] = _sha(dst_norm)

    anchor_w = float(np.mean(list(weights_by_band.values())))
    blend = {"weights_by_band": weights_by_band, "anchor_weight": round(anchor_w, 6)}
    blend_path = out_dir / "blend.json"
    blend_path.write_text(json.dumps(blend, indent=2))
    files["blend.json"] = _sha(blend_path)

    bands = (("1-3", 1, 3), ("4-12", 4, 12), ("13-24", 13, 24), ("25-36", 25, 36), ("37-48", 37, 48), ("49-60", 49, 60))
    lw = np.zeros(len(EVAL_LEADS), dtype=np.float32)
    for bname, lo, hi in bands:
        m = (EVAL_LEADS >= lo) & (EVAL_LEADS <= hi)
        lw[m] = weights_by_band[bname]

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)
    normals = np.load(dst_norm, allow_pickle=False)
    models = [load_v32_checkpoint(out_dir / f"member-{k}.pt", normals, coords, radios, device)[0] for k in range(1, n_extra + 1)]
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)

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

    asos_ref, asos_new = _blank(names), _blank(names)
    uscrn_ref, uscrn_new = _blank(["temp_f", "pop_brier"]), _blank(["temp_f", "pop_brier"])
    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    ua_ref = [0.0, 0]
    ua_new = [0.0, 0]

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
            p_v2a, a_v2a = v2a.predict(win, EVAL_LEADS)
            f_preds, a_preds = [], []
            for m in models:
                sf, af = m(bat, b_on, qt)
                f_preds.append(sf.cpu().numpy())
                a_preds.append(af.cpu().numpy())
            p_v3 = _combine_ensemble(f_preds)
            a_v3 = np.mean(a_preds, axis=0).astype(np.float32)
            p_new = blend_core_series(p_v2a, p_v3, lw)
            a_new = (1.0 - anchor_w) * a_v2a + anchor_w * a_v3

            truth, prof_truth = hist.labels(h, EVAL_LEADS, q_all)
            for st, pred in ((asos_ref, p_v2a), (asos_new, p_new)):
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

            # Radiosonde 850/700/500 hPa temperature MAE across forecast steps.
            pt_ok = np.isfinite(prof_truth[:, 1:, :, lvl_idx, 0])
            if pt_ok.any():
                pt_y = np.nan_to_num(prof_truth[:, 1:, :, lvl_idx, 0])
                ua_ref[0] += float((np.abs(a_v2a[:, 1 : len(UPPER_STEPS), :, lvl_idx, 0] - pt_y) * pt_ok).sum(dtype=np.float64))
                ua_new[0] += float((np.abs(a_new[:, 1 : len(UPPER_STEPS), :, lvl_idx, 0] - pt_y) * pt_ok).sum(dtype=np.float64))
                ua_ref[1] += int(pt_ok.sum())
                ua_new[1] += int(pt_ok.sum())

            y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start]
            for st, pred in ((uscrn_ref, _proj_uscrn(p_v2a, h)), (uscrn_new, _proj_uscrn(p_new, h))):
                for li in range(n_l):
                    tg = y_u[:, li, :, 0]
                    okt = np.isfinite(tg)
                    if okt.any():
                        st["temp_f"][0][sl, li] = (np.abs(pred[:, li, :, 0] - np.nan_to_num(tg)) * okt).sum(-1)
                        st["temp_f"][1][sl, li] = okt.sum(-1)
                    rg = y_u[:, li, :, 1]
                    okr = np.isfinite(rg)
                    if okr.any():
                        yb = (np.nan_to_num(rg) >= 0.01).astype(np.float32)
                        st["pop_brier"][0][sl, li] = ((pred[:, li, :, 10] - yb) ** 2 * okr).sum(-1)
                        st["pop_brier"][1][sl, li] = okr.sum(-1)
            if (i // 8) % 10 == 0:
                LOG.info("Verified %s: %d/%d starts (%.1fs)", kind, sl.stop, n_i, time.time() - t0)

    weeks = issues // 168

    def _sum_tbl(sr: dict, sn: dict, keys: list[str]) -> dict:
        out = {}
        for li, lead in enumerate(EVAL_LEADS):
            row = {}
            for k in keys:
                er, cr = sr[k][0][:, li], sr[k][1][:, li]
                en, cn = sn[k][0][:, li], sn[k][1][:, li]
                row[k] = {
                    "pairs": int(cr.sum()),
                    "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                    "candidate": round(float(en.sum() / max(1, cn.sum())), 5),
                    "ci95_cand_minus_v2a": _bootstrap_mae_diff(en - er, cr, weeks),
                }
            out[str(int(lead))] = row
        return out

    asos_out = _sum_tbl(asos_ref, asos_new, names)
    uscrn_out = _sum_tbl(uscrn_ref, uscrn_new, ["temp_f", "pop_brier"])
    ua_mae_ref = round(ua_ref[0] / max(1, ua_ref[1]), 5)
    ua_mae_new = round(ua_new[0] / max(1, ua_new[1]), 5)

    gate_checks = {
        "asos_t_mslp_w_better_f12_to_f60": all(
            asos_out[l]["temp_f"]["candidate"] < asos_out[l]["temp_f"]["v2a_core"]
            and asos_out[l]["pressure_hpa"]["candidate"] < asos_out[l]["pressure_hpa"]["v2a_core"]
            and asos_out[l]["wind_mph"]["candidate"] < asos_out[l]["wind_mph"]["v2a_core"]
            for l in ("12", "24", "36", "48", "60")
        ),
        "uscrn_t_sig_better_f12_to_f48": all(
            uscrn_out[l]["temp_f"]["ci95_cand_minus_v2a"][1] < 0.0
            for l in ("12", "24", "36", "48")
        ),
        "no_f01_f06_asos_t_regression": all(
            asos_out[l]["temp_f"]["candidate"] <= asos_out[l]["temp_f"]["v2a_core"] + 0.01
            for l in ("1", "6")
        ),
        "upper_air_temp_no_regression": ua_mae_new <= ua_mae_ref + 0.01,
    }
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(issues.max()) + int(EVAL_LEADS.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "blend": blend,
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(n_u),
        "upper_air_temp_c_mae": {"v2a": ua_mae_ref, "candidate": ua_mae_new, "pairs": ua_ref[1]},
        "gate_checks": gate_checks,
        "asos": asos_out,
        "uscrn": uscrn_out,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_dir / fn).write_text(json.dumps(report, indent=2))
    LOG.info("%s APPROVED=%s checks=%s ua_T=%.4f->%.4f", kind.upper(), report["approved"], gate_checks, ua_mae_ref, ua_mae_new)
    return out_dir / "verification.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("core6", "core9"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--equal", action="store_true")
    args = ap.parse_args()
    verify(args.kind, args.out, equal_weights=args.equal)


if __name__ == "__main__":
    main()
