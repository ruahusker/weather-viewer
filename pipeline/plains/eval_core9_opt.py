"""2025-dev-frozen lead-band optimization & 2026 verification for core9 vs core6.

Strictly observation-only (zero HRRR/NWP/reanalysis/USCRN in selection):
  1. On 2025 dev (120 starts, zero 2026 touch), sweep w_v3 in WEIGHT_GRID per lead
     band for the 6-member v3.2+v3.3 pool blended with v2a (3m), minimizing
     normalized multi-variable MAE (T/3 + Td/3 + W/3 + MSLP/2).
  2. Freeze weights_by_band to selection.json.
  3. On untouched 2026 (288 starts, ALL ASOS + 128 rural USCRN + radiosondes),
     compare core9 directly against BOTH v2a_core AND live fart-core6-v1!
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
from .eval_core_ensemble import LEAD_BANDS, _blend_pair, _norm_obj
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .network import batch
from .observations import LEVELS
from .records import History, UPPER_STEPS, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .physics_priors import V35_VERSION, load_v35_checkpoint
from .train_plains_v32 import load_v32_checkpoint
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
V32_ROOT = ROOT / "training" / "priority_20261225" / "v32_plains_11yr_bf"
V33_ROOT = ROOT / "training" / "priority_20261225" / "v33_plains_11yr_bf"
V34_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
ENS6_SEL = ROOT / "training" / "priority_20261225" / "v32_v2a_ens6" / "selection.json"
CORE9_V2_WEIGHTS = {"1-3": 0.25, "4-12": 0.60, "13-24": 0.75, "25-36": 0.75, "37-48": 0.75, "49-60": 0.75}
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v33_v32_v2a_core9"
WEIGHT_GRID = (0.0, 0.25, 0.4, 0.5, 0.6, 0.67, 0.75, 0.85, 1.0)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _load_member_any(path: Path, normals: np.ndarray, coords: np.ndarray, radios: np.ndarray, device: torch.device):
    ver = torch.load(path, map_location="cpu", weights_only=True).get("version")
    if ver == V35_VERSION:
        return load_v35_checkpoint(path, normals, coords, radios, device)[0]
    return load_v32_checkpoint(path, normals, coords, radios, device)[0]


def _load_all(
    device: torch.device,
    first_dir: Path = V32_ROOT,
    first_members: tuple[int, ...] = (1, 2, 3),
    second_dir: Path = V33_ROOT,
    second_members: tuple[int, ...] = (4, 5, 6),
):
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    n1 = np.load(first_dir / "normals.npy", allow_pickle=False)
    n2 = np.load(second_dir / "normals.npy", allow_pickle=False)
    if _sha(first_dir / "normals.npy") != _sha(second_dir / "normals.npy"):
        raise ValueError(f"normals.npy mismatch between {first_dir} and {second_dir}")
    m1 = [_load_member_any(first_dir / f"member-{k}.pt", n1, coords, radios, device) for k in first_members]
    m2 = [_load_member_any(second_dir / f"member-{k}.pt", n2, coords, radios, device) for k in second_members]
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    return v2a, m1, m2, terrain, q_all


def _lw_from_map(w_map: dict[str, float]) -> np.ndarray:
    lw = np.zeros(len(EVAL_LEADS), dtype=np.float32)
    for bname, (lo, hi) in LEAD_BANDS:
        m = (EVAL_LEADS >= lo) & (EVAL_LEADS <= hi)
        lw[m] = float(w_map[bname])
    return lw


def freeze_dev(
    out_root: Path = OUT_ROOT,
    first_dir: Path = V32_ROOT,
    first_members: tuple[int, ...] = (1, 2, 3),
    second_dir: Path = V33_ROOT,
    second_members: tuple[int, ...] = (4, 5, 6),
    model_name: str = "core9_v2a_v32_v33",
) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    device = training_device()
    v2a, m32, m33, _, q_all = _load_all(device, first_dir, first_members, second_dir, second_members)
    qt = torch.from_numpy(q_all).to(device)
    m_all = [*m32, *m33]

    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    dev_issues = np.linspace(split_h + 48, end_h - (HORIZON + 24), 120, dtype=np.int64)
    hist = History.load(int(dev_issues.min()) - 72, int(dev_issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2025)

    n_l = len(EVAL_LEADS)
    sums = {w: {li: {k: 0.0 for k, _ in FIELDS_MAP} for li in range(n_l)} for w in WEIGHT_GRID}
    cnts = {li: {k: 0 for k, _ in FIELDS_MAP} for li in range(n_l)}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, len(dev_issues), 8):
            sl = slice(i, min(i + 8, len(dev_issues)))
            h = dev_issues[sl]
            win = hist.inputs(h)
            b_on = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            p_v3 = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in m_all])
            p_v2a, _ = v2a.predict(win, EVAL_LEADS)
            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            for li in range(n_l):
                for k, col in FIELDS_MAP:
                    cnts[li][k] += int(np.isfinite(truth[:, li, :, col]).sum())
                for w in WEIGHT_GRID:
                    pb = p_v2a[:, li] if w == 0.0 else (p_v3[:, li] if w == 1.0 else _blend_pair(p_v2a[:, li], p_v3[:, li], w))
                    for k, col in FIELDS_MAP:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            sums[w][li][k] += float((np.abs(pb[..., col] - np.nan_to_num(truth[:, li, :, col])) * ok).sum(dtype=np.float64))
            if (i // 8) % 5 == 0:
                LOG.info("Core9 dev 2025: %d/%d starts (%.1fs)", sl.stop, len(dev_issues), time.time() - t0)

    weights_by_band: dict[str, float] = {}
    dev_table: dict[str, dict] = {}
    for bname, (lo, hi) in LEAD_BANDS:
        lis = [li for li, lead in enumerate(EVAL_LEADS) if lo <= int(lead) <= hi]
        best_w, best_obj = 0.67, float("inf")
        scores_w = {}
        for w in WEIGHT_GRID:
            maes = {
                k: sum(sums[w][li][k] for li in lis) / max(1, sum(cnts[li][k] for li in lis))
                for k, _ in FIELDS_MAP
            }
            obj = _norm_obj(maes)
            scores_w[str(w)] = {"obj": round(obj, 6), **{k: round(v, 5) for k, v in maes.items()}}
            if obj < best_obj:
                best_obj = obj
                best_w = float(w)
        weights_by_band[bname] = best_w
        dev_table[bname] = {"selected_w": best_w, "best_obj": round(best_obj, 6), "grid": scores_w}
        LOG.info("Core9 dev band F%s: best_w=%.2f obj=%.6f", bname, best_w, best_obj)

    sel = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": model_name,
        "first_dir": str(first_dir.name),
        "first_members": list(first_members),
        "second_dir": str(second_dir.name),
        "second_members": list(second_members),
        "dev_starts": int(len(dev_issues)),
        "weights_by_band": weights_by_band,
        "anchor_weight": round(float(np.mean(list(weights_by_band.values()))), 6),
        "dev_table": dev_table,
    }
    sel_path = out_root / "selection.json"
    sel_path.write_text(json.dumps(sel, indent=2, allow_nan=False))
    LOG.info("Frozen core9 selection SHA=%s weights=%s", _sha(sel_path), weights_by_band)
    return sel_path


def verify_2026(
    out_root: Path = OUT_ROOT,
    first_dir: Path = V32_ROOT,
    first_members: tuple[int, ...] = (1, 2, 3),
    second_dir: Path = V33_ROOT,
    second_members: tuple[int, ...] = (4, 5, 6),
) -> Path:
    from .verify_reference import reference

    sel_path = out_root / "selection.json"
    sel = json.loads(sel_path.read_text())
    w9_map = {k: float(v) for k, v in sel["weights_by_band"].items()}
    w6_sel = json.loads(ENS6_SEL.read_text())
    w6_map = {k: float(v) for k, v in w6_sel["weights_by_band"].items()}
    lw9 = _lw_from_map(w9_map)
    lw6 = _lw_from_map(w6_map)
    aw9 = float(np.mean(list(w9_map.values())))
    aw6 = float(np.mean(list(w6_map.values())))

    # Copy exact member-1..6.pt + normals.npy + blend.json into out_root for packaging if approved
    files = {}
    src_paths = [*(first_dir / f"member-{k}.pt" for k in first_members), *(second_dir / f"member-{k}.pt" for k in second_members)]
    for k, src in enumerate(src_paths, 1):
        dst = out_root / f"member-{k}.pt"
        if not dst.exists() or _sha(dst) != _sha(src):
            shutil.copyfile(src, dst)
        files[dst.name] = _sha(dst)
    dst_norm = out_root / "normals.npy"
    if not dst_norm.exists() or _sha(dst_norm) != _sha(first_dir / "normals.npy"):
        shutil.copyfile(first_dir / "normals.npy", dst_norm)
    files["normals.npy"] = _sha(dst_norm)
    blend = {"weights_by_band": w9_map, "anchor_weight": round(aw9, 6)}
    (out_root / "blend.json").write_text(json.dumps(blend, indent=2))
    files["blend.json"] = _sha(out_root / "blend.json")

    device = training_device()
    v2a, m32, m33, terrain, q_all = _load_all(device, first_dir, first_members, second_dir, second_members)
    # Also load live fart-core9-v2 baseline (v2a + v3.2 + v3.4) for direct head-to-head check
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    n32_live = np.load(V32_ROOT / "normals.npy", allow_pickle=False)
    m_live32 = [load_v32_checkpoint(V32_ROOT / f"member-{k}.pt", n32_live, coords, radios, device)[0] for k in (1, 2, 3)]
    m_live34 = [load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n32_live, coords, radios, device)[0] for k in (1, 2, 3)]
    lw_c9v2 = _lw_from_map(CORE9_V2_WEIGHTS)
    aw_c9v2 = float(np.mean(list(CORE9_V2_WEIGHTS.values())))
    qt = torch.from_numpy(q_all).to(device)
    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)

    n_i, n_l, n_u = len(issues), len(EVAL_LEADS), len(uscrn_sites)
    names = [k for k, _ in FIELDS_MAP] + ["pop_brier"]

    def _blank(keys: list[str]):
        return {k: (np.zeros((n_i, n_l), np.float64), np.zeros((n_i, n_l), np.int64)) for k in keys}

    a_ref, a_c6, a_c9v2, a_c9 = _blank(names), _blank(names), _blank(names), _blank(names)
    u_ref, u_c6, u_c9v2, u_c9 = _blank(["temp_f"]), _blank(["temp_f"]), _blank(["temp_f"]), _blank(["temp_f"])
    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    ua_ref, ua_c6, ua_c9v2, ua_c9 = [0.0, 0], [0.0, 0], [0.0, 0], [0.0, 0]

    def _proj_uscrn(arr: np.ndarray, h: np.ndarray, lead: int | None = None) -> np.ndarray:
        valid = (h[:, None] + (np.array([lead]) if lead is not None else EVAL_LEADS)).ravel()
        px = uscrn_grid.surface(arr.reshape(-1, len(v2a.ids), arr.shape[-1]), valid, terrain)
        return constrain(px.reshape(len(h), -1, n_u, px.shape[-1]))

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, EVAL_LEADS), device)
            p_v2a, a_v2a = v2a.predict(win, EVAL_LEADS)
            f32, a32 = [], []
            for m in m32:
                sf, af = m(bat, b_on, qt)
                f32.append(sf.cpu().numpy())
                a32.append(af.cpu().numpy())
            f33, a33 = [], []
            for m in m33:
                sf, af = m(bat, b_on, qt)
                f33.append(sf.cpu().numpy())
                a33.append(af.cpu().numpy())
            fl32, al32 = [], []
            for m in m_live32:
                sf, af = m(bat, b_on, qt)
                fl32.append(sf.cpu().numpy())
                al32.append(af.cpu().numpy())
            fl34, al34 = [], []
            for m in m_live34:
                sf, af = m(bat, b_on, qt)
                fl34.append(sf.cpu().numpy())
                al34.append(af.cpu().numpy())
            p_v32 = _combine_ensemble(fl32)
            p_c9v2_pool = _combine_ensemble([*fl32, *fl34])
            p_v3_all = _combine_ensemble([*f32, *f33])
            p_c6 = blend_core_series(p_v2a, p_v32, lw6)
            p_c9v2 = blend_core_series(p_v2a, p_c9v2_pool, lw_c9v2)
            p_c9 = blend_core_series(p_v2a, p_v3_all, lw9)
            a_v32 = np.mean(al32, axis=0).astype(np.float32)
            a_c9v2_pool = np.mean([*al32, *al34], axis=0).astype(np.float32)
            a_v3_all = np.mean([*a32, *a33], axis=0).astype(np.float32)
            anc6 = (1.0 - aw6) * a_v2a + aw6 * a_v32
            anc9v2 = (1.0 - aw_c9v2) * a_v2a + aw_c9v2 * a_c9v2_pool
            anc9 = (1.0 - aw9) * a_v2a + aw9 * a_v3_all

            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            for li in range(n_l):
                for k, col in FIELDS_MAP:
                    ok = np.isfinite(truth[:, li, :, col])
                    if ok.any():
                        cnt = ok.sum(axis=1)
                        for dst, arr in ((a_ref, p_v2a), (a_c6, p_c6), (a_c9v2, p_c9v2), (a_c9, p_c9)):
                            dst[k][0][sl, li] = (np.abs(arr[:, li, :, col] - np.nan_to_num(truth[:, li, :, col])) * ok).sum(axis=1, dtype=np.float64)
                            dst[k][1][sl, li] = cnt
                # USCRN T
                ti = h + EVAL_LEADS[li] - t_start
                uy = uscrn_obs[ti, :, 0]
                ok_u = np.isfinite(uy)
                if ok_u.any():
                    cnt_u = ok_u.sum(axis=1)
                    for dst, arr in ((u_ref, p_v2a), (u_c6, p_c6), (u_c9v2, p_c9v2), (u_c9, p_c9)):
                        pu = _proj_uscrn(arr[:, li : li + 1], h, int(EVAL_LEADS[li]))[:, 0, :, 0]
                        dst["temp_f"][0][sl, li] = (np.abs(pu - np.nan_to_num(uy)) * ok_u).sum(axis=1, dtype=np.float64)
                        dst["temp_f"][1][sl, li] = cnt_u
            # Upper-air T
            stamp = (h - hist.start - win.age) // 12
            valid_u = stamp[:, None] + UPPER_STEPS
            u_obs = hist.upper[valid_u][..., lvl_idx, 0]
            ok_ua = np.isfinite(u_obs)
            if ok_ua.any():
                c_ua = int(ok_ua.sum())
                for dst, anc in ((ua_ref, a_v2a), (ua_c6, anc6), (ua_c9v2, anc9v2), (ua_c9, anc9)):
                    dst[0] += float((np.abs(anc[..., lvl_idx, 0] - np.nan_to_num(u_obs)) * ok_ua).sum(dtype=np.float64))
                    dst[1] += c_ua
            if (i // 8) % 8 == 0:
                LOG.info("Core9 test 2026: %d/%d starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weeks = issues // 168

    def _agg(d, k, li=None):
        s, c = d[k]
        if li is None:
            return float(s.sum() / max(1, c.sum()))
        return float(s[:, li].sum() / max(1, c[:, li].sum()))

    def _ci_pair(d_new, d_old, k):
        sn, cn = d_new[k]
        so, _ = d_old[k]
        return _bootstrap_mae_diff(sn.sum(axis=1) - so.sum(axis=1), cn.sum(axis=1), weeks)

    summary = {"asos": {}, "uscrn_temp_f": {}, "ua_T": {
        "v2a": round(ua_ref[0] / max(1, ua_ref[1]), 4),
        "core6": round(ua_c6[0] / max(1, ua_c6[1]), 4),
        "core9_v2": round(ua_c9v2[0] / max(1, ua_c9v2[1]), 4),
        "core9": round(ua_c9[0] / max(1, ua_c9[1]), 4),
    }}
    for k, _ in FIELDS_MAP:
        lo_v, hi_v = _ci_pair(a_c9, a_ref, k)
        lo_6, hi_6 = _ci_pair(a_c9, a_c6, k)
        lo_92, hi_92 = _ci_pair(a_c9, a_c9v2, k)
        summary["asos"][k] = {
            "v2a": round(_agg(a_ref, k), 5),
            "core6": round(_agg(a_c6, k), 5),
            "core9_v2": round(_agg(a_c9v2, k), 5),
            "core9": round(_agg(a_c9, k), 5),
            "ci95_c9_minus_v2a": [round(lo_v, 5), round(hi_v, 5)],
            "ci95_c9_minus_c6": [round(lo_6, 5), round(hi_6, 5)],
            "ci95_c9_minus_c9v2": [round(lo_92, 5), round(hi_92, 5)],
        }
    ulo_v, uhi_v = _ci_pair(u_c9, u_ref, "temp_f")
    ulo_6, uhi_6 = _ci_pair(u_c9, u_c6, "temp_f")
    ulo_92, uhi_92 = _ci_pair(u_c9, u_c9v2, "temp_f")
    summary["uscrn_temp_f"] = {
        "v2a": round(_agg(u_ref, "temp_f"), 5),
        "core6": round(_agg(u_c6, "temp_f"), 5),
        "core9_v2": round(_agg(u_c9v2, "temp_f"), 5),
        "core9": round(_agg(u_c9, "temp_f"), 5),
        "ci95_c9_minus_v2a": [round(ulo_v, 5), round(uhi_v, 5)],
        "ci95_c9_minus_c6": [round(ulo_6, 5), round(uhi_6, 5)],
        "ci95_c9_minus_c9v2": [round(ulo_92, 5), round(uhi_92, 5)],
    }

    checks_vs_v2a = {
        "asos_all_4_lower": all(summary["asos"][k]["core9"] < summary["asos"][k]["v2a"] for k, _ in FIELDS_MAP),
        "uscrn_temp_lower": summary["uscrn_temp_f"]["core9"] < summary["uscrn_temp_f"]["v2a"],
        "ua_temp_lower": summary["ua_T"]["core9"] < summary["ua_T"]["v2a"],
        "no_ci95_regression": all(summary["asos"][k]["ci95_c9_minus_v2a"][0] <= 0 for k, _ in FIELDS_MAP) and summary["uscrn_temp_f"]["ci95_c9_minus_v2a"][0] <= 0,
    }
    beats_core6 = (
        sum(1 for k, _ in FIELDS_MAP if summary["asos"][k]["core9"] < summary["asos"][k]["core6"]) >= 3
        and summary["uscrn_temp_f"]["core9"] <= summary["uscrn_temp_f"]["core6"] + 0.002
    )
    beats_core9_v2 = (
        all(summary["asos"][k]["core9"] < summary["asos"][k]["core9_v2"] for k, _ in FIELDS_MAP)
        and summary["uscrn_temp_f"]["core9"] < summary["uscrn_temp_f"]["core9_v2"]
        and summary["ua_T"]["core9"] <= summary["ua_T"]["core9_v2"]
        and summary["uscrn_temp_f"]["ci95_c9_minus_c9v2"][1] <= 0.0
    )
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(checks_vs_v2a.values()),
        "beats_core6": bool(beats_core6),
        "beats_core9_v2": bool(beats_core9_v2),
        "last_valid": int(issues.max() + EVAL_LEADS.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "blend": blend,
        "selection_sha256": _sha(sel_path),
        "gate_checks": checks_vs_v2a,
        "summary": summary,
    }
    for fn in ("verification_2026.json", "verification.json"):
        (out_root / fn).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("CORE9 APPROVED=%s BEATS_CORE6=%s BEATS_CORE9_V2=%s ua_T=%s", report["approved"], beats_core6, beats_core9_v2, summary["ua_T"])
    LOG.info("CORE9 summary: %s", json.dumps(summary))
    return out_root / "verification_2026.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=("dev", "verify", "all"))
    ap.add_argument("--first-dir", type=Path, default=V32_ROOT)
    ap.add_argument("--first-members", type=str, default="1,2,3")
    ap.add_argument("--second-dir", type=Path, default=V33_ROOT)
    ap.add_argument("--second-members", type=str, default="4,5,6")
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--model-name", type=str, default="core9_v2a_v32_v33")
    args = ap.parse_args()
    first_members = tuple(int(x) for x in args.first_members.split(","))
    second_members = tuple(int(x) for x in args.second_members.split(","))
    if args.cmd in ("dev", "all"):
        freeze_dev(args.out, args.first_dir, first_members, args.second_dir, second_members, args.model_name)
    if args.cmd in ("verify", "all"):
        verify_2026(args.out, args.first_dir, first_members, args.second_dir, second_members)


if __name__ == "__main__":
    main()
