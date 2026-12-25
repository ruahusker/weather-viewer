"""Train, freeze & verify PlainsNet-v3.3 (m4..m6, diverse higher-capacity bias-free 11yr).

Pairs with fart-conus-v2a (3m) and PlainsNet-v3.2 (3m) to evaluate a 9-member
bias-free observation-only core ensemble on untouched 2026 ASOS + rural USCRN.

Observation-only: zero HRRR, NWP, reanalysis, or USCRN in training or selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import train_plains_v32 as v32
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
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v33_plains_11yr_bf"
V32_ROOT = ROOT / "training" / "priority_20261225" / "v32_plains_11yr_bf"

MEMBER_SPECS_V33 = (
    {"member": 4, "depth": 4, "dropout": 0.140, "upstream": True, "adaptive": True, "evolve": True, "seed": 33101, "lr": 8.0e-4},
    {"member": 5, "depth": 3, "dropout": 0.130, "upstream": True, "adaptive": False, "evolve": True, "seed": 33202, "lr": 8.5e-4},
    {"member": 6, "depth": 3, "dropout": 0.135, "upstream": True, "adaptive": True, "evolve": True, "seed": 33303, "lr": 8.0e-4},
)


def _blend_groups(p_v2a: np.ndarray, p_v32: np.ndarray, p_v33: np.ndarray) -> np.ndarray:
    """Equal 9-member ensemble combining 3 v2a + 3 v3.2 + 3 v3.3 members."""
    acc = None
    for part in (p_v2a, p_v32, p_v33):
        f = part.copy()
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
        acc = f if acc is None else acc + f
    acc /= 3.0
    acc[..., 9] = np.sqrt(np.maximum(0.0, acc[..., 9] - acc[..., 0] ** 2))
    acc[..., 11] /= np.maximum(1.0e-9, acc[..., 10])
    return constrain(acc)


def train_all(steps: int = 18000, batch_size: int = 12, queries: int = 80) -> None:
    orig_out = v32.OUT_ROOT
    v32.OUT_ROOT = OUT_ROOT
    try:
        for spec in MEMBER_SPECS_V33:
            v32.train_member(spec, steps=steps, batch_size=batch_size, queries=queries)
    finally:
        v32.OUT_ROOT = orig_out


def freeze_selection() -> Path:
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    normals = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    files, metas = {"normals.npy": v32._sha(OUT_ROOT / "normals.npy")}, []
    for m in (4, 5, 6):
        p = OUT_ROOT / f"member-{m}.pt"
        _, meta = v32.load_v32_checkpoint(p, normals, coords, radios, "cpu")
        assert meta["split"] <= parse_date("2025-01-01")
        files[p.name] = v32._sha(p)
        metas.append(meta)
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "PlainsNet-v3.3-11yr-BiasFree-m4m6",
        "files": files,
        "source_sha256": {
            "buoy_graft.py": v32._sha(Path(__file__).with_name("buoy_graft.py")),
            "train_plains_v32.py": v32._sha(Path(__file__).with_name("train_plains_v32.py")),
            "train_plains_v33.py": v32._sha(Path(__file__)),
        },
        "members": metas,
        "chronology": "train=2014-2024 (11yr joint buoys, bias-free adapter, GAUGE_QC), dev=2025, test=2026 ASOS+USCRN (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN PlainsNet-v3.3 selection.json SHA-256: %s", v32._sha(sel_path))
    return sel_path


def verify_2026() -> Path:
    from .verify_reference import reference

    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if v32._sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen v3.3 artifact changed: {fn}")

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    n33 = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    n32 = np.load(V32_ROOT / "normals.npy", allow_pickle=False)
    m33 = [v32.load_v32_checkpoint(OUT_ROOT / f"member-{m}.pt", n33, coords, radios, device)[0] for m in (4, 5, 6)]
    m32 = [v32.load_v32_checkpoint(V32_ROOT / f"member-{m}.pt", n32, coords, radios, device)[0] for m in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{m}.pt" for m in (1, 2, 3)])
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

    variants = ("v2a_core", "v33", "ens9")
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

            p_v33 = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in m33])
            p_v32 = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in m32])
            p_v2a, _ = v2a.predict(win, EVAL_LEADS)
            p_ens9 = _blend_groups(p_v2a, p_v32, p_v33)

            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            preds_a = {"v2a_core": p_v2a, "v33": p_v33, "ens9": p_ens9}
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
                e33, c33 = stores["v33"][k][0][:, li], stores["v33"][k][1][:, li]
                e9, c9 = stores["ens9"][k][0][:, li], stores["ens9"][k][1][:, li]
                row[k] = {
                    "pairs": int(cr.sum()),
                    "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                    "v33": round(float(e33.sum() / max(1, c33.sum())), 5),
                    "ens9": round(float(e9.sum() / max(1, c9.sum())), 5),
                    "ci95_ens9_minus_v2a": _bootstrap_mae_diff(e9 - er, cr, weeks),
                }
            out[str(int(lead))] = row
        return out

    asos_out = _summarize(asos, names)
    uscrn_out = _summarize(uscrn, ["temp_f", "pop_brier"])
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": v32._sha(sel_path),
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(n_u),
        "first_issue": instant(int(issues.min())).isoformat(),
        "last_issue": instant(int(issues.max())).isoformat(),
        "asos": asos_out,
        "uscrn": uscrn_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    for l in ("1", "6", "12", "24", "36", "48", "60"):
        ta, da, wa, pa = (asos_out[l][k] for k in ("temp_f", "dew_f", "wind_mph", "pressure_hpa"))
        tu = uscrn_out[l]["temp_f"]
        LOG.info(
            "F%02d ASOS T %.3f->%.3f (v33 %.3f) %s | Td %.3f->%.3f | W %.3f->%.3f | P %.3f->%.3f | USCRN T %.3f->%.3f %s",
            int(l), ta["v2a_core"], ta["ens9"], ta["v33"], ta["ci95_ens9_minus_v2a"],
            da["v2a_core"], da["ens9"], wa["v2a_core"], wa["ens9"], pa["v2a_core"], pa["ens9"],
            tu["v2a_core"], tu["ens9"], tu["ci95_ens9_minus_v2a"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=18000)
    pt.add_argument("--batch", type=int, default=12)
    pt.add_argument("--queries", type=int, default=80)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        train_all(args.steps, args.batch, args.queries)
    elif args.cmd == "freeze":
        freeze_selection()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
