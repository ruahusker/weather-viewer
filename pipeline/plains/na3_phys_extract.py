"""Precompute row-aligned 3D `NeuralAtmos-v3` physics for hydro/QPF/gust datasets.

Extracts the 14 `ATMOS_PHYS_KEYS` fields from frozen `NeuralAtmos-v3`
(`F00..F18` at 1h, `F21..F66` at 3h; 38 Pacific+Atlantic buoys, GOES-19,
F00 NEXRAD, NOAA-20/21 ATMS) bilinearly sampled at the exact `1080` station
coordinates in `strict18/hydro`, `blend/hydro`, and `blend/test_hydro`.

Outputs under `ROOT / "training" / "na3_phys_hydro_20261230"`:
  - `strict18_2020_2024.npy` : `(N_tr, N_leads, N_ids, 14)` float16 (~1.04 GB)
  - `dev_2025.npy`           : `(N_dv, N_leads, N_ids, 14)` float16 (~215 MB)
  - `test_2026.npy`          : `(N_te, N_leads, N_ids, 14)` float16 (~208 MB)
  - `gust_na3_phys.npz`      : compact float16 arrays aligned 1-to-1 with
                               `train_gusts.examples()` (~45-60 MB for M1 Pro!)
  - `meta.json`

Absolute boundary: 100% observation-only inputs. Zero HRRR, GFS, ERA5, NWP,
reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from . import arctic
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .gust_archive import verified_maxima
from .neural_atmos import sample_sites
from .plains_v8 import build_na_v3_inputs_from_arrays, load_neural_atmos_v3_core
from .records import History, coordinates, target_ids
from .refl_gen_v2 import ATMOS_PHYS_KEYS, extract_atmos_v2_physics
from .refl_gen_v3 import KNOT_LEADS_PHYS_V3
from .train_neural_atmos_v2 import _load_goes_years
from .train_neural_atmos_v3 import _load_atms_years, _load_f00_refl_years
from .train_plains_v7 import _build_na_v2_analyzer, _slice_goes_u8
from .train_plains_v8 import (
    _buoy_coords_38,
    _load_buoy_range_38,
    _slice_obs_for_na_v3,
    _slice_sensor_u8,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "na3_phys_hydro_20261230"
NA_V3_CKPT_DEFAULT = ROOT / "training" / "neural_atmos_v3_mA_20261229" / "best_ema.pt"
GOES_DIR = ROOT / "goes_v2"
F00_REFL_DIR = ROOT / "f00_refl_v2"
ATMS_DIR = ROOT / "atms_v2"
N_PHYS = len(ATMOS_PHYS_KEYS)  # 14

SPLITS = (
    ("strict18_2020_2024", ROOT / "training" / "strict18" / "hydro", "train_phys"),
    ("dev_2025", ROOT / "training" / "blend" / "hydro", "dev_phys"),
    ("test_2026", ROOT / "training" / "blend" / "test_hydro", "test_phys"),
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _lead_interp_weights(
    target_leads: Sequence[int],
    knot_leads: Sequence[int] = KNOT_LEADS_PHYS_V3,
) -> list[tuple[int, int, float]]:
    """Precompute `(idx0, idx1, weight_1)` linear interpolation map for each target lead."""
    knots = [int(k) for k in knot_leads]
    plan: list[tuple[int, int, float]] = []
    for h in target_leads:
        hv = int(h)
        if hv <= knots[0]:
            plan.append((0, 0, 0.0))
        elif hv >= knots[-1]:
            plan.append((len(knots) - 1, len(knots) - 1, 0.0))
        else:
            for i in range(len(knots) - 1):
                if knots[i] <= hv <= knots[i + 1]:
                    span = knots[i + 1] - knots[i]
                    w1 = 0.0 if span == 0 else float(hv - knots[i]) / float(span)
                    plan.append((i, i + 1, w1))
                    break
    return plan


def _interp_site_phys(
    knot_phys: np.ndarray,
    interp_plan: list[tuple[int, int, float]],
) -> np.ndarray:
    """Interpolate `(B, K, N_ids, 14)` site physics to `(B, len(interp_plan), N_ids, 14)`."""
    bsz, _, n_ids, n_ch = knot_phys.shape
    out = np.empty((bsz, len(interp_plan), n_ids, n_ch), dtype=np.float32)
    for li, (i0, i1, w1) in enumerate(interp_plan):
        if i0 == i1 or w1 == 0.0:
            out[:, li] = knot_phys[:, i0]
        else:
            out[:, li] = (1.0 - w1) * knot_phys[:, i0] + w1 * knot_phys[:, i1]
    return out


def _read_split_spec(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    meta = json.loads((folder / "cases.json").read_text())
    src = meta["source"]
    start, end, stride = int(src["start"]), int(src["end"]), int(meta["stride"])
    ids = np.asarray(src["ids"], dtype=np.int64)
    rows = np.load(folder / "cases.npy", mmap_mode="r", allow_pickle=False)
    # Read actual leads from first start block so we match exact archive layout
    first_start = int(rows["start"][0])
    m0 = rows["start"][: len(ids) * 32] == first_start
    leads = np.unique(rows["lead"][: len(ids) * 32][m0]).astype(np.int64)
    issues = np.arange(start, end - int(leads.max()), stride, dtype=np.int64)
    expected = len(issues) * len(leads) * len(ids)
    if len(rows) != expected:
        raise ValueError(
            f"Layout mismatch in {folder}: count={len(rows)} != {len(issues)}*{len(leads)}*{len(ids)}={expected}"
        )
    # Sanity-check exact alignment on first and last row
    if int(rows["start"][0]) != int(issues[0]) or int(rows["start"][-1]) != int(issues[-1]):
        raise ValueError(f"Start mismatch in {folder}")
    if int(rows["lead"][0]) != int(leads[0]) or int(rows["lead"][-1]) != int(leads[-1]):
        raise ValueError(f"Lead mismatch in {folder}")
    return issues, leads, ids, meta


@torch.inference_mode()
def _extract_split(
    name: str,
    folder: Path,
    out_path: Path,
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
    q_all: np.ndarray,
    s_coords: np.ndarray,
    device: torch.device,
    *,
    chunk: int = 8,
) -> tuple[dict, np.ndarray]:
    issues, leads, ids, meta = _read_split_spec(folder)
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(s_coords[ids, :2]).items()}
    interp_plan = _lead_interp_weights(leads.tolist(), KNOT_LEADS_PHYS_V3)
    k_len = len(KNOT_LEADS_PHYS_V3)
    ny, nx = an.grid.ny, an.grid.nx
    n_iss = len(issues)

    arr = np.empty((n_iss, len(leads), len(ids), N_PHYS), dtype=np.float16)
    t0 = last_t = time.monotonic()
    g_hits = r_hits = a_hits = 0

    for i in range(0, n_iss, chunk):
        now_t = time.monotonic()
        thermal_backoff(now_t - last_t)
        last_t = now_t
        j = min(n_iss, i + chunk)
        hb = issues[i:j]
        bsz = len(hb)
        kw = _slice_obs_for_na_v3(hist, a_surf, a_raob, s_lo, buoy_obs_38, buoy_first, hb, q_all)
        goes_u8 = _slice_goes_u8(goes_tbl, hb, ny, nx, use_goes=True)
        refl_u8 = _slice_sensor_u8(refl_tbl, hb, 2, ny, nx, enabled=True)
        atms_u8 = _slice_sensor_u8(atms_tbl, hb, 6, ny, nx, enabled=True)
        if goes_u8 is not None:
            g_hits += int((goes_u8[:, 4] != 0).any(axis=(1, 2)).sum())
        if refl_u8 is not None:
            r_hits += int((refl_u8[:, 1] != 0).any(axis=(1, 2)).sum())
        if atms_u8 is not None:
            a_hits += int((atms_u8[:, 5] != 0).any(axis=(1, 2)).sum())
        s0_t, ctx_t = build_na_v3_inputs_from_arrays(
            an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw
        )
        ih_t = torch.from_numpy(hb).to(device)
        traj, aux = na_core(s0_t, ctx_t, ih_t, KNOT_LEADS_PHYS_V3, short_1h_until=18, return_aux=True)

        knot_site = np.empty((bsz, k_len, len(ids), N_PHYS), dtype=np.float32)
        for ki in range(k_len):
            p14 = extract_atmos_v2_physics(
                na_core, traj[:, ki], ctx_t, aux["wet_logit"][:, ki], aux["sat700_logit"][:, ki]
            )
            # sample_sites -> (B, 14, N_ids) -> transpose to (B, N_ids, 14)
            knot_site[:, ki] = sample_sites(p14, s_cfg).permute(0, 2, 1).cpu().numpy()
        lead_site = _interp_site_phys(knot_site, interp_plan)
        if not np.isfinite(lead_site).all():
            raise RuntimeError(f"Non-finite NeuralAtmos-v3 physics in {name} at batch {i}:{j}")
        arr[i:j] = np.clip(lead_site, -50.0, 50.0).astype(np.float16)

        if i == 0 or (i // chunk + 1) % 30 == 0 or j == n_iss:
            LOG.info(
                "  %s %d/%d (goes=%d refl=%d atms=%d, %.1fs)",
                name, j, n_iss, g_hits, r_hits, a_hits, time.monotonic() - t0,
            )

    tmp = out_path.with_suffix(".partial.npy")
    np.save(tmp, arr, allow_pickle=False)
    tmp.replace(out_path)
    info = {
        "file": out_path.name,
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "bytes": int(arr.nbytes),
        "issues": [int(issues[0]), int(issues[-1])],
        "leads": leads.tolist(),
        "n_ids": int(len(ids)),
        "goes_hits": int(g_hits),
        "refl_hits": int(r_hits),
        "atms_hits": int(a_hits),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "source_count": int(meta["count"]),
    }
    LOG.info("Saved %s %s (%.1f MB) in %.1fs", out_path.name, arr.shape, arr.nbytes / 1e6, info["elapsed_s"])
    return info, arr


def _extract_gust_slice(folder: Path, phys_arr: np.ndarray) -> np.ndarray:
    """Slice `(N_iss, N_leads, N_ids, 14)` identically to `train_gusts.examples()`."""
    issues, leads, ids, meta = _read_split_spec(folder)
    start = int(meta["source"]["start"])
    end = int(meta["source"]["end"])
    y = verified_maxima(start, end, ids)
    valid = issues[:, None] + leads[None, :]
    labels = y[valid - start]
    batch, j, site = np.where(np.isfinite(labels))
    sel = np.ascontiguousarray(phys_arr[batch, j, site], dtype=np.float16)
    LOG.info("  gust slice %s: %d rows (%.1f MB)", folder.name, len(sel), sel.nbytes / 1e6)
    return sel


def cmd_extract(
    na3_ckpt: Path,
    goes_dir: Path,
    f00_dir: Path,
    atms_dir: Path,
    out_dir: Path,
    *,
    chunk: int = 8,
    export_gust: bool = True,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    sites = catalog()
    s_coords = coordinates(sites["surface"])
    b_coords = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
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

    all_specs = [_read_split_spec(folder) for _, folder, _ in SPLITS]
    h_min = min(int(sp[0][0]) for sp in all_specs) - 72
    h_max = max(int(sp[0][-1]) for sp in all_specs) + 72
    LOG.info("Loading History [%d..%d] for hydro/gust NA-v3 physics extraction...", h_min, h_max)
    hist = History.load(h_min, h_max)
    a_surf, a_raob, _ = arctic.history(h_min, h_max)
    buoy_obs_38, _, buoy_first = _load_buoy_range_38(2020, 2026)

    meta_out: dict = {
        "created_utc": datetime.now(UTC).isoformat(),
        "na3_ckpt": str(na3_ckpt),
        "na3_ckpt_sha256": _sha(na3_ckpt),
        "phys_keys": list(ATMOS_PHYS_KEYS),
        "knot_leads": list(KNOT_LEADS_PHYS_V3),
        "short_1h_until": 18,
        "splits": {},
    }
    gust_arrays: dict[str, np.ndarray] = {}
    for name, folder, gust_key in SPLITS:
        out_path = out_dir / f"{name}.npy"
        info, arr = _extract_split(
            name, folder, out_path, na_core, an, hist, a_surf, a_raob, h_min,
            buoy_obs_38, buoy_first, goes_tbl, f00_tbl, atms_tbl, q_all, s_coords, device,
            chunk=chunk,
        )
        meta_out["splits"][name] = info
        if export_gust:
            gust_arrays[gust_key] = _extract_gust_slice(folder, arr)
        del arr

    if export_gust:
        gust_path = out_dir / "gust_na3_phys.npz"
        tmp = gust_path.with_suffix(".partial.npz")
        np.savez(tmp, **gust_arrays)
        tmp.replace(gust_path)
        meta_out["gust_na3_phys"] = {
            "file": gust_path.name,
            "bytes": int(gust_path.stat().st_size),
            "sha256": _sha(gust_path),
            "shapes": {k: list(v.shape) for k, v in gust_arrays.items()},
        }
        LOG.info("Saved %s (%.1f MB): %s", gust_path.name, gust_path.stat().st_size / 1e6, meta_out["gust_na3_phys"]["shapes"])

    (out_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    LOG.info("NA3_PHYS_EXTRACT DONE -> %s", out_dir)


def cmd_smoke() -> None:
    """Fast CPU check of knot interpolation and exact bilinear `sample_sites` shape."""
    target_leads = [1, 2, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48, 54, 60]
    plan = _lead_interp_weights(target_leads, KNOT_LEADS_PHYS_V3)
    knot_vals = np.zeros((2, len(KNOT_LEADS_PHYS_V3), 5, N_PHYS), dtype=np.float32)
    for ki, kh in enumerate(KNOT_LEADS_PHYS_V3):
        knot_vals[:, ki, :, :] = float(kh)
    out = _interp_site_phys(knot_vals, plan)
    for li, lh in enumerate(target_leads):
        assert np.allclose(out[:, li], float(lh)), f"Lead {lh} interp mismatch"
    # Verify non-knot interpolation (e.g. F20 between F18 and F21)
    p20 = _lead_interp_weights([20], KNOT_LEADS_PHYS_V3)
    assert np.allclose(_interp_site_phys(knot_vals, p20)[:, 0], 20.0)
    # Verify sample_sites tensor layout (B, 14, NY, NX) -> (B, N_ids, 14)
    ny, nx = 8, 12
    field = torch.randn(2, N_PHYS, ny, nx)
    cfg = {
        "x0": torch.tensor([1, 5, 9], dtype=torch.long),
        "y0": torch.tensor([2, 3, 6], dtype=torch.long),
        "x1": torch.tensor([2, 6, 10], dtype=torch.long),
        "y1": torch.tensor([3, 4, 7], dtype=torch.long),
        "w00": torch.tensor([0.25, 0.5, 1.0]),
        "w10": torch.tensor([0.25, 0.5, 0.0]),
        "w01": torch.tensor([0.25, 0.0, 0.0]),
        "w11": torch.tensor([0.25, 0.0, 0.0]),
    }
    sampled = sample_sites(field, cfg).permute(0, 2, 1)
    assert sampled.shape == (2, 3, N_PHYS) and torch.isfinite(sampled).all()
    LOG.info("na3_phys_extract SMOKE OK: leads=%d n_phys=%d sampled=%s", len(target_leads), N_PHYS, tuple(sampled.shape))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--na3-ckpt", type=Path, default=NA_V3_CKPT_DEFAULT)
    p.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    p.add_argument("--f00-dir", type=Path, default=F00_REFL_DIR)
    p.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--no-gust", action="store_true")
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke()
        return
    cmd_extract(
        args.na3_ckpt, args.goes_dir, args.f00_dir, args.atms_dir, args.out,
        chunk=args.chunk, export_gust=not args.no_gust,
    )


if __name__ == "__main__":
    main()
