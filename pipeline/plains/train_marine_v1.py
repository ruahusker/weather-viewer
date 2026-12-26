"""Item 2B: Train & strictly validate Pacific moored-buoy MarineForecaster on 2014-2026 NDBC archive.

Uses the existing 14 Pacific moorings (`46001..46089`) already archived in
`data/plains/conus/ndbc/v1/2014..2026.npz` (100% observation-only, zero NWP).
Follows exact `marine_forecast.py` / `verify_marine.py` split:
  - Train: 2014-2023 (seeds 303, 498)
  - Dev: 2024 (selects best checkpoint & offshore pressure_radius_km)
  - Test: 2025 AND untouched 2026 (station MAE vs persist & trend + weeks_beating_both
    + leave-one-buoy-out spatial CV + bit-for-bit zero CONUS land change assertion)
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
from torch import nn

from . import buoys
from . import marine_forecast as marine
from .marine_interpolation import offshore
from .verify_marine import verify as verify_pacific_archive

LOG = logging.getLogger(__name__)
OUT_ROOT = buoys.ROOT / "training" / "physics_20261226" / "w19_marine_v1"
ARCHIVE_OUT = buoys.ROOT / "training" / "physics_20261226" / "pacific_archive_v1"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _epoch(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp()) // 3600


def prepare_archive(out_dir: Path) -> tuple[Path, list[str], np.ndarray]:
    """Convert 2014-2026 ndbc/v1/*.npz Pacific moorings into verify_marine format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_keys = list(buoys.STATIONS.keys())
    pac_idx = [i for i, k in enumerate(all_keys) if buoys.STATIONS[k][0] > 25 and buoys.STATIONS[k][1] < -115]
    pac_ids = [all_keys[i] for i in pac_idx]
    pac_ll = np.array([buoys.STATIONS[k] for k in pac_ids], dtype=np.float32)  # (lat, lon)

    chunks = []
    first_hr = None
    for yr in range(2014, 2027):
        p = buoys.FOLDER / f"{yr}.npz"
        if not p.is_file():
            raise FileNotFoundError(f"Missing NDBC archive {p}")
        z = np.load(p, allow_pickle=False)
        if first_hr is None:
            first_hr = int(z["first"])
        obs = z["observations"][:, pac_idx]  # (H, 14, 5): PRES, ATMP, DEWP, u, v
        # Reorder to marine.INPUTS = ("PRES_hPa", "U_ms", "V_ms", "ATMP_C")
        arr = np.stack((obs[..., 0], obs[..., 3], obs[..., 4], obs[..., 1]), axis=-1).astype(np.float32)
        chunks.append(arr)
    full = np.concatenate(chunks, axis=0)
    # Trim trailing hours if 2026 isn't full year so manifest stays strictly < 2027 - 9d
    max_len = (_epoch(2027) - 10 * 24) - first_hr + 1
    if len(full) > max_len:
        full = full[:max_len]
    through_hr = first_hr + len(full) - 1
    # Verify manifest bounds match verify_marine._load
    assert first_hr == _epoch(2014), f"Unexpected first hour {first_hr}"
    assert _epoch(2026) <= through_hr < _epoch(2027) - 9 * 24

    npy_path = out_dir / "stations.npy"
    np.save(npy_path, full, allow_pickle=False)
    manifest = {
        "fields": list(marine.INPUTS),
        "first": int(first_hr),
        "through": int(through_hr),
        "stations": {k: [float(buoys.STATIONS[k][0]), float(buoys.STATIONS[k][1])] for k in pac_ids},
        "prepared": _sha(npy_path),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    LOG.info("Prepared Pacific archive: %s shape=%s through=%d", npy_path, full.shape, through_hr)
    return npy_path, pac_ids, pac_ll


def _batch_loss(pred: torch.Tensor, anchor: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    scale = pred.new_tensor(marine.residual_scale())[None, :, None, :]
    delta_true = (truth - anchor[:, None]) / scale
    ok = torch.isfinite(delta_true)
    if not ok.any():
        return pred.new_zeros(())
    # Smooth L1 (Huber) weighted slightly higher on pressure for synoptic skill
    err = (pred - delta_true.nan_to_num(0.0)).abs()
    huber = torch.where(err < 1.0, 0.5 * err * err, err - 0.5)
    w = pred.new_tensor([1.5, 1.0, 1.0])[None, None, None, :]
    return (huber * w * ok.float()).sum() / (ok.float() * w).sum().clamp_min(1.0)


def _train_seed(
    seed: int,
    data: np.ndarray,
    first_hr: int,
    sites_latlon: np.ndarray,
    out_dir: Path,
    steps: int = 1200,
    batch_size: int = 64,
) -> Path:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_lo = _epoch(2014) + marine.HISTORY
    tr_hi = _epoch(2024) - marine.LEADS
    dv_lo = _epoch(2024) + marine.HISTORY
    dv_hi = _epoch(2025) - marine.LEADS
    tr_issues = np.arange(tr_lo, tr_hi, dtype=np.int64)
    dv_issues = np.arange(dv_lo, dv_hi, 6, dtype=np.int64)  # 6-hourly dev checks
    hours = np.arange(marine.LEADS, dtype=np.int64)

    net = marine.MarineForecaster(sites_latlon)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    best_dev = float("inf")
    best_path = out_dir / f"member-{seed}.pt"
    t0 = time.monotonic()

    def eval_dev() -> float:
        net.eval()
        tot, n = 0.0, 0
        with torch.inference_mode():
            for i in range(0, len(dv_issues), 128):
                hb = dv_issues[i : i + 128]
                idx = hb[:, None] - first_hr
                hist = data[idx - np.arange(marine.HISTORY, 0, -1)]
                x_np, anc_np = marine.history_features(hist, hb)
                y_np = data[idx + hours, :, :3]
                pred = net(torch.from_numpy(x_np))
                anc = torch.from_numpy(anc_np)
                y = torch.from_numpy(y_np)
                tot += float(_batch_loss(pred, anc, y).item()) * len(hb)
                n += len(hb)
        net.train()
        return tot / max(1, n)

    net.train()
    for step in range(1, steps + 1):
        hb = rng.choice(tr_issues, size=batch_size, replace=False)
        idx = hb[:, None] - first_hr
        hist = data[idx - np.arange(marine.HISTORY, 0, -1)]
        x_np, anc_np = marine.history_features(hist, hb)
        y_np = data[idx + hours, :, :3]
        opt.zero_grad(set_to_none=True)
        pred = net(torch.from_numpy(x_np))
        loss = _batch_loss(pred, torch.from_numpy(anc_np), torch.from_numpy(y_np))
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps:
            dv = eval_dev()
            LOG.info("Marine seed=%d step=%d/%d train=%.4f dev=%.4f elapsed=%.1fs",
                     seed, step, steps, loss.item(), dv, time.monotonic() - t0)
            if dv < best_dev:
                best_dev = dv
                torch.save(net.state_dict(), best_path)
    return best_path


def _lobo_offshore_cv(
    data: np.ndarray,
    first_hr: int,
    pac_ll: np.ndarray,
    radii: tuple[float, ...] = (160.0, 270.0, 400.0, 550.0),
) -> dict:
    """Leave-one-buoy-out spatial interpolation CV on 2024 dev -> pick radius -> test 2026."""
    # Equirectangular km around centroid for local offshore distances
    lat0 = float(pac_ll[:, 0].mean())
    lon0 = float(pac_ll[:, 1].mean())
    x_km = (pac_ll[:, 1] - lon0) * 111.2 * np.cos(np.radians(lat0))
    y_km = (pac_ll[:, 0] - lat0) * 111.2
    sites_km = np.column_stack((x_km, y_km)).astype(np.float64)

    def eval_year(yr: int, radius: float, stride: int = 24) -> tuple[float, int]:
        lo, hi = _epoch(yr), _epoch(yr + 1)
        idx = np.arange(lo - first_hr, min(hi - first_hr, len(data)), stride)
        err, cnt = 0.0, 0
        # Use simple domain-mean pressure as neutral background for pure spatial CV
        for ti in idx:
            row = data[ti, :, :3].astype(np.float64)
            ok = np.isfinite(row[:, 0])
            if ok.sum() < 4:
                continue
            bg_p = float(np.nanmean(row[:, 0]))
            for j in np.flatnonzero(ok):
                others = np.arange(len(pac_ll)) != j
                pred = offshore(
                    sites_km[others],
                    row[others],
                    sites_km[j : j + 1],
                    np.array([150.0]),  # open ocean test point
                    np.array([[bg_p, 0.0, 0.0]]),
                    pressure_radius_km=radius,
                )
                err += abs(float(pred[0, 0]) - float(row[j, 0]))
                cnt += 1
        return err / max(1, cnt), cnt

    dev_scores = {}
    for r in radii:
        m, n = eval_year(2024, r, stride=24)
        dev_scores[str(int(r))] = {"mae_hpa": round(m, 4), "n": n}
    best_r = float(min(radii, key=lambda r: dev_scores[str(int(r))]["mae_hpa"]))
    mae_26_def, n_26 = eval_year(2026, 270.0, stride=24)
    mae_26_sel, _ = eval_year(2026, best_r, stride=24)

    # Assert bit-for-bit ZERO change on land (distance_to_land_km == 0)
    land_bg = np.array([[1012.345, 3.21, -1.98]], dtype=np.float64)
    sample_row = np.nan_to_num(data[-1, :, :3].astype(np.float64), nan=1005.0)
    land_out = offshore(sites_km, sample_row, np.array([[0.0, 0.0]]), np.array([0.0]), land_bg, pressure_radius_km=best_r)
    land_max_diff = float(np.max(np.abs(land_out - land_bg)))
    assert land_max_diff == 0.0, f"CONUS land changed by {land_max_diff}!"
    return {
        "dev_2024_radii": dev_scores,
        "selected_pressure_radius_km": best_r,
        "test_2026_default_270km": {"mae_hpa": round(mae_26_def, 4), "n": n_26},
        "test_2026_selected": {"mae_hpa": round(mae_26_sel, 4), "n": n_26},
        "conus_land_max_abs_diff": land_max_diff,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--archive", type=Path, default=ARCHIVE_OUT)
    ap.add_argument("--steps", type=int, default=1200)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    npy_path, pac_ids, pac_ll = prepare_archive(args.archive)
    manifest = json.loads((args.archive / "manifest.json").read_text())
    data = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    first_hr = int(manifest["first"])

    members_meta = {}
    for seed in (303, 498):
        p = _train_seed(seed, data, first_hr, pac_ll, out_dir, steps=args.steps)
        members_meta[str(seed)] = {"sha": _sha(p)}

    selection = {
        "train": [2014, 2023],
        "dev": 2024,
        "source": _sha(Path(marine.__file__)),
        "prepared": manifest["prepared"],
        "stations": manifest["stations"],
        "members": members_meta,
    }
    (out_dir / "selection.json").write_text(json.dumps(selection, indent=2))

    # Run independent official verify_marine.py evaluator on 2025 AND untouched 2026
    report = verify_pacific_archive(args.archive, out_dir)
    lobo = _lobo_offshore_cv(data, first_hr, pac_ll)
    report["lobo_offshore_cv"] = lobo

    # Check strict acceptance gate on untouched 2026 F01-18
    y26 = report["years"]["2026"]
    p26 = y26["pressure_hpa"]["F01-18"]
    w26 = y26["wind_vector_ms"]["F01-18"]
    checks = {
        "pressure_beats_persist": p26["mae"]["marine"] < p26["mae"]["persist"],
        "pressure_beats_trend": p26["mae"]["marine"] < p26["mae"]["trend"],
        "pressure_majority_weeks": p26["weeks_beating_both"] > 0.5 * p26["weeks_with_data"],
        "wind_beats_persist": w26["mae"]["marine"] < w26["mae"]["persist"],
        "wind_beats_trend": w26["mae"]["marine"] < w26["mae"]["trend"],
        "wind_majority_weeks": w26["weeks_beating_both"] > 0.5 * w26["weeks_with_data"],
        "conus_land_zero_diff": lobo["conus_land_max_abs_diff"] == 0.0,
    }
    report["checks"] = checks
    report["approved"] = all(checks.values())
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    LOG.info("MARINE-V1 APPROVED=%s checks=%s", report["approved"], checks)
    LOG.info("2026 Pressure F01-18: %s", p26)
    LOG.info("2026 WindVec  F01-18: %s", w26)
    LOG.info("LOBO offshore CV: %s", lobo)
    LOG.info("DONE_MARINE_V1")


if __name__ == "__main__":
    main()
