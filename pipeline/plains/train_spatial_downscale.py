"""Train SpatialDownscaler leave-station-out on 2025 ASOS, verify independently on 2026 USCRN.

Strict independence protocol:
  - Train       : 80% of 1,080 catalog ASOS stations across 2025 replay (leave-self-out neighbors)
  - Development : held-out 20% spatial ASOS fold across 2025 replay (checkpoint selection)
  - Frozen gate : selection.json with SHA-256 digests of weights & source code
  - Test (2026) : ALL 130 independent NOAA USCRN stations (NEVER seen in training or selection)
                  on the exact 288 2026 starts, compared head-to-head against fart-conus-v2a's
                  linear terrain.npy baseline, stratified by distance to nearest ASOS.

No HRRR or NWP data is ever read here.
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
from scipy.spatial import cKDTree

from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .calibration import Calibration
from .domain import pixel, terrain
from .forecast import Forecaster, constrain
from .interpolation import Analysis, xy
from .observations import hour, instant
from .records import History, coordinates, target_ids
from .spatial_downscale import (
    SpatialDownscaler,
    apply_correction,
    assemble_features,
    build_station_terrain_table,
    compute_terrain_descriptors,
    load_checkpoint,
    save_checkpoint,
)
from .training import parse_date
from .verification import DEFAULT_LEADS, station_pixels
from .verify_reference import reference as load_uscrn

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3a_downscale"
RELEASE_V2A = ROOT / "releases" / "fart-conus-v2a"
BLEND_DIR = ROOT / "training" / "blend"
REPLAY_LEADS = np.array([0, 1, 2, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48, 54, 60], dtype=np.int64)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _sample_descriptors(desc: dict[str, np.ndarray], lat_lon: list[tuple[float, float]]) -> tuple[np.ndarray, ...]:
    from .national_grid import LEFT, SPACING, TOP, transform

    keys = ("tpi_6km", "tpi_24km", "rough_9km", "rough_24km", "slope_x", "slope_y", "slope_mag")
    elev = terrain()
    h, w = elev.shape
    tr = transform()
    rows = np.empty(len(lat_lon), dtype=np.int32)
    cols = np.empty(len(lat_lon), dtype=np.int32)
    for i, (lat, lon) in enumerate(lat_lon):
        rc = pixel(lat, lon)
        if rc is None:
            # Halo station slightly outside the domestic mask: clamp to nearest Albers cell.
            x, y = tr.transform(lon, lat)
            rc = (int(np.clip((TOP - y) / SPACING, 0, h - 1)), int(np.clip((x - LEFT) / SPACING, 0, w - 1)))
        rows[i], cols[i] = rc
    z = elev[rows, cols].astype(np.float32)
    return (z, *(desc[k][rows, cols].astype(np.float32) for k in keys))


def _load_2025_replay() -> tuple[np.ndarray, np.ndarray]:
    """Load 2025 development replay shards (issues, preds[N, 15, 1080, 18])."""
    rdir = BLEND_DIR / "replay"
    shards = sorted(rdir.glob("*.npy"))
    if not shards:
        raise RuntimeError(f"No replay shards in {rdir}")
    all_issues, all_preds = [], []
    # Check stride from consecutive shards; replay starts at shard stem hour, hourly steps.
    for sp in shards:
        first_h = int(sp.stem)
        arr = np.load(sp, mmap_mode="r")
        # Subsample every 6th issue hour to keep dataset diverse & compact (~1,568 issues)
        sel = np.arange(0, len(arr), 6)
        all_issues.append(first_h + sel)
        all_preds.append(np.array(arr[sel], dtype=np.float32))
    return np.concatenate(all_issues), np.concatenate(all_preds)


def build_and_train(steps: int = 3500, batch_size: int = 4096) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(20250101)
    torch.manual_seed(20250101)

    sites = catalog()["surface"]
    # Replay shards store the 1,080 in-state target stations (same order as local_bias.locations).
    from .local_bias import locations

    q_ids, _ = locations()
    coords = coordinates(sites)[q_ids]  # (1080, 3)
    ref_xy = xy(coords)
    ref_elev = coords[:, 2].astype(np.float32)

    LOG.info("Computing static 3DEP terrain descriptors...")
    elev_raster = terrain()
    desc = compute_terrain_descriptors(elev_raster, spacing_m=3000.0)
    ll = [(float(lat), float(lon)) for lon, lat in coords[:, :2]]
    z_st, tpi6, tpi24, r9, r24, sx, sy, sm = _sample_descriptors(desc, ll)
    z_st = np.where(np.isfinite(z_st), z_st, ref_elev)
    # Build leave-one-station-out tables so every ASOS site behaves like an uncataloged site!
    nb_idx, nb_w, static_vec = build_station_terrain_table(
        ref_xy, z_st, tpi6, tpi24, r9, r24, sx, sy, sm, ref_xy, ref_elev, skip_self=True
    )

    LOG.info("Loading 2025 ASOS replay & observed surface truth...")
    issues, preds = _load_2025_replay()
    # Keep every valid target strictly inside 2025 (< 2026-01-01).
    end_2025 = parse_date("2026-01-01")
    keep_i = (issues + 60) < end_2025
    issues, preds = issues[keep_i], preds[keep_i]
    hist = History.load(int(issues.min()) - 4, end_2025 - 1)
    ti = issues[:, None] - hist.start + REPLAY_LEADS[None, :]
    truth = hist.surface[ti[:, :, None], q_ids].astype(np.float32)

    # Precompute interpolated base prediction from leave-one-out neighbors + linear terrain baseline.
    lin_terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False).astype(np.float32)
    from .interpolation import terrain_features

    # Disjoint spatial split: 80% train ASOS stations, 20% held-out spatial-dev ASOS stations!
    perm = rng.permutation(len(q_ids))
    n_dev_st = len(q_ids) // 5
    dev_st_mask = np.zeros(len(q_ids), bool)
    dev_st_mask[perm[:n_dev_st]] = True
    tr_st_ids = np.flatnonzero(~dev_st_mask)
    dv_st_ids = np.flatnonzero(dev_st_mask)

    # Assemble flat arrays per split (use leads 1, 3, 6, 12, 24, 48, 60 -> 7 leads).
    use_li = [1, 3, 4, 6, 8, 12, 14]
    use_leads = REPLAY_LEADS[use_li]

    def _pack_split(st_ids: np.ndarray, stride_i: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xs, ys, bases = [], [], []
        for ii in range(0, len(issues), stride_i):
            iss = int(issues[ii])
            for li_idx, lead in zip(use_li, use_leads):
                valid_h = iss + int(lead)
                p_all = preds[ii, li_idx]  # (1080, 18)
                nb_t = p_all[nb_idx[st_ids], 0]
                nb_td = p_all[nb_idx[st_ids], 1]
                nb_e = ref_elev[nb_idx[st_ids]]
                w = nb_w[st_ids]
                # Neighbor-interpolated base fields (leave-one-out!)
                base = np.einsum("mk,mkd->md", w, p_all[nb_idx[st_ids], :10])
                # Add existing linear terrain lapse correction so Downscaler learns residual over baseline!
                dz100 = np.clip(static_vec[st_ids, 1], -3.0, 3.0)
                tf = terrain_features(
                    np.full(len(st_ids), valid_h, dtype=np.int64), base[:, 4:5], base[:, 7:8]
                )[:, 0, :]
                lin_corr = (tf @ lin_terrain) * dz100[:, None]
                base[:, :2] += lin_corr
                base[:, 1] = np.minimum(base[:, 0], base[:, 1])

                obs_t = truth[ii, li_idx, st_ids, 0]
                obs_td = truth[ii, li_idx, st_ids, 1]
                ok = np.isfinite(obs_t) & np.isfinite(obs_td)
                if not ok.any():
                    continue
                x = assemble_features(
                    base[ok], nb_t[ok], nb_td[ok], nb_e[ok], w[ok],
                    static_vec[st_ids[ok]], coords[st_ids[ok], 0],
                    np.full(ok.sum(), valid_h, dtype=np.float32),
                    np.full(ok.sum(), lead, dtype=np.float32),
                )
                y = np.column_stack((obs_t[ok] - base[ok, 0], obs_td[ok] - base[ok, 1])).astype(np.float32)
                xs.append(x)
                ys.append(y)
                bases.append(base[ok, :2].astype(np.float32))
        return np.concatenate(xs), np.concatenate(ys), np.concatenate(bases)

    LOG.info("Building leave-station-out 2025 feature tables (train=%d st, dev=%d st)...", len(tr_st_ids), len(dv_st_ids))
    x_tr, y_tr, _ = _pack_split(tr_st_ids, stride_i=2)
    x_dv, y_dv, _ = _pack_split(dv_st_ids, stride_i=2)
    LOG.info("Dataset ready: train=%d rows, spatial-dev=%d rows", len(x_tr), len(x_dv))

    base_dv_mae_t = float(np.abs(y_dv[:, 0]).mean())
    base_dv_mae_td = float(np.abs(y_dv[:, 1]).mean())
    LOG.info("2025 spatial-dev baseline MAE: T=%.4f°F Td=%.4f°F", base_dv_mae_t, base_dv_mae_td)

    model = SpatialDownscaler(width=96, dropout=0.12)
    model.center.copy_(torch.from_numpy(x_tr.mean(0)))
    model.scale.copy_(torch.from_numpy(1.0 / np.maximum(x_tr.std(0), 1.0e-3)))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.5e-2)

    xd = torch.from_numpy(x_dv).to(device)
    yd = torch.from_numpy(y_dv).to(device)
    best_loss, best_step = float("inf"), 0
    ckpt = OUT_ROOT / "downscaler.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    check_every = max(100, steps // 14)
    t0 = time.time()

    last_step_s = 0.0
    for step in range(1, steps + 1):
        thermal_backoff(last_step_s)
        t_step = time.time()
        idx = rng.integers(0, len(x_tr), size=batch_size)
        xb = torch.from_numpy(x_tr[idx]).to(device)
        yb = torch.from_numpy(y_tr[idx]).to(device)
        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.08 + 0.46 * (1.0 + np.cos(np.pi * step / steps))
        opt.param_groups[0]["lr"] = float(2.0e-3 * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(xb)
        # Huber loss for robustness against occasional sensor exposure spikes.
        loss = torch.nn.functional.smooth_l1_loss(pred, yb, beta=1.5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        last_step_s = time.time() - t_step

        if step == 1 or step % check_every == 0 or step == steps:
            model.eval()
            with torch.inference_mode():
                pd = model(xd)
                mae_t = float(torch.abs(pd[:, 0] - yd[:, 0]).mean())
                mae_td = float(torch.abs(pd[:, 1] - yd[:, 1]).mean())
                dev_loss = float(torch.nn.functional.smooth_l1_loss(pd, yd, beta=1.5))
            rec = {
                "step": step, "train_loss": round(float(loss), 5), "dev_loss": round(dev_loss, 5),
                "dev_mae_t": round(mae_t, 4), "dev_mae_td": round(mae_td, 4),
            }
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if dev_loss < best_loss:
                best_loss, best_step = dev_loss, step
                save_checkpoint(
                    model, ckpt,
                    {
                        "best_step": best_step,
                        "steps": steps,
                        "best_dev_loss": best_loss,
                        "dev_mae_t": mae_t,
                        "dev_mae_td": mae_td,
                        "base_dev_mae_t": base_dv_mae_t,
                        "base_dev_mae_td": base_dv_mae_td,
                        "train_rows": int(len(x_tr)),
                        "dev_rows": int(len(x_dv)),
                        "train_stations": int(len(tr_st_ids)),
                        "dev_stations": int(len(dv_st_ids)),
                        "year": 2025,
                        "device": str(device),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    },
                )
            LOG.info(
                "downscale %d/%d dev=%.4f (T=%.3f/%.3f Td=%.3f/%.3f) best=%.4f@%d (%.1fs)",
                step, steps, dev_loss, mae_t, base_dv_mae_t, mae_td, base_dv_mae_td, best_loss, best_step, time.time() - t0,
            )

    # Freeze receipt BEFORE touching USCRN or 2026!
    _, meta = load_checkpoint(ckpt, "cpu")
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "SpatialDownscaler-v1",
        "files": {"downscaler.pt": _sha(ckpt)},
        "source_sha256": {
            "spatial_downscale.py": _sha(Path(__file__).with_name("spatial_downscale.py")),
            "train_spatial_downscale.py": _sha(Path(__file__)),
        },
        "meta": meta,
        "chronology": "train/dev=2025 ASOS leave-station-out (80/20 spatial fold), test=2026 130 USCRN (untouched)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def _boot_diff(a: np.ndarray, b: np.ndarray, c: np.ndarray, weeks: np.ndarray, n_boot: int = 1200) -> list[float]:
    uniq = np.unique(weeks)
    wd = np.array([(a[weeks == w] - b[weeks == w]).sum() for w in uniq], dtype=np.float64)
    wc = np.array([c[weeks == w].sum() for w in uniq], dtype=np.float64)
    rng = np.random.default_rng(20261225)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(uniq), size=len(uniq))
        vals.append(float(wd[idx].sum() / max(1.0, wc[idx].sum())))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return [round(float(lo), 4), round(float(hi), 4)]


def verify_uscrn_2026() -> Path:
    """Independent 2026 check on ALL 130 NOAA USCRN stations (never seen in training)."""
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    assert _sha(OUT_ROOT / "downscaler.pt") == receipt["files"]["downscaler.pt"]

    device = training_device()
    downscaler, _ = load_checkpoint(OUT_ROOT / "downscaler.pt", device)

    v2a_models = Forecaster([RELEASE_V2A / f"member-{i}.pt" for i in (1, 2, 3)])
    cal = Calibration.load(RELEASE_V2A / "calibration.npz")
    lin_terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False).astype(np.float32)

    start_h = parse_date("2026-01-01")
    end_h = parse_date("2026-12-20")
    LOG.info("Loading independent 2026 USCRN observations (fetching missing files to cache)...")
    uscrn_sites, uscrn_obs = load_uscrn(start_h, end_h)
    LOG.info("Loaded %d independent USCRN sites", len(uscrn_sites))

    # Build static 3DEP descriptors & neighbor table from ASOS -> USCRN.
    elev_raster = terrain()
    desc = compute_terrain_descriptors(elev_raster, spacing_m=3000.0)
    uscrn_ll = [(float(s["lat"]), float(s["lon"])) for s in uscrn_sites]
    z_u, tpi6, tpi24, r9, r24, sx, sy, sm = _sample_descriptors(desc, uscrn_ll)
    asos_coords = coordinates(catalog()["surface"])[v2a_models.ids]
    uscrn_pts = np.array([[s["lon"], s["lat"]] for s in uscrn_sites], dtype=np.float64)
    uscrn_xy = xy(uscrn_pts)
    asos_xy = xy(asos_coords)
    nb_idx, nb_w, static_vec = build_station_terrain_table(
        uscrn_xy, z_u, tpi6, tpi24, r9, r24, sx, sy, sm, asos_xy, asos_coords[:, 2].astype(np.float32), skip_self=False
    )
    dists_km = np.array([s["nearest_input_km"] for s in uscrn_sites], dtype=np.float32)

    grid = Analysis(v2a_models.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    hist = History.load(start_h, end_h - 1)
    # Match exact 288 starts used in fart-conus-v2a verification (stride 29).
    times = np.arange(start_h + 48, end_h - (60 + 24), 29)
    leads = np.array([1, 6, 12, 24, 48, 60], dtype=np.int64)

    base_err = np.zeros((len(times), len(leads), len(uscrn_sites)), dtype=np.float64)
    new_err = np.zeros((len(times), len(leads), len(uscrn_sites)), dtype=np.float64)
    valid_m = np.zeros((len(times), len(leads), len(uscrn_sites)), dtype=bool)

    with torch.inference_mode():
        for i in range(0, len(times), 8):
            t = times[i : i + 8]
            f, _ = v2a_models.predict(hist.inputs(t), leads)
            valid = (t[:, None] + leads).ravel()
            pixels = grid.surface(f.reshape(-1, *f.shape[2:]), valid, lin_terrain)
            field = constrain(pixels.reshape(len(t), len(leads), len(uscrn_sites), -1))
            cal_field = cal.apply(field, leads, t[:, None] + leads, grid.layout)

            for bi in range(len(t)):
                for li, lead in enumerate(leads):
                    vh = int(t[bi] + lead)
                    p_st = f[bi, li]  # (1080, 18)
                    nb_t = p_st[nb_idx, 0]
                    nb_td = p_st[nb_idx, 1]
                    x = assemble_features(
                        cal_field[bi, li, :, :10],
                        nb_t, nb_td, asos_coords[nb_idx, 2], nb_w, static_vec,
                        uscrn_pts[:, 0],
                        np.full(len(uscrn_sites), vh, dtype=np.float32),
                        np.full(len(uscrn_sites), lead, dtype=np.float32),
                    )
                    delta = downscaler(torch.from_numpy(x).to(device)).cpu().numpy()
                    t_new, _ = apply_correction(cal_field[bi, li, :, 0], cal_field[bi, li, :, 1], delta)
                    obs = uscrn_obs[vh - start_h, :, 0]
                    ok = np.isfinite(obs)
                    base_err[i + bi, li, ok] = np.abs(cal_field[bi, li, ok, 0] - obs[ok])
                    new_err[i + bi, li, ok] = np.abs(t_new[ok] - obs[ok])
                    valid_m[i + bi, li, ok] = True
            if i % 64 == 0:
                LOG.info("USCRN 2026 progress %d/%d starts", min(i + 8, len(times)), len(times))

    weeks = times // 168
    by_lead = {}
    for li, lead in enumerate(leads):
        bm = valid_m[:, li]
        e_b = (base_err[:, li] * bm).sum(axis=1)
        e_n = (new_err[:, li] * bm).sum(axis=1)
        cn = bm.sum(axis=1)
        by_lead[str(int(lead))] = {
            "pairs": int(cn.sum()),
            "v2a_linear_mae_f": round(float(e_b.sum() / max(1, cn.sum())), 4),
            "downscaler_mae_f": round(float(e_n.sum() / max(1, cn.sum())), 4),
            "delta_mae_f": round(float((e_n.sum() - e_b.sum()) / max(1, cn.sum())), 4),
            "ci95_new_minus_base": _boot_diff(e_n, e_b, cn, weeks),
        }

    # Stratify by distance to nearest input ASOS (<25, 25-50, >=50 km)
    by_dist = {}
    for label, lo, hi in (("<25km", 0, 25), ("25-50km", 25, 50), (">=50km", 50, 999)):
        smask = (dists_km >= lo) & (dists_km < hi)
        if not smask.any():
            continue
        m_sub = valid_m[:, :, smask]
        eb = (base_err[:, :, smask] * m_sub).sum()
        en = (new_err[:, :, smask] * m_sub).sum()
        cnt = m_sub.sum()
        by_dist[label] = {
            "stations": int(smask.sum()),
            "pairs": int(cnt),
            "v2a_linear_mae_f": round(float(eb / max(1, cnt)), 4),
            "downscaler_mae_f": round(float(en / max(1, cnt)), 4),
            "delta_mae_f": round(float((en - eb) / max(1, cnt)), 4),
        }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "uscrn_stations": len(uscrn_sites),
        "starts": int(len(times)),
        "weeks": int(len(np.unique(weeks))),
        "by_lead": by_lead,
        "by_distance": by_dist,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    for l, r in by_lead.items():
        LOG.info("USCRN F%02d: v2a=%.4f down=%.4f delta=%+.4f %s", int(l), r["v2a_linear_mae_f"], r["downscaler_mae_f"], r["delta_mae_f"], r["ci95_new_minus_base"])
    for d, r in by_dist.items():
        LOG.info("USCRN %s (%d sites): v2a=%.4f down=%.4f delta=%+.4f", d, r["stations"], r["v2a_linear_mae_f"], r["downscaler_mae_f"], r["delta_mae_f"])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--steps", type=int, default=3500)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.cmd == "train":
        build_and_train(args.steps)
    elif args.cmd == "verify":
        verify_uscrn_2026()


if __name__ == "__main__":
    main()
