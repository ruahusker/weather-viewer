"""Train & verify NeuralQGCore-v2 on the expanded Arctic + Pacific grid (112x72).

Expands domain north to ~72N and west to ~-170W, ingesting:
  - All 1,205 CONUS/CA/MX ASOS stations (with altimeter-to-MSLP fallback: ~95% US!)
  - All 20 NDBC offshore Pacific/Gulf buoys
  - All 105 Alaska + Yukon/NWT/Nunavut/Quebec Arctic surface stations (`arctic/v1`)
  - All 88 CONUS/CA radiosondes + 25 Alaska/Arctic radiosondes (`arctic/v1`)

Strict chronology:
  - Train: 2014-2024 (12-hourly cycles)
  - Dev:   2025 (12-hourly cycles; strict checkpoint selection)
  - Test:  2026 (untouched, compared head-to-head vs NeuralQGCore-v1)

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs anywhere.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from . import arctic
from .accelerator import training_device
from .archive import ROOT, catalog
from .buoys import STATIONS as BUOY_STATIONS
from .neural_qg import (
    HPA_TO_Z1000,
    NeuralQGAnalyzer,
    NeuralQGCore,
    NeuralQGGrid,
    sample_sites,
)
from .observations import LEVELS
from .records import coordinates, surface_history, target_ids, upper_history
from .train_neural_qg import EVAL_LEADS, KT_TO_MS, _masked_mae, evaluate_split
from .train_synoptic import _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "mslp_20261226" / "neural_qg_v2"
IDX_500 = LEVELS.index(500)
IDX_850 = LEVELS.index(850)

V2_GRID_CFG = {
    "nx": 112,
    "ny": 72,
    "dx_m": 80_000.0,
    "dy_m": 80_000.0,
    "lon0": -112.0,
    "lat0": 46.0,
}


def _merge_mslp_alt(mslp_abs: np.ndarray, alt_abs: np.ndarray) -> np.ndarray:
    """Use MSLP when finite, else altimeter (lifts US pressure coverage 64% -> 95%)."""
    return np.where(np.isfinite(mslp_abs), mslp_abs, alt_abs).astype(np.float32)


def _build_v2_cache(
    start_yr: int,
    end_yr: int,
    analyzer: NeuralQGAnalyzer,
    q_ids: np.ndarray,
    n_c_surf: int,
    n_c_raob: int,
    stride_h: int = 12,
    chunk: int = 128,
) -> dict[str, np.ndarray]:
    s_hr = parse_date(f"{start_yr}-01-01")
    e_hr = parse_date(f"{end_yr}-01-01")
    surf = surface_history(s_hr, e_hr - 1)
    upper = upper_history(s_hr, e_hr - 1)
    buoy_obs, buoy_first = _load_buoy_range(start_yr, min(end_yr - 1, 2026))
    a_surf, a_raob, _ = arctic.history(s_hr, e_hr)

    max_h_surf = s_hr + len(surf) - 61
    max_h_up = s_hr + (len(upper) - 1) * 12 - 60
    max_h_a = s_hr + len(a_surf) - 61
    max_h = min(e_hr - 61, max_h_surf, max_h_up, max_h_a)
    issues = np.arange(s_hr + 24, max_h, stride_h, dtype=np.int64)
    issues = issues[issues % 12 == 0]

    n_cyc = len(issues)
    ny, nx = analyzer.grid.ny, analyzer.grid.nx
    s0_all = np.empty((n_cyc, 8, ny, nx), dtype=np.float16)
    ctx_all = np.empty((n_cyc, 10, ny, nx), dtype=np.float16)

    for i in range(0, n_cyc, chunk):
        hb = issues[i : i + chunk]
        idx0 = hb - s_hr
        u0 = idx0 // 12
        b0_i = hb - buoy_first - 1

        def _b_slice(offset: int) -> np.ndarray:
            bi = b0_i - offset
            ok = (bi >= 0) & (bi < len(buoy_obs))
            arr = np.full((len(hb), len(BUOY_STATIONS), 5), np.nan, dtype=np.float32)
            if ok.any():
                arr[ok] = buoy_obs[bi[ok]]
            return arr

        b0, bm3, bm6 = _b_slice(0), _b_slice(3), _b_slice(6)

        def _cat_surf(c_arr: np.ndarray, a_arr: np.ndarray) -> np.ndarray:
            return np.concatenate((c_arr.astype(np.float32), a_arr.astype(np.float32)), axis=1)

        def _cat_raob(c_arr: np.ndarray, a_arr: np.ndarray) -> np.ndarray:
            return np.concatenate((c_arr.astype(np.float32), a_arr.astype(np.float32)), axis=1)

        p_c0 = _merge_mslp_alt(surf[idx0][:, q_ids, 6] + 1000.0, surf[idx0][:, q_ids, 7] + 1000.0)
        p_cm3 = _merge_mslp_alt(surf[idx0 - 3][:, q_ids, 6] + 1000.0, surf[idx0 - 3][:, q_ids, 7] + 1000.0)
        p_cm6 = _merge_mslp_alt(surf[idx0 - 6][:, q_ids, 6] + 1000.0, surf[idx0 - 6][:, q_ids, 7] + 1000.0)
        p_a0 = _merge_mslp_alt(a_surf[idx0, :, 0], a_surf[idx0, :, 1])
        p_am3 = _merge_mslp_alt(a_surf[idx0 - 3, :, 0], a_surf[idx0 - 3, :, 1])
        p_am6 = _merge_mslp_alt(a_surf[idx0 - 6, :, 0], a_surf[idx0 - 6, :, 1])

        s0, ctx = analyzer.build_inputs(
            _cat_surf(p_c0, p_a0),
            _cat_surf(p_cm3, p_am3),
            _cat_surf(p_cm6, p_am6),
            _cat_surf(surf[idx0][:, q_ids, 0], a_surf[idx0, :, 2]),
            _cat_surf(surf[idx0 - 3][:, q_ids, 0], a_surf[idx0 - 3, :, 2]),
            _cat_surf(surf[idx0][:, q_ids, 1], a_surf[idx0, :, 3]),
            _cat_raob(upper[u0, :, IDX_500, 4], a_raob[u0, :, 0, 0]),
            _cat_raob(upper[u0 - 1, :, IDX_500, 4], a_raob[u0 - 1, :, 0, 0]),
            _cat_raob(upper[u0, :, IDX_850, 4], a_raob[u0, :, 1, 0]),
            _cat_raob(upper[u0 - 1, :, IDX_850, 4], a_raob[u0 - 1, :, 1, 0]),
            _cat_raob(upper[u0, :, IDX_500, 2], a_raob[u0, :, 0, 1]),
            _cat_raob(upper[u0, :, IDX_500, 3], a_raob[u0, :, 0, 2]),
            buoy_mslp=b0[:, :, 0],
            buoy_mslp_m3=bm3[:, :, 0],
            buoy_mslp_m6=bm6[:, :, 0],
            buoy_t_c=b0[:, :, 1],
            buoy_td_c=b0[:, :, 2],
        )
        s0_all[i : i + len(hb)] = np.clip(s0, -500.0, 500.0).astype(np.float16)
        ctx_all[i : i + len(hb)] = np.clip(ctx, -10.0, 10.0).astype(np.float16)

    LOG.info("Built v2 Arctic+Pacific cache %d-%d: %d cycles (%.1f MB float16)",
             start_yr, end_yr, n_cyc, (s0_all.nbytes + ctx_all.nbytes) / 1e6)
    return {
        "issues": issues,
        "s0": s0_all,
        "ctx": ctx_all,
        # Evaluate strictly against the exact same CONUS/CA/MX targets for apples-to-apples vs v1!
        "surf": surf[:, q_ids][:, :, [6, 0, 1]].astype(np.float32),
        "upper": upper[:, :, [IDX_500, IDX_850]][:, :, :, [4, 2, 3]].astype(np.float32),
        "s_hr": np.int64(s_hr),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()

    sites = catalog()
    a_meta = arctic.load_stations()
    q_ids = target_ids(sites["surface"])
    s_conus = coordinates(sites["surface"])[q_ids][:, :2]
    r_conus = coordinates(sites["balloons"])[:, :2]
    s_arctic = np.array([[s["lon"], s["lat"]] for s in a_meta["surface"]], dtype=np.float32)
    r_arctic = np.array([[r["lon"], r["lat"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)

    grid = NeuralQGGrid(**V2_GRID_CFG)
    an = NeuralQGAnalyzer(
        np.concatenate((s_conus, s_arctic), axis=0),
        np.concatenate((r_conus, r_arctic), axis=0),
        buoy_lonlat=b_coords,
        grid=grid,
    )
    # Sample strictly CONUS/CA/MX sites for apples-to-apples verification against v1
    s_cfg_eval = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(s_conus).items()}
    r_cfg_eval = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(r_conus).items()}
    z500_bg_r = (5574.0 - 18.0 * (r_conus[:, 1] - grid.lat0)).astype(np.float32)
    z850_bg_r = (1457.0 - 6.0 * (r_conus[:, 1] - grid.lat0)).astype(np.float32)

    tr_c = _build_v2_cache(2014, 2025, an, q_ids, len(s_conus), len(r_conus))
    dv_c = _build_v2_cache(2025, 2026, an, q_ids, len(s_conus), len(r_conus))

    core = NeuralQGCore(grid=grid, hidden=args.hidden).to(device)
    LOG.info("NeuralQGCore-v2 grid=%s hidden=%d params=%d arctic=(%d surf, %d raob)",
             V2_GRID_CFG, args.hidden, sum(p.numel() for p in core.parameters()), len(s_arctic), len(r_arctic))
    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    from .train_neural_qg import _targets
    rng = np.random.default_rng(20261227)
    t0 = time.monotonic()
    best_obj = float("inf")
    p1, p2, p3 = int(args.steps * 0.25), int(args.steps * 0.50), int(args.steps * 0.75)

    for step in range(1, args.steps + 1):
        core.train()
        if step <= p1:
            leads_cur = (3, 6, 9, 12, 18, 24)
        elif step <= p2:
            leads_cur = (3, 6, 12, 18, 24, 30, 36)
        elif step <= p3:
            leads_cur = (3, 6, 12, 18, 24, 36, 48)
        else:
            leads_cur = (3, 6, 12, 18, 24, 36, 48, 60)
        idx = rng.choice(len(tr_c["issues"]), size=args.batch_size, replace=False)
        s0 = torch.from_numpy(tr_c["s0"][idx].astype(np.float32)).to(device)
        ctx = torch.from_numpy(tr_c["ctx"][idx].astype(np.float32)).to(device)
        ih = torch.from_numpy(tr_c["issues"][idx]).to(device)
        tg = _targets(tr_c, idx, leads_cur, z500_bg_r, z850_bg_r)

        opt.zero_grad(set_to_none=True)
        out = core(s0, ctx, ih, leads_cur)
        l_mslp = _masked_mae(sample_sites(out[:, :, 0], s_cfg_eval), torch.from_numpy(tg["mslp_a"]).to(device), 4.0)
        l_t = _masked_mae(sample_sites(out[:, :, 3], s_cfg_eval), torch.from_numpy(tg["t_c"]).to(device), 4.0)
        l_td = _masked_mae(sample_sites(out[:, :, 4], s_cfg_eval), torch.from_numpy(tg["td_c"]).to(device), 4.5)
        l_z5 = _masked_mae(sample_sites(out[:, :, 1], r_cfg_eval), torch.from_numpy(tg["z5_a"]).to(device), 45.0)
        l_z8 = _masked_mae(sample_sites(out[:, :, 2], r_cfg_eval), torch.from_numpy(tg["z8_a"]).to(device), 30.0)
        l_u5 = _masked_mae(sample_sites(out[:, :, 5], r_cfg_eval), torch.from_numpy(tg["u5_ms"]).to(device), 8.0)
        l_v5 = _masked_mae(sample_sites(out[:, :, 6], r_cfg_eval), torch.from_numpy(tg["v5_ms"]).to(device), 8.0)
        l_hypso = (out[:, :, 7] - (out[:, :, 1] - HPA_TO_Z1000 * out[:, :, 0])).abs().mean() / 80.0
        loss = 1.6 * l_mslp + 0.8 * l_t + 0.6 * l_td + 1.1 * l_z5 + 0.7 * l_z8 + 0.5 * (l_u5 + l_v5) + 0.1 * l_hypso
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 100) or step % 250 == 0 or step == args.steps:
            LOG.info("nqg-v2 step %d/%d leads=%d loss=%.4f mslp=%.2f z5=%.1f elapsed=%.1fs",
                     step, args.steps, len(leads_cur), loss.item(), l_mslp.item() * 4.0, l_z5.item() * 45.0, time.monotonic() - t0)
        if step % 250 == 0 or step == args.steps:
            rep = evaluate_split(core, dv_c, s_cfg_eval, r_cfg_eval, z500_bg_r, z850_bg_r, device, batch_size=24)
            sm = rep["summary"]
            obj = sm["mslp_hpa_f12_60"] + 0.06 * sm["z500_m_f12_60"] + 0.15 * sm["temp_f_f12_60"]
            LOG.info("DEV 2025 step %d: MSLP=%.4f (pers %.4f) | Z500=%.2f | Z850=%.2f | T=%.3f | obj=%.4f",
                     step, sm["mslp_hpa_f12_60"], sm["mslp_hpa_f12_60_pers"], sm["z500_m_f12_60"], sm["z850_m_f12_60"], sm["temp_f_f12_60"], obj)
            if obj < best_obj:
                best_obj = obj
                torch.save({
                    "state": {k: v.cpu() for k, v in core.state_dict().items()},
                    "grid": V2_GRID_CFG,
                    "hidden": args.hidden,
                    "arctic_signature": a_meta["signature"],
                    "step": step,
                    "dev_2025": rep,
                }, out_dir / "best.pt")
                (out_dir / "eval_2025.json").write_text(json.dumps(rep, indent=2))

    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    core.load_state_dict(ck["state"])
    te_c = _build_v2_cache(2026, 2027, an, q_ids, len(s_conus), len(r_conus))
    te_rep = evaluate_split(core, te_c, s_cfg_eval, r_cfg_eval, z500_bg_r, z850_bg_r, device, batch_size=24)
    (out_dir / "eval_2026.json").write_text(json.dumps(te_rep, indent=2))
    sm = te_rep["summary"]
    LOG.info("TEST 2026 NQG-v2 (untouched): MSLP=%.4f (v1=3.0162) | Z500=%.2f (v1=37.61) | Z850=%.2f (v1=24.60) | T=%.3f | Td=%.3f",
             sm["mslp_hpa_f12_60"], sm["z500_m_f12_60"], sm["z850_m_f12_60"], sm["temp_f_f12_60"], sm["dew_f_f12_60"])


if __name__ == "__main__":
    main()
