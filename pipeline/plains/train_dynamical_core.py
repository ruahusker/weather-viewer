"""Train & evaluate the lightweight 2-layer baroclinic QG dynamical core (`DynamicalCore`).

100% observation-only: initializes strictly from F00 ASOS + NDBC buoy + radiosonde
observations and calibrates the 11 bounded physical scalars strictly on historical
2014-2024 cycles, selects checkpoint strictly on 2025 dev, and reports F06-F60
MSLP (hPa) & 500 hPa height (m) skill vs persistence (and saves calibrated core).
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

from .accelerator import training_device
from .archive import ROOT, catalog
from .buoys import STATIONS as BUOY_STATIONS
from .dynamical_core import CoreGrid, DynamicalCore, StationAnalyzer, sample_at_sites
from .observations import LEVELS
from .records import coordinates, surface_history, target_ids, upper_history
from .train_synoptic import _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "physics_20261226" / "w18_dynamical_core"
LEADS = (0, 6, 12, 24, 36, 48, 60)
IDX_500 = LEVELS.index(500)


def _load_bundle(start_yr: int, end_yr: int, stride_h: int = 24):
    """Load surface, radiosonde, and NDBC buoy arrays spanning [start_yr, end_yr)."""
    s_hr = parse_date(f"{start_yr}-01-01")
    e_hr = parse_date(f"{end_yr}-01-01")
    surf = surface_history(s_hr, e_hr - 1)  # (H, N_surf, 16)
    # upper_history uses 12-hourly steps ending at e_hr
    upper = upper_history(s_hr, e_hr - 1)  # (H_12, N_raob, 8, 5)
    buoy_obs, buoy_first = _load_buoy_range(start_yr, end_yr - 1)
    # Align 00Z/12Z issue hours inside [s_hr + 24, e_hr - 61]
    issues = np.arange(s_hr + 24, e_hr - 61, stride_h, dtype=np.int64)
    issues = issues[issues % 12 == 0]
    return surf, upper, buoy_obs, buoy_first, s_hr, issues


def _build_analyzer() -> tuple[StationAnalyzer, np.ndarray, np.ndarray, np.ndarray]:
    sites = catalog()
    q_ids = target_ids(sites["surface"])
    s_coords = coordinates(sites["surface"])[q_ids][:, :2]
    r_coords = coordinates(sites["balloons"])[:, :2]
    # buoys.STATIONS values are (lat, lon) -> convert to (lon, lat)
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)
    analyzer = StationAnalyzer(s_coords, r_coords, buoy_lonlat=b_coords, grid=CoreGrid())
    return analyzer, q_ids, s_coords, r_coords


def _make_batch(
    h_batch: np.ndarray,
    surf: np.ndarray,
    upper: np.ndarray,
    buoy_obs: np.ndarray,
    buoy_first: int,
    s_hr: int,
    q_ids: np.ndarray,
    analyzer: StationAnalyzer,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Assemble F00 analyzed initial grids and future station observations for evaluation/loss."""
    idx0 = h_batch - s_hr
    u_idx0 = idx0 // 12
    b_idx0 = h_batch - buoy_first - 1  # right-closed buoy hour <= h - 1

    # F00 surface (t=0, td=1, mslp=6)
    s0 = surf[idx0][:, q_ids]
    r0 = upper[u_idx0]
    # Fallback to 12h-earlier balloon if any station is missing at F00
    r_prev = upper[np.maximum(0, u_idx0 - 1)]
    z500_0 = np.where(np.isfinite(r0[:, :, IDX_500, 4]), r0[:, :, IDX_500, 4], r_prev[:, :, IDX_500, 4])
    t500_0 = np.where(np.isfinite(r0[:, :, IDX_500, 0]), r0[:, :, IDX_500, 0], r_prev[:, :, IDX_500, 0])

    b_ok = (b_idx0 >= 0) & (b_idx0 < len(buoy_obs))
    b0 = np.full((len(h_batch), len(BUOY_STATIONS), 5), np.nan, dtype=np.float32)
    if b_ok.any():
        b0[b_ok] = buoy_obs[b_idx0[b_ok]]

    init = analyzer.analyze(
        s0[:, :, 6], s0[:, :, 0], s0[:, :, 1],
        z500_0, raob_t500_c=t500_0,
        buoy_mslp=b0[:, :, 0], buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
    )

    leads_arr = np.asarray(LEADS, dtype=np.int64)
    y_mslp = surf[(h_batch[:, None] + leads_arr - s_hr)][:, :, q_ids, 6]  # (B, L, N_q)
    # 500 hPa height only exists on 12-hourly leads (0, 12, 24, 36, 48, 60)
    y_z500 = np.full((len(h_batch), len(LEADS), upper.shape[1]), np.nan, dtype=np.float32)
    for li, ld in enumerate(LEADS):
        if ld % 12 == 0:
            y_z500[:, li] = upper[(h_batch + ld - s_hr) // 12, :, IDX_500, 4]
    return init, y_mslp.astype(np.float32), y_z500


@torch.inference_mode()
def evaluate_core(
    core: DynamicalCore,
    issues: np.ndarray,
    surf: np.ndarray,
    upper: np.ndarray,
    buoy_obs: np.ndarray,
    buoy_first: int,
    s_hr: int,
    q_ids: np.ndarray,
    analyzer: StationAnalyzer,
    device: torch.device,
    batch_size: int = 16,
) -> dict:
    core.eval()
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in analyzer.surf_sample.items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in analyzer.raob_sample.items()}
    n_l = len(LEADS)
    p_err_dyn = np.zeros(n_l, dtype=np.float64)
    p_err_per = np.zeros(n_l, dtype=np.float64)
    p_cnt = np.zeros(n_l, dtype=np.int64)
    z_err_dyn = np.zeros(n_l, dtype=np.float64)
    z_err_per = np.zeros(n_l, dtype=np.int64)
    z_err_per = np.zeros(n_l, dtype=np.float64)
    z_cnt = np.zeros(n_l, dtype=np.int64)

    for i in range(0, len(issues), batch_size):
        hb = issues[i : i + batch_size]
        init, y_mslp, y_z500 = _make_batch(hb, surf, upper, buoy_obs, buoy_first, s_hr, q_ids, analyzer)
        zu = torch.from_numpy(init["z_u"]).to(device)
        zl = torch.from_numpy(init["z_l"]).to(device)
        tc = torch.from_numpy(init["t_c"]).to(device)
        td = torch.from_numpy(init["td_c"]).to(device)
        out = core(zu, zl, tc, td, LEADS)
        pm = sample_at_sites(out["mslp_hpa"], s_cfg).cpu().numpy()
        pz = sample_at_sites(out["z500_m"], r_cfg).cpu().numpy()

        # Pure observation persistence baseline (last observed station value)
        ym0 = y_mslp[:, :1]
        yz0 = y_z500[:, :1]
        # Forecast anomaly change from the dynamical core added to F00 station obs!
        pm_anom = ym0 + (pm - pm[:, :1])
        pz_anom = yz0 + (pz - pz[:, :1])

        ok_p = np.isfinite(y_mslp) & np.isfinite(ym0) & np.isfinite(pm_anom)
        p_err_dyn += np.where(ok_p, np.abs(pm_anom - y_mslp), 0.0).sum(axis=(0, 2))
        p_err_per += np.where(ok_p, np.abs(ym0 - y_mslp), 0.0).sum(axis=(0, 2))
        p_cnt += ok_p.sum(axis=(0, 2))

        ok_z = np.isfinite(y_z500) & np.isfinite(yz0) & np.isfinite(pz_anom)
        z_err_dyn += np.where(ok_z, np.abs(pz_anom - y_z500), 0.0).sum(axis=(0, 2))
        z_err_per += np.where(ok_z, np.abs(yz0 - y_z500), 0.0).sum(axis=(0, 2))
        z_cnt += ok_z.sum(axis=(0, 2))

    res = {"leads": {}, "params": {k: round(float(v.item()), 6) for k, v in core.physical_params().items()}}
    for li, ld in enumerate(LEADS):
        entry = {}
        if p_cnt[li] > 0:
            mp_d = float(p_err_dyn[li] / p_cnt[li])
            mp_p = float(p_err_per[li] / p_cnt[li])
            entry["mslp_hpa"] = {"pers": round(mp_p, 4), "dyn": round(mp_d, 4), "diff": round(mp_d - mp_p, 4), "n": int(p_cnt[li])}
        if z_cnt[li] > 0:
            mz_d = float(z_err_dyn[li] / z_cnt[li])
            mz_p = float(z_err_per[li] / z_cnt[li])
            entry["z500_m"] = {"pers": round(mz_p, 2), "dyn": round(mz_d, 2), "diff": round(mz_d - mz_p, 2), "n": int(z_cnt[li])}
        res["leads"][f"F{ld:02d}"] = entry
    # Aggregate F12-F60 score (lower is better)
    f12_60 = [li for li, ld in enumerate(LEADS) if ld >= 12]
    res["mslp_f12_60_dyn"] = round(float(p_err_dyn[f12_60].sum() / max(1, p_cnt[f12_60].sum())), 4)
    res["mslp_f12_60_pers"] = round(float(p_err_per[f12_60].sum() / max(1, p_cnt[f12_60].sum())), 4)
    res["z500_f12_60_dyn"] = round(float(z_err_dyn[f12_60].sum() / max(1, z_cnt[f12_60].sum())), 2)
    res["z500_f12_60_pers"] = round(float(z_err_per[f12_60].sum() / max(1, z_cnt[f12_60].sum())), 2)
    return res


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mode", choices=("eval_only", "train"), default="train")
    ap.add_argument("--device", choices=("cpu", "mps"), default=None)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else training_device()
    LOG.info("DynamicalCore device=%s mode=%s steps=%d", device, args.mode, args.steps)

    analyzer, q_ids, _, _ = _build_analyzer()
    core = DynamicalCore(grid=analyzer.grid, dt_minutes=20.0).to(device)
    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in analyzer.surf_sample.items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in analyzer.raob_sample.items()}

    # 2025 dev bundle (used strictly for validation/selection)
    d_surf, d_upper, d_buoy, d_bf, d_shr, d_issues = _load_bundle(2025, 2026, stride_h=48)
    LOG.info("Loaded 2025 dev bundle: %d cycles", len(d_issues))

    base_rep = evaluate_core(core, d_issues, d_surf, d_upper, d_buoy, d_bf, d_shr, q_ids, analyzer, device)
    LOG.info("UNTRAINED 2025 dev: MSLP F12-60 %.4f vs pers %.4f | Z500 F12-60 %.2f vs pers %.2f",
             base_rep["mslp_f12_60_dyn"], base_rep["mslp_f12_60_pers"],
             base_rep["z500_f12_60_dyn"], base_rep["z500_f12_60_pers"])
    LOG.info("UNTRAINED leads: %s", json.dumps(base_rep["leads"]))
    (out_dir / "untrained_2025.json").write_text(json.dumps(base_rep, indent=2))
    if args.mode == "eval_only":
        return

    # Train physical scalars strictly on 2014-2024 historical cycles
    t_surf, t_upper, t_buoy, t_bf, t_shr, t_issues = _load_bundle(2014, 2025, stride_h=12)
    LOG.info("Loaded 2014-2024 train bundle: %d cycles", len(t_issues))
    rng = np.random.default_rng(20261226)
    opt = torch.optim.Adam(core.parameters(), lr=0.03)
    best_score = base_rep["mslp_f12_60_dyn"] + 0.05 * base_rep["z500_f12_60_dyn"]
    torch.save({"state": core.state_dict(), "dev_2025": base_rep}, out_dir / "best.pt")

    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        core.train()
        hb = rng.choice(t_issues, size=args.batch_size, replace=False)
        init, y_mslp, y_z500 = _make_batch(hb, t_surf, t_upper, t_buoy, t_bf, t_shr, q_ids, analyzer)
        zu = torch.from_numpy(init["z_u"]).to(device)
        zl = torch.from_numpy(init["z_l"]).to(device)
        tc = torch.from_numpy(init["t_c"]).to(device)
        td = torch.from_numpy(init["td_c"]).to(device)
        ym = torch.from_numpy(y_mslp).to(device)
        yz = torch.from_numpy(y_z500).to(device)

        opt.zero_grad(set_to_none=True)
        out = core(zu, zl, tc, td, LEADS)
        pm = sample_at_sites(out["mslp_hpa"], s_cfg)
        pz = sample_at_sites(out["z500_m"], r_cfg)
        pm_anom = ym[:, :1] + (pm - pm[:, :1])
        pz_anom = yz[:, :1] + (pz - pz[:, :1])

        ok_p = torch.isfinite(ym[:, 1:]) & torch.isfinite(ym[:, :1]) & torch.isfinite(pm_anom[:, 1:])
        ok_z = torch.isfinite(yz[:, 1:]) & torch.isfinite(yz[:, :1]) & torch.isfinite(pz_anom[:, 1:])
        if not ok_p.any() or not ok_z.any():
            LOG.warning("step %d skipped empty valid mask", step)
            continue
        loss_p = (pm_anom[:, 1:] - ym[:, 1:]).nan_to_num(0.0).abs()[ok_p].mean()
        loss_z = (pz_anom[:, 1:] - yz[:, 1:]).nan_to_num(0.0).abs()[ok_z].mean()
        loss = loss_p + 0.05 * loss_z
        if not torch.isfinite(loss):
            LOG.warning("step %d non-finite loss skipped", step)
            continue
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in core.parameters()):
            LOG.warning("step %d non-finite grad skipped", step)
            opt.zero_grad(set_to_none=True)
            continue
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

        if step in (1, 10, args.steps) or step % 10 == 0:
            LOG.info("step %d/%d loss=%.4f (mslp=%.4f z500=%.2f) elapsed=%.1fs",
                     step, args.steps, loss.item(), loss_p.item(), loss_z.item(), time.monotonic() - t0)
        if step % 15 == 0 or step == args.steps:
            rep = evaluate_core(core, d_issues, d_surf, d_upper, d_buoy, d_bf, d_shr, q_ids, analyzer, device)
            score = rep["mslp_f12_60_dyn"] + 0.05 * rep["z500_f12_60_dyn"]
            LOG.info("DEV 2025 step %d: MSLP F12-60 %.4f (pers %.4f) | Z500 F12-60 %.2f (pers %.2f) | params=%s",
                     step, rep["mslp_f12_60_dyn"], rep["mslp_f12_60_pers"],
                     rep["z500_f12_60_dyn"], rep["z500_f12_60_pers"],
                     json.dumps({k: rep["params"][k] for k in ("ld_km", "adv", "beta_s", "u_bg", "ekman", "drag_low", "tend_damp")}))
            if np.isfinite(score) and score < best_score:
                best_score = score
                torch.save({"state": {k: v.cpu() for k, v in core.state_dict().items()}, "dev_2025": rep, "step": step}, out_dir / "best.pt")
                (out_dir / "best_2025.json").write_text(json.dumps(rep, indent=2))

    LOG.info("DONE_DYNAMICAL_CORE best_score=%.4f", best_score)


if __name__ == "__main__":
    main()
