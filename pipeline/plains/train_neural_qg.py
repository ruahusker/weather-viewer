"""Train & verify the 100% obs-only semi-Lagrangian NeuralQGCore on M5 Pro MPS.

Precomputes compact (60x96) initial-state arrays for:
  - Train: 2014-2024 (12-hourly cycles, ~8,029 starts)
  - Dev:   2025 (12-hourly cycles, ~730 starts; strict checkpoint selection)
  - Test:  2026 (untouched 12-hourly cycles through available archive)

Two-stage autoregressive rollout curriculum (AdamW + CosineLR):
  - Stage 1 (steps 1..1500):   F03 -> F24 (8 steps)
  - Stage 2 (steps 1501..4000): F03 -> F60 (20 steps)

Loss: masked station-sampled MAE on ASOS (MSLP hPa, T C, Td C) + radiosonde
(Z500 m, Z850 m, u500 m/s, v500 m/s) + soft hydrostatic consistency penalty.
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
from torch.nn import functional as F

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
from .train_synoptic import _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "physics_20261226" / "w20_neural_qg"
IDX_500 = LEVELS.index(500)
IDX_850 = LEVELS.index(850)
EVAL_LEADS = (3, 6, 12, 18, 24, 36, 48, 60)
KT_TO_MS = 0.514444


def _build_split_cache(
    start_yr: int,
    end_yr: int,
    analyzer: NeuralQGAnalyzer,
    q_ids: np.ndarray,
    stride_h: int = 12,
    chunk: int = 128,
) -> dict[str, np.ndarray]:
    """Load [start_yr, end_yr) obs and precompute compact (N, 8/10, 60, 96) float32 initial states."""
    s_hr = parse_date(f"{start_yr}-01-01")
    e_hr = parse_date(f"{end_yr}-01-01")
    surf = surface_history(s_hr, e_hr - 1)
    upper = upper_history(s_hr, e_hr - 1)
    buoy_obs, buoy_first = _load_buoy_range(start_yr, min(end_yr - 1, 2026))
    # Limit to actual available end inside surface & upper arrays
    max_h_surf = s_hr + len(surf) - 61
    max_h_up = s_hr + (len(upper) - 1) * 12 - 60
    max_h = min(e_hr - 61, max_h_surf, max_h_up)
    issues = np.arange(s_hr + 24, max_h, stride_h, dtype=np.int64)
    issues = issues[issues % 12 == 0]

    n_cyc = len(issues)
    n_q = len(q_ids)
    n_r = upper.shape[1]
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
        # FART surface channel 6 is (MSLP hPa - 1000.0); NDBC buoys are absolute hPa!
        s0, ctx = analyzer.build_inputs(
            surf[idx0][:, q_ids, 6] + 1000.0,
            surf[idx0 - 3][:, q_ids, 6] + 1000.0,
            surf[idx0 - 6][:, q_ids, 6] + 1000.0,
            surf[idx0][:, q_ids, 0],
            surf[idx0 - 3][:, q_ids, 0],
            surf[idx0][:, q_ids, 1],
            upper[u0, :, IDX_500, 4],
            upper[u0 - 1, :, IDX_500, 4],
            upper[u0, :, IDX_850, 4],
            upper[u0 - 1, :, IDX_850, 4],
            upper[u0, :, IDX_500, 2],
            upper[u0, :, IDX_500, 3],
            buoy_mslp=b0[:, :, 0],
            buoy_mslp_m3=bm3[:, :, 0],
            buoy_mslp_m6=bm6[:, :, 0],
            buoy_t_c=b0[:, :, 1],
            buoy_td_c=b0[:, :, 2],
        )
        s0_all[i : i + len(hb)] = np.clip(s0, -500.0, 500.0).astype(np.float16)
        ctx_all[i : i + len(hb)] = np.clip(ctx, -10.0, 10.0).astype(np.float16)

    LOG.info("Built split %d-%d cache: %d cycles (%.1f MB float16)",
             start_yr, end_yr, n_cyc, (s0_all.nbytes + ctx_all.nbytes) / 1e6)
    return {
        "issues": issues,
        "s0": s0_all,
        "ctx": ctx_all,
        "surf": surf[:, q_ids][:, :, [6, 0, 1]].astype(np.float32),  # (H, N_q, 3): mslp, T_F, Td_F
        "upper": upper[:, :, [IDX_500, IDX_850]][:, :, :, [4, 2, 3]].astype(np.float32),  # (H12, N_r, 2, 3): Z, u_kt, v_kt
        "s_hr": np.int64(s_hr),
    }


def _targets(
    cache: dict[str, np.ndarray],
    idx: np.ndarray,
    leads: tuple[int, ...],
    z500_bg_r: np.ndarray,
    z850_bg_r: np.ndarray,
) -> dict[str, np.ndarray]:
    hb = cache["issues"][idx]
    s_hr = int(cache["s_hr"])
    leads_a = np.asarray(leads, dtype=np.int64)
    sf = cache["surf"][hb[:, None] + leads_a - s_hr]  # (B, L, N_q, 3)
    s0 = cache["surf"][hb - s_hr]  # (B, N_q, 3)

    # surface channel 6 is (MSLP hPa - 1000.0); state0 channel 0 is (MSLP hPa - 1013.25)
    mslp_a = (sf[..., 0] + 1000.0) - 1013.25
    t_c = (sf[..., 1] - 32.0) * (5.0 / 9.0) - 10.0
    td_c = (sf[..., 2] - 32.0) * (5.0 / 9.0)
    mslp0 = (s0[..., 0] + 1000.0) - 1013.25
    t0_c = (s0[..., 1] - 32.0) * (5.0 / 9.0) - 10.0
    td0_c = (s0[..., 2] - 32.0) * (5.0 / 9.0)

    n_r = cache["upper"].shape[1]
    z5_a = np.full((len(idx), len(leads), n_r), np.nan, dtype=np.float32)
    z8_a = np.full((len(idx), len(leads), n_r), np.nan, dtype=np.float32)
    u5_ms = np.full((len(idx), len(leads), n_r), np.nan, dtype=np.float32)
    v5_ms = np.full((len(idx), len(leads), n_r), np.nan, dtype=np.float32)
    u0 = cache["upper"][(hb - s_hr) // 12]
    z5_0 = u0[:, :, 0, 0] - z500_bg_r[None]
    z8_0 = u0[:, :, 1, 0] - z850_bg_r[None]
    for li, ld in enumerate(leads):
        if ld % 12 == 0:
            ui = cache["upper"][(hb + ld - s_hr) // 12]
            z5_a[:, li] = ui[:, :, 0, 0] - z500_bg_r[None]
            z8_a[:, li] = ui[:, :, 1, 0] - z850_bg_r[None]
            u5_ms[:, li] = ui[:, :, 0, 1] * KT_TO_MS
            v5_ms[:, li] = ui[:, :, 0, 2] * KT_TO_MS
    return {
        "mslp_a": mslp_a, "mslp0": mslp0,
        "t_c": t_c, "t0_c": t0_c,
        "td_c": td_c, "td0_c": td0_c,
        "z5_a": z5_a, "z5_0": z5_0,
        "z8_a": z8_a, "z8_0": z8_0,
        "u5_ms": u5_ms, "v5_ms": v5_ms,
    }


def _masked_mae(pred: torch.Tensor, target: torch.Tensor, scale: float) -> torch.Tensor:
    ok = torch.isfinite(target)
    if not ok.any():
        return pred.new_zeros(())
    diff = (pred - target.nan_to_num(0.0)).abs() / scale
    return diff[ok].mean()


@torch.inference_mode()
def evaluate_split(
    core: NeuralQGCore,
    cache: dict[str, np.ndarray],
    s_cfg: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    z500_bg_r: np.ndarray,
    z850_bg_r: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> dict:
    core.eval()
    n = len(cache["issues"])
    n_l = len(EVAL_LEADS)
    names = ("mslp_hpa", "temp_f", "dew_f", "z500_m", "z850_m", "wind500_ms")
    err_m = {k: np.zeros(n_l, dtype=np.float64) for k in names}
    err_p = {k: np.zeros(n_l, dtype=np.float64) for k in names}
    cnt = {k: np.zeros(n_l, dtype=np.int64) for k in names}

    for i in range(0, n, batch_size):
        idx = np.arange(i, min(i + batch_size, n))
        s0 = torch.from_numpy(cache["s0"][idx].astype(np.float32)).to(device)
        ctx = torch.from_numpy(cache["ctx"][idx].astype(np.float32)).to(device)
        ih = torch.from_numpy(cache["issues"][idx]).to(device)
        out = core(s0, ctx, ih, EVAL_LEADS)  # (B, L, 8, NY, NX)

        pm = sample_sites(out[:, :, 0], s_cfg).cpu().numpy()
        pt = sample_sites(out[:, :, 3], s_cfg).cpu().numpy()
        pd_ = sample_sites(out[:, :, 4], s_cfg).cpu().numpy()
        pz5 = sample_sites(out[:, :, 1], r_cfg).cpu().numpy()
        pz8 = sample_sites(out[:, :, 2], r_cfg).cpu().numpy()
        pu5 = sample_sites(out[:, :, 5], r_cfg).cpu().numpy()
        pv5 = sample_sites(out[:, :, 6], r_cfg).cpu().numpy()
        tg = _targets(cache, idx, EVAL_LEADS, z500_bg_r, z850_bg_r)

        def _acc(key: str, pred: np.ndarray, truth: np.ndarray, pers: np.ndarray, mult: float = 1.0) -> None:
            ok = np.isfinite(truth) & np.isfinite(pers) & np.isfinite(pred)
            err_m[key] += np.where(ok, np.abs(pred - truth) * mult, 0.0).sum(axis=(0, 2))
            err_p[key] += np.where(ok, np.abs(pers - truth) * mult, 0.0).sum(axis=(0, 2))
            cnt[key] += ok.sum(axis=(0, 2))

        _acc("mslp_hpa", pm, tg["mslp_a"], tg["mslp0"][:, None], 1.0)
        _acc("temp_f", pt, tg["t_c"], tg["t0_c"][:, None], 1.8)
        _acc("dew_f", pd_, tg["td_c"], tg["td0_c"][:, None], 1.8)
        _acc("z500_m", pz5, tg["z5_a"], tg["z5_0"][:, None], 1.0)
        _acc("z850_m", pz8, tg["z8_a"], tg["z8_0"][:, None], 1.0)
        # Vector error for 500 hPa wind
        ok_w = np.isfinite(tg["u5_ms"]) & np.isfinite(tg["v5_ms"]) & np.isfinite(pu5)
        err_m["wind500_ms"] += np.where(ok_w, np.hypot(pu5 - tg["u5_ms"], pv5 - tg["v5_ms"]), 0.0).sum(axis=(0, 2))
        cnt["wind500_ms"] += ok_w.sum(axis=(0, 2))

    leads_rep = {}
    for li, ld in enumerate(EVAL_LEADS):
        row = {}
        for k in names:
            if cnt[k][li] > 0:
                mm = float(err_m[k][li] / cnt[k][li])
                pp = float(err_p[k][li] / cnt[k][li]) if k != "wind500_ms" else 0.0
                row[k] = {"mae": round(mm, 4), "pers": round(pp, 4), "n": int(cnt[k][li])}
        leads_rep[f"F{ld:02d}"] = row

    f12_60 = [li for li, ld in enumerate(EVAL_LEADS) if ld >= 12]
    summary = {}
    for k in names:
        cs = int(cnt[k][f12_60].sum())
        summary[f"{k}_f12_60"] = round(float(err_m[k][f12_60].sum() / max(1, cs)), 4)
        if k != "wind500_ms":
            summary[f"{k}_f12_60_pers"] = round(float(err_p[k][f12_60].sum() / max(1, cs)), 4)
    return {"cycles": n, "summary": summary, "leads": leads_rep}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--device", choices=("cpu", "mps"), default=None)
    ap.add_argument("--resume", type=Path, default=None, help="Warm-start from saved best.pt")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device) if args.device else training_device()
    LOG.info("NeuralQGCore device=%s steps=%d bs=%d hidden=%d lr=%.2e resume=%s",
             device, args.steps, args.batch_size, args.hidden, args.lr, args.resume)

    sites = catalog()
    q_ids = target_ids(sites["surface"])
    s_coords = coordinates(sites["surface"])[q_ids][:, :2]
    r_coords = coordinates(sites["balloons"])[:, :2]
    b_coords = np.array([[lon, lat] for lat, lon in BUOY_STATIONS.values()], dtype=np.float32)
    an = NeuralQGAnalyzer(s_coords, r_coords, buoy_lonlat=b_coords, grid=NeuralQGGrid())
    z500_bg_r = (5574.0 - 18.0 * (r_coords[:, 1] - an.grid.lat0)).astype(np.float32)
    z850_bg_r = (1457.0 - 6.0 * (r_coords[:, 1] - an.grid.lat0)).astype(np.float32)

    s_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.surf_sample.items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.raob_sample.items()}

    tr_c = _build_split_cache(2014, 2025, an, q_ids, stride_h=12)
    dv_c = _build_split_cache(2025, 2026, an, q_ids, stride_h=12)

    core = NeuralQGCore(grid=an.grid, hidden=args.hidden).to(device)
    best_obj = float("inf")
    if args.resume is not None and args.resume.is_file():
        ck = torch.load(args.resume, map_location=device, weights_only=True)
        core.load_state_dict(ck["state"])
        sm0 = ck["dev_2025"]["summary"]
        best_obj = sm0["mslp_hpa_f12_60"] + 0.06 * sm0["z500_m_f12_60"] + 0.2 * sm0["temp_f_f12_60"]
        LOG.info("Resumed from %s (step=%s best_obj=%.4f MSLP=%.4f Z500=%.2f)",
                 args.resume, ck.get("step"), best_obj, sm0["mslp_hpa_f12_60"], sm0["z500_m_f12_60"])
    n_params = sum(p.numel() for p in core.parameters())
    LOG.info("NeuralQGCore params=%d", n_params)
    opt = torch.optim.AdamW(core.parameters(), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    rng = np.random.default_rng(20261226)
    t0 = time.monotonic()

    # Smooth 4-stage rollout curriculum (prevents abrupt 8->20 step feedback spikes!)
    p1, p2, p3 = int(args.steps * 0.25), int(args.steps * 0.50), int(args.steps * 0.75)
    for step in range(1, args.steps + 1):
        core.train()
        if args.resume is not None:
            if step <= p1:
                leads_cur = (3, 6, 12, 18, 24, 30, 36)
            elif step <= p2:
                leads_cur = (3, 6, 12, 18, 24, 36, 48)
            else:
                leads_cur = (3, 6, 12, 18, 24, 36, 48, 60)
        else:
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
        l_mslp = _masked_mae(sample_sites(out[:, :, 0], s_cfg), torch.from_numpy(tg["mslp_a"]).to(device), 4.0)
        l_t = _masked_mae(sample_sites(out[:, :, 3], s_cfg), torch.from_numpy(tg["t_c"]).to(device), 4.0)
        l_td = _masked_mae(sample_sites(out[:, :, 4], s_cfg), torch.from_numpy(tg["td_c"]).to(device), 4.5)
        l_z5 = _masked_mae(sample_sites(out[:, :, 1], r_cfg), torch.from_numpy(tg["z5_a"]).to(device), 45.0)
        l_z8 = _masked_mae(sample_sites(out[:, :, 2], r_cfg), torch.from_numpy(tg["z8_a"]).to(device), 30.0)
        l_u5 = _masked_mae(sample_sites(out[:, :, 5], r_cfg), torch.from_numpy(tg["u5_ms"]).to(device), 8.0)
        l_v5 = _masked_mae(sample_sites(out[:, :, 6], r_cfg), torch.from_numpy(tg["v5_ms"]).to(device), 8.0)
        # Soft hydrostatic consistency loss
        l_hypso = (out[:, :, 7] - (out[:, :, 1] - HPA_TO_Z1000 * out[:, :, 0])).abs().mean() / 80.0
        loss = 1.4 * l_mslp + 0.9 * l_t + 0.7 * l_td + 1.0 * l_z5 + 0.7 * l_z8 + 0.5 * (l_u5 + l_v5) + 0.1 * l_hypso
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 2.0)
        opt.step()
        sched.step()

        if step in (1, 100) or step % 250 == 0 or step == args.steps:
            LOG.info("step %d/%d leads=%d loss=%.4f mslp_hpa=%.2f t_C=%.2f z5_m=%.1f elapsed=%.1fs",
                     step, args.steps, len(leads_cur), loss.item(), l_mslp.item() * 4.0, l_t.item() * 4.0, l_z5.item() * 45.0, time.monotonic() - t0)
        if step % 250 == 0 or step == args.steps:
            rep = evaluate_split(core, dv_c, s_cfg, r_cfg, z500_bg_r, z850_bg_r, device)
            sm = rep["summary"]
            obj = sm["mslp_hpa_f12_60"] + 0.06 * sm["z500_m_f12_60"] + 0.2 * sm["temp_f_f12_60"]
            LOG.info("DEV 2025 step %d: MSLP=%.4f (pers %.4f) | Z500=%.2f (pers %.2f) | T=%.3f (pers %.3f) | Td=%.3f (pers %.3f) | Z850=%.2f (pers %.2f) | obj=%.4f",
                     step, sm["mslp_hpa_f12_60"], sm["mslp_hpa_f12_60_pers"],
                     sm["z500_m_f12_60"], sm["z500_m_f12_60_pers"],
                     sm["temp_f_f12_60"], sm["temp_f_f12_60_pers"],
                     sm["dew_f_f12_60"], sm["dew_f_f12_60_pers"],
                     sm["z850_m_f12_60"], sm["z850_m_f12_60_pers"], obj)
            if obj < best_obj:
                best_obj = obj
                torch.save({"state": {k: v.cpu() for k, v in core.state_dict().items()}, "hidden": args.hidden, "step": step, "dev_2025": rep}, out_dir / "best.pt")
                (out_dir / "eval_2025.json").write_text(json.dumps(rep, indent=2))

    # Strict untouched 2026 verification using frozen best.pt
    ck = torch.load(out_dir / "best.pt", map_location=device, weights_only=True)
    core.load_state_dict(ck["state"])
    te_c = _build_split_cache(2026, 2027, an, q_ids, stride_h=12)
    te_rep = evaluate_split(core, te_c, s_cfg, r_cfg, z500_bg_r, z850_bg_r, device)
    (out_dir / "eval_2026.json").write_text(json.dumps(te_rep, indent=2))
    sm = te_rep["summary"]
    LOG.info("TEST 2026 (untouched): MSLP=%.4f (pers %.4f) | Z500=%.2f (pers %.2f) | T=%.3f (pers %.3f) | Td=%.3f (pers %.3f) | Z850=%.2f (pers %.2f)",
             sm["mslp_hpa_f12_60"], sm["mslp_hpa_f12_60_pers"],
             sm["z500_m_f12_60"], sm["z500_m_f12_60_pers"],
             sm["temp_f_f12_60"], sm["temp_f_f12_60_pers"],
             sm["dew_f_f12_60"], sm["dew_f_f12_60_pers"],
             sm["z850_m_f12_60"], sm["z850_m_f12_60_pers"])
    LOG.info("DONE_NEURAL_QG best_obj=%.4f", best_obj)


if __name__ == "__main__":
    main()
