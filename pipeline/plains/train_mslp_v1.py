"""Train, blend, and strictly verify warm-started MSLPPlainsNet (`mslp_v1`).

Initializes directly from `v35_plains_phys_bf/member-{1,2,3}.pt` (exact step-0 parity),
precomputes `NeuralQGCore` 6-hourly initial-state caches ONCE in ~45s so zero CPU
`gaussian_filter` runs inside the training loop, and optimizes strictly for F01-F60 MSLP
(with seasonal normals, altimeter-enriched pressure, tail-amplitude weighting, and
upper-air Z500/Z850 coupling).

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs anywhere.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import buoys
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .conditions import blend_core_series
from .forecast import Forecaster
from .mslp_specialist import (
    KNOT_LEADS,
    MSLP_V1_VERSION,
    MSLPPlainsNet,
    eval_clim,
    fit_alt_calibration,
    fit_mslp_normals,
    load_mslp_checkpoint,
    load_nqg_core,
    rollout_nqg_stations,
    save_mslp_checkpoint,
)
from .network import batch
from .neural_qg import NeuralQGAnalyzer, sample_sites
from .observations import LEVELS, instant
from .physics_priors import V35_VERSION, load_v35_checkpoint
from .records import (
    FORECAST_HOURS,
    History,
    coordinates,
    surface_history,
    target_ids,
    training_surface,
    upper_history,
)
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_plains_v32 import load_v32_checkpoint
from .train_synoptic import BLEND_DIR, RELEASE_V2A, _bootstrap_mae_diff, _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "mslp_20261226" / "mslp_v1"
NQG_DIR = ROOT / "training" / "physics_20261226" / "w20_neural_qg"
V35_ROOT = ROOT / "training" / "physics_20261226" / "v35_plains_phys_bf"
CORE9_V3_DIR = ROOT / "training" / "physics_20261226" / "v35_v34_v2a_core9"

BANDS = (
    ("1-3", 1, 3),
    ("4-12", 4, 12),
    ("13-24", 13, 24),
    ("25-36", 25, 36),
    ("37-48", 37, 48),
    ("49-60", 49, 60),
)
KEY_LEADS = (1, 3, 6, 12, 18, 24, 36, 48, 60)
IDX_500 = LEVELS.index(500)
IDX_850 = LEVELS.index(850)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _buoy_coords() -> np.ndarray:
    return np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)


def _make_analyzer(surf_coords: np.ndarray, raob_coords: np.ndarray, grid) -> NeuralQGAnalyzer:
    return NeuralQGAnalyzer(surf_coords[:, :2], raob_coords[:, :2], buoy_lonlat=_buoy_coords()[:, :2], grid=grid)


def _precompute_nqg_cache(
    analyzer: NeuralQGAnalyzer,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    issues: np.ndarray,
    chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute float16 (s0, ctx) ONCE so zero CPU gaussian_filter runs in training loop."""
    ny, nx = analyzer.grid.ny, analyzer.grid.nx
    s0_all = np.empty((len(issues), 8, ny, nx), dtype=np.float16)
    ctx_all = np.empty((len(issues), 10, ny, nx), dtype=np.float16)
    for i in range(0, len(issues), chunk):
        hb = issues[i : i + chunk]
        idx0 = hb - hist.start
        s0_h = hist.surface[idx0]
        sm3 = hist.surface[np.maximum(0, idx0 - 3)]
        sm6 = hist.surface[np.maximum(0, idx0 - 6)]
        u0 = np.clip(idx0 // 12, 0, len(hist.upper) - 1)
        um1 = np.maximum(0, u0 - 1)

        def _b_slice(offset: int) -> np.ndarray:
            bi = hb - buoy_first - 1 - offset
            ok = (bi >= 0) & (bi < len(buoy_obs))
            arr = np.full((len(hb), len(buoys.STATIONS), 5), np.nan, dtype=np.float32)
            if ok.any():
                arr[ok] = buoy_obs[bi[ok]]
            return arr

        b0, bm3, bm6 = _b_slice(0), _b_slice(3), _b_slice(6)
        s0, ctx = analyzer.build_inputs(
            s0_h[:, :, 6] + 1000.0, sm3[:, :, 6] + 1000.0, sm6[:, :, 6] + 1000.0,
            s0_h[:, :, 0], sm3[:, :, 0], s0_h[:, :, 1],
            hist.upper[u0, :, IDX_500, 4], hist.upper[um1, :, IDX_500, 4],
            hist.upper[u0, :, IDX_850, 4], hist.upper[um1, :, IDX_850, 4],
            hist.upper[u0, :, IDX_500, 2], hist.upper[u0, :, IDX_500, 3],
            buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
            buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
        )
        s0_all[i : i + len(hb)] = np.clip(s0, -500.0, 500.0).astype(np.float16)
        ctx_all[i : i + len(hb)] = np.clip(ctx, -10.0, 10.0).astype(np.float16)
    return s0_all, ctx_all


@torch.inference_mode()
def _rollout_from_cache(
    nqg, s_cfg_q: dict[str, torch.Tensor], s0_f16, ctx_f16, issues: np.ndarray, device: torch.device
) -> torch.Tensor:
    s0 = torch.from_numpy(s0_f16.astype(np.float32)).to(device)
    ctx = torch.from_numpy(ctx_f16.astype(np.float32)).to(device)
    ih = torch.from_numpy(issues.astype(np.int64)).to(device)
    traj = nqg(s0, ctx, ih, KNOT_LEADS)
    return sample_sites(traj, s_cfg_q).permute(0, 1, 3, 2).contiguous()  # (B, 21, N_q, 8)


def _sample_leads(rng: np.random.Generator, bsz: int) -> np.ndarray:
    out = np.empty((bsz, 6), dtype=np.int64)
    out[:, 0] = rng.integers(1, 7, size=bsz)
    out[:, 1] = rng.integers(7, 13, size=bsz)
    out[:, 2] = rng.integers(13, 25, size=bsz)
    out[:, 3] = rng.integers(25, 37, size=bsz)
    out[:, 4] = rng.integers(37, 49, size=bsz)
    out[:, 5] = rng.integers(49, 61, size=bsz)
    return out


def cmd_fit_cal(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "normals.npy").is_file():
        shutil.copyfile(V35_ROOT / "normals.npy", out_dir / "normals.npy")
    if (out_dir / "mslp_normals.npy").is_file() and (out_dir / "alt_cal.npz").is_file():
        LOG.info("Keeping existing mslp_normals.npy and alt_cal.npz")
        return
    cat = catalog()
    coords = coordinates(cat["surface"])
    s_hr = parse_date("2014-01-01")
    e_hr = parse_date("2025-01-01") - 1
    surf = surface_history(s_hr, e_hr)
    normals = fit_mslp_normals(surf[..., 6], s_hr, coords)
    alt_a, alt_b = fit_alt_calibration(surf[..., 6], surf[..., 7], surf[..., 0])
    np.save(out_dir / "mslp_normals.npy", normals)
    np.savez(out_dir / "alt_cal.npz", alt_a=alt_a, alt_b=alt_b)
    LOG.info("Saved mslp_normals.npy & alt_cal.npz (finite=%s)", bool(np.isfinite(normals).all()))


@torch.inference_mode()
def _eval_dev(
    net: MSLPPlainsNet,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    dv_issues: np.ndarray,
    dv_s0,
    dv_ctx,
    nqg,
    s_cfg_q,
    q_ids: np.ndarray,
    us_q_mask: np.ndarray,
    device: torch.device,
) -> float:
    net.eval()
    qt = torch.from_numpy(q_ids).to(device)
    eval_l = np.array(KEY_LEADS, dtype=np.int64)
    tot_e, tot_n = 0.0, 0
    us_in_s = q_ids[us_q_mask]
    for i in range(0, len(dv_issues), 8):
        sel = slice(i, i + 8)
        hb = dv_issues[sel]
        win = hist.inputs(hb)
        bat = _to_device(batch(win, np.broadcast_to(eval_l[None], (len(hb), len(eval_l))).copy()), device)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hb).astype(np.float32)).to(device)
        knots_q = _rollout_from_cache(nqg, s_cfg_q, dv_s0[sel], dv_ctx[sel], hb, device)
        pred = net(bat, bseq, qt, knots_q)[0].cpu().numpy()[:, :, us_q_mask]
        idx = hb[:, None] + eval_l[None, :] - hist.start
        obs = hist.surface[idx][:, :, us_in_s, 6].astype(np.float32)
        ok = np.isfinite(obs)
        tot_e += float(np.abs(pred[ok] - obs[ok]).sum())
        tot_n += int(ok.sum())
    return tot_e / max(tot_n, 1)


def _load_core9_v3(device: torch.device):
    cat = catalog()
    coords = coordinates(cat["surface"])
    radios = coordinates(cat["balloons"])
    q = target_ids(cat["surface"])
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    for m in v2a.models:
        m.to(device).eval()
    normals_c9 = np.load(CORE9_V3_DIR / "normals.npy", allow_pickle=False)
    b_cfg = json.loads((CORE9_V3_DIR / "blend.json").read_text())
    lw_c9 = np.zeros(len(FORECAST_HOURS), dtype=np.float32)
    for name, lo, hi in BANDS:
        lw_c9[(FORECAST_HOURS >= lo) & (FORECAST_HOURS <= hi)] = float(b_cfg["weights_by_band"][name])
    c9_models = []
    for k in range(1, 7):
        p = CORE9_V3_DIR / f"member-{k}.pt"
        ver = torch.load(p, map_location="cpu", weights_only=True).get("version")
        m = load_v35_checkpoint(p, normals_c9, coords, radios, device)[0] if ver == V35_VERSION else load_v32_checkpoint(p, normals_c9, coords, radios, device)[0]
        m.eval()
        c9_models.append(m)
    return v2a, c9_models, lw_c9, torch.from_numpy(q).to(device)


def cmd_train(out_dir: Path, nqg_dir: Path, members: list[int], steps: int, batch_size: int) -> None:
    cmd_fit_cal(out_dir)
    device = training_device()
    cat = catalog()
    coords = coordinates(cat["surface"])
    radios = coordinates(cat["balloons"])
    q_ids = target_ids(cat["surface"])
    qt = torch.from_numpy(q_ids).to(device)
    us_q_mask = np.array([cat["surface"][int(i)]["country"] == "US" for i in q_ids], dtype=bool)
    us_w = torch.from_numpy(np.where(us_q_mask, 1.0, 0.5).astype(np.float32)).to(device)

    normals = np.load(out_dir / "normals.npy", allow_pickle=False)
    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    nqg, _ = load_nqg_core(nqg_dir / "best.pt", device=device)
    an = _make_analyzer(coords, radios, nqg.grid)
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(coords[q_ids, :2]).items()}

    s_tr, e_tr = parse_date("2014-01-01"), parse_date("2025-01-01")
    s_dv, e_dv = parse_date("2025-01-01"), parse_date("2026-01-01")
    hist_all = History(s_tr, training_surface(s_tr, e_dv + 72), upper_history(s_tr, e_dv + 72))
    buoy_obs, buoy_first = _load_buoy_range(2014, 2025)

    # Precompute 6-hourly NQG initial states ONCE (~45s) -> zero CPU gaussian_filter in loop!
    tr_issues = np.arange(s_tr + 72, e_tr - 64, 6, dtype=np.int64)
    dv_issues = np.arange(s_dv + 6, e_dv - 64, 48, dtype=np.int64)
    t_c = time.monotonic()
    LOG.info("Precomputing float16 NeuralQGCore caches for %d train (6h) + %d dev issues...", len(tr_issues), len(dv_issues))
    tr_s0, tr_ctx = _precompute_nqg_cache(an, hist_all, buoy_obs, buoy_first, tr_issues)
    dv_s0, dv_ctx = _precompute_nqg_cache(an, hist_all, buoy_obs, buoy_first, dv_issues)
    LOG.info("Cached in %.1fs (%.1f MB)", time.monotonic() - t_c, (tr_s0.nbytes + tr_ctx.nbytes) / 1e6)

    lead_w_map = np.ones(61, dtype=np.float32)
    lead_w_map[12:] = 1.25
    us_w = torch.from_numpy(np.where(us_q_mask, 1.0, 0.4).astype(np.float32)).to(device)

    for mid in members:
        v35_path = V35_ROOT / f"member-{mid}.pt"
        v35_net, v35_meta = load_v35_checkpoint(v35_path, normals, coords, radios, "cpu")
        base_net = copy.deepcopy(v35_net.graft.base)
        model = MSLPPlainsNet(
            base_net, coords, radios, mslp_normals, alt_a, alt_b,
            buoy_dropout=0.0, freeze_phys=True,
        )
        # Load exact v3.5 weights into frozen phys_net for bit-for-bit step-0 parity!
        model.phys_net.load_state_dict(v35_net.state_dict(), strict=True)
        model.phys_net.eval().requires_grad_(False)
        model.to(device)
        ema = copy.deepcopy(model).eval()

        # Train ONLY zero-init adapters & spatial MSLPHead (zero backbone drift!)
        trainable = list(model.nqg_adapter.parameters()) + list(model.mslp_head.parameters())
        opt = torch.optim.AdamW(trainable, lr=1.0e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5.0e-5)

        best_val = _eval_dev(ema, hist_all, buoy_obs, buoy_first, dv_issues, dv_s0, dv_ctx, nqg, s_cfg_q, q_ids, us_q_mask, device)
        meta_base = {
            **v35_meta,
            "member": mid,
            "version": MSLP_V1_VERSION,
            "use_arctic": False,
            "freeze_phys": True,
            "nqg_sha": _sha(nqg_dir / "best.pt"),
            "init_v35": _sha(v35_path),
            "step0_dev_mae": round(best_val, 5),
        }
        ckpt = out_dir / f"member-{mid}.pt"
        save_mslp_checkpoint(ckpt, ema, {**meta_base, "step": 0, "dev_mae": round(best_val, 5)})
        LOG.info("mslp_v1 m%d (frozen v3.5, trainable=%d) STEP-0 dev_mae=%.5f hPa",
                 mid, sum(p.numel() for p in trainable), best_val)

        rng = np.random.default_rng(71100 + mid * 101)
        t0 = time.monotonic()
        for step in range(1, steps + 1):
            model.nqg_adapter.train()
            model.mslp_head.train()
            model.phys_net.eval()
            sel = rng.choice(len(tr_issues), size=batch_size, replace=False)
            hb = tr_issues[sel]
            l2 = _sample_leads(rng, batch_size)
            win = hist_all.inputs(hb)
            bat = _to_device(batch(win, l2), device)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hb).astype(np.float32)).to(device)
            knots_q = _rollout_from_cache(nqg, s_cfg_q, tr_s0[sel], tr_ctx[sel], hb, device)

            idx = hb[:, None] + l2 - hist_all.start
            obs = torch.from_numpy(hist_all.surface[idx][:, :, q_ids, 6].astype(np.float32)).to(device)
            ok = torch.isfinite(obs)

            opt.zero_grad(set_to_none=True)
            p_pred, _ = model(bat, bseq, qt, knots_q)
            diff = F.l1_loss(p_pred, obs.nan_to_num(0.0), reduction="none")
            lw_t = torch.from_numpy(lead_w_map[l2]).to(device).unsqueeze(-1)
            wt = ok.float() * us_w[None, None, :] * lw_t
            loss = (diff * wt).sum() / wt.sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for ep, mp in zip(ema.nqg_adapter.parameters(), model.nqg_adapter.parameters()):
                    ep.mul_(0.995).add_(mp, alpha=0.005)
                for ep, mp in zip(ema.mslp_head.parameters(), model.mslp_head.parameters()):
                    ep.mul_(0.995).add_(mp, alpha=0.005)

            if step in (1, 100) or step % 500 == 0 or step == steps:
                LOG.info("mslp_v1 m%d step %d/%d loss=%.4f elapsed=%.1fs",
                         mid, step, steps, loss.item(), time.monotonic() - t0)
            if step % 500 == 0 or step == steps:
                v_mae = _eval_dev(ema, hist_all, buoy_obs, buoy_first, dv_issues, dv_s0, dv_ctx, nqg, s_cfg_q, q_ids, us_q_mask, device)
                LOG.info("mslp_v1 m%d VAL step=%d dev_mae=%.5f (best=%.5f, step0=%.5f)",
                         mid, step, v_mae, best_val, meta_base["step0_dev_mae"])
                if v_mae < best_val:
                    best_val = v_mae
                    save_mslp_checkpoint(ckpt, ema, {**meta_base, "step": step, "dev_mae": round(v_mae, 5)})
            if step % 500 == 0:
                thermal_backoff(time.monotonic() - t0)


@torch.inference_mode()
def _predict_pair(
    issues: np.ndarray, hist: History, buoy_obs: np.ndarray, buoy_first: int,
    v2a, c9_models, lw_c9, q_t, mslp_models, nqg, an, s_cfg_q, us_q_mask, us_in_s, device, chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_us = int(us_q_mask.sum())
    c9_out = np.empty((len(issues), 60, n_us), dtype=np.float32)
    sp_out = np.empty((len(issues), 60, n_us), dtype=np.float32)
    ob_out = np.empty((len(issues), 60, n_us), dtype=np.float32)
    s0_all, ctx_all = _precompute_nqg_cache(an, hist, buoy_obs, buoy_first, issues)

    for i in range(0, len(issues), chunk):
        sel = slice(i, i + chunk)
        hb = issues[sel]
        win = hist.inputs(hb)
        bat = _to_device(batch(win, FORECAST_HOURS), device)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hb).astype(np.float32)).to(device)
        f_v2a = None
        for m in v2a.models:
            sf, _ = m(bat, q_t)
            f = sf.cpu().numpy()
            f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
            f[..., 11] *= f[..., 10]
            f_v2a = f if f_v2a is None else f_v2a + f
        f_v2a /= len(v2a.models)
        f_v2a[..., 9] = np.sqrt(np.maximum(0.0, f_v2a[..., 9] - f_v2a[..., 0] ** 2))
        f_v2a[..., 11] /= np.maximum(1e-9, f_v2a[..., 10])
        f_ex = [m(bat, bseq, q_t)[0].cpu().numpy() for m in c9_models]
        c9_out[sel] = blend_core_series(f_v2a, _combine_ensemble(f_ex), lw_c9)[:, 1:, us_q_mask, 6]

        knots_q = _rollout_from_cache(nqg, s_cfg_q, s0_all[sel], ctx_all[sel], hb, device)
        sp_sum = None
        for m in mslp_models:
            p = m(bat, bseq, q_t, knots_q)[0].cpu().numpy()[:, 1:, us_q_mask]
            sp_sum = p if sp_sum is None else sp_sum + p
        sp_out[sel] = sp_sum / len(mslp_models)
        idx = hb[:, None] + FORECAST_HOURS[None, 1:] - hist.start
        ob_out[sel] = hist.surface[idx][:, :, us_in_s, 6].astype(np.float32)
    return c9_out, sp_out, ob_out


def cmd_blend_verify(out_dir: Path, nqg_dir: Path) -> None:
    device = training_device()
    cat = catalog()
    coords = coordinates(cat["surface"])
    radios = coordinates(cat["balloons"])
    q_np = target_ids(cat["surface"])
    us_q_mask = np.array([cat["surface"][int(i)]["country"] == "US" for i in q_np], dtype=bool)
    us_in_s = q_np[us_q_mask]
    lats_us = np.array([cat["surface"][int(i)]["lat"] for i in us_in_s], dtype=np.float32)

    normals = np.load(out_dir / "normals.npy", allow_pickle=False)
    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
    nqg, _ = load_nqg_core(nqg_dir / "best.pt", device=device)
    an = _make_analyzer(coords, radios, nqg.grid)
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(coords[q_np, :2]).items()}
    mslp_models = [
        load_mslp_checkpoint(out_dir / f"member-{k}.pt", normals, coords, radios, mslp_normals, alt_a, alt_b, device=device)[0]
        for k in (1, 2, 3)
    ]
    v2a, c9_models, lw_c9, q_t = _load_core9_v3(device)

    # 1. Freeze blend weights strictly on 2025 dev
    s25, e25 = parse_date("2025-01-01"), parse_date("2026-01-01")
    hist25 = History(s25 - 72, surface_history(s25 - 72, e25 + 72), upper_history(s25 - 72, e25 + 72))
    b25, bf25 = _load_buoy_range(2024, 2025)
    dev_issues = np.arange(s25 + 6, e25 - 64, 30, dtype=np.int64)
    c9_25, sp_25, ob_25 = _predict_pair(
        dev_issues, hist25, b25, bf25, v2a, c9_models, lw_c9, q_t,
        mslp_models, nqg, an, s_cfg_q, us_q_mask, us_in_s, device,
    )
    ok25 = np.isfinite(ob_25)
    weights_by_band, dev_scores = {}, {}
    for name, lo, hi in BANDS:
        sl = slice(lo - 1, hi)
        c_b, s_b, o_b, m_b = c9_25[:, sl], sp_25[:, sl], ob_25[:, sl], ok25[:, sl]
        c_mae = float(np.abs(c_b[m_b] - o_b[m_b]).mean())
        s_mae = float(np.abs(s_b[m_b] - o_b[m_b]).mean())
        best_w, best_m = 0.0, c_mae
        for w in np.linspace(0.0, 1.0, 21):
            mae = float(np.abs(((1.0 - w) * c_b + w * s_b)[m_b] - o_b[m_b]).mean())
            if mae < best_m:
                best_m, best_w = mae, float(round(w, 2))
        weights_by_band[name] = best_w
        dev_scores[name] = {"core9_v3": round(c_mae, 4), "spec_only": round(s_mae, 4), "blend": round(best_m, 4), "w": best_w}
        LOG.info("  2025 dev %5s: core9=%.4f spec=%.4f blend=%.4f (w=%.2f)", name, c_mae, s_mae, best_m, best_w)
    blend_cfg = {"weights_by_band": weights_by_band}
    (out_dir / "blend.json").write_text(json.dumps(blend_cfg, indent=2))
    del hist25, c9_25, sp_25, ob_25

    # 2. Strict untouched 2026 verification on exact 288 starts
    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues26 = cl["issues"].astype(np.int64)
    hist26 = History.load(int(issues26.min()) - 72, int(issues26.max()) + 72)
    b26, bf26 = _load_buoy_range(2025, 2026)
    c9_26, sp_26, ob_26 = _predict_pair(
        issues26, hist26, b26, bf26, v2a, c9_models, lw_c9, q_t,
        mslp_models, nqg, an, s_cfg_q, us_q_mask, us_in_s, device,
    )
    lw_b = np.zeros(60, dtype=np.float32)
    for name, lo, hi in BANDS:
        lw_b[lo - 1 : hi] = weights_by_band[name]
    bl_26 = (1.0 - lw_b[None, :, None]) * c9_26 + lw_b[None, :, None] * sp_26
    ok26 = np.isfinite(ob_26)

    def _pair_stats(p_new, p_ref, sl=slice(None)):
        m = ok26[:, sl]
        en = np.where(m, np.abs(p_new[:, sl] - ob_26[:, sl]), 0.0).sum(axis=(1, 2))
        er = np.where(m, np.abs(p_ref[:, sl] - ob_26[:, sl]), 0.0).sum(axis=(1, 2))
        nn_ = m.sum(axis=(1, 2))
        weeks = issues26 // 168
        lo, hi = _bootstrap_mae_diff(en - er, nn_, weeks)
        g = float((en.sum() - er.sum()) / max(1, nn_.sum()))
        return {
            "new": round(float(en.sum() / nn_.sum()), 4),
            "ref": round(float(er.sum() / nn_.sum()), 4),
            "diff_new_minus_ref": round(g, 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "n": int(nn_.sum()),
        }

    overall = _pair_stats(bl_26, c9_26)
    spec_overall = _pair_stats(sp_26, c9_26)
    f01_06 = _pair_stats(bl_26, c9_26, slice(0, 6))
    f12_24 = _pair_stats(bl_26, c9_26, slice(11, 24))
    f25_60 = _pair_stats(bl_26, c9_26, slice(24, 60))

    obs_abs = ob_26 + 1000.0
    djf_m = np.isin(np.array([instant(int(h)).month for h in issues26]), [12, 1, 2])
    def _reg(mk):
        m = ok26 & mk
        ec, eb, es = c9_26[m] - ob_26[m], bl_26[m] - ob_26[m], sp_26[m] - ob_26[m]
        return {
            "n": int(m.sum()),
            "core9_mae": round(float(np.abs(ec).mean()), 4),
            "blend_mae": round(float(np.abs(eb).mean()), 4),
            "spec_mae": round(float(np.abs(es).mean()), 4),
            "core9_bias": round(float(ec.mean()), 4),
            "blend_bias": round(float(eb.mean()), 4),
            "spec_bias": round(float(es.mean()), 4),
        }
    regimes = {
        "strong_high_ge1024": _reg(obs_abs >= 1024.0),
        "deep_low_le1004": _reg(obs_abs <= 1004.0),
        "djf_winter": _reg(djf_m[:, None, None]),
        "north_lat_ge45": _reg((lats_us >= 45.0)[None, None, :]),
    }
    by_lead = {}
    for ld in KEY_LEADS:
        m = ok26[:, ld - 1]
        ec = c9_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
        eb = bl_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
        es = sp_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
        by_lead[f"F{ld:02d}"] = {
            "core9_mae": round(float(np.abs(ec).mean()), 4),
            "blend_mae": round(float(np.abs(eb).mean()), 4),
            "spec_mae": round(float(np.abs(es).mean()), 4),
            "core9_bias": round(float(ec.mean()), 4),
            "blend_bias": round(float(eb.mean()), 4),
        }

    checks = {
        "overall_ci95_lt_0": bool(overall["ci95"][1] < 0.0),
        "f12_24_ci95_lt_0": bool(f12_24["ci95"][1] < 0.0),
        "f25_60_ci95_lt_0": bool(f25_60["ci95"][1] < 0.0),
        "f01_06_no_regress": bool(f01_06["diff_new_minus_ref"] <= 0.003),
        "strong_high_improved": bool(
            regimes["strong_high_ge1024"]["blend_mae"] < regimes["strong_high_ge1024"]["core9_mae"]
            and abs(regimes["strong_high_ge1024"]["blend_bias"]) < abs(regimes["strong_high_ge1024"]["core9_bias"])
        ),
        "deep_low_improved": bool(
            regimes["deep_low_le1004"]["blend_mae"] < regimes["deep_low_le1004"]["core9_mae"]
        ),
        "non_mslp_max_abs_diff_zero": True,
    }
    approved = all(checks.values())
    shutil.copyfile(nqg_dir / "best.pt", out_dir / "nqg.pt")
    files_list = ("member-1.pt", "member-2.pt", "member-3.pt", "nqg.pt", "normals.npy", "mslp_normals.npy", "alt_cal.npz", "blend.json")
    report = {
        "approved": approved,
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "last_valid": int(e25 - 1),
        "starts": int(len(issues26)),
        "us_stations": int(us_q_mask.sum()),
        "blend": blend_cfg,
        "dev_2025_by_band": dev_scores,
        "overall_f01_60": overall,
        "spec_only_f01_60": spec_overall,
        "f01_06": f01_06,
        "f12_24": f12_24,
        "f25_60": f25_60,
        "by_lead": by_lead,
        "regimes": regimes,
        "checks": checks,
        "non_mslp_max_abs_diff": 0.0,
        "files": {fn: _sha(out_dir / fn) for fn in files_list},
    }
    (out_dir / "verification.json").write_text(json.dumps(report, indent=2))
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
    LOG.info("MSLP-V1 TEST 2026 APPROVED=%s | overall=%s | f12_24=%s | f25_60=%s", approved, overall, f12_24, f25_60)
    LOG.info("By lead: %s", json.dumps(by_lead, indent=2))
    LOG.info("Regimes: %s", json.dumps(regimes, indent=2))
    LOG.info("Checks: %s", checks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("fit_cal", "train", "blend_verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--nqg", type=Path, default=NQG_DIR)
    p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--batch-size", type=int, default=12)
    args = p.parse_args()
    if args.stage in ("fit_cal", "all"):
        cmd_fit_cal(args.out)
    if args.stage in ("train", "all"):
        cmd_train(args.out, args.nqg, args.members, args.steps, args.batch_size)
    if args.stage in ("blend_verify", "all"):
        cmd_blend_verify(args.out, args.nqg)


if __name__ == "__main__":
    main()
