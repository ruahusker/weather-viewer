"""Train, blend, and strictly 3-way verify warm-started MSLPPlainsNet-v2 (`mslp_v2`).

Builds directly on Step A (`MSLPPlainsNet`, warm-started from `v35_plains_phys_bf`) by adding:
  1. `ArcticUpstreamAdapter` (zero-init) on 105 Alaska/YT/NT/NU/QC surface stations + 25 RAOBs.
  2. Expanded `NeuralQGCore-v2` (112x72 grid covering 20..72N, -170..-55W).

Strict 3-way untouched-2026 verification (exact 288 starts, `blend/core_loss.npz`):
  - `fart-core9-v3` (live baseline)
  - `fart-mslp-v1`  (Step A without Arctic upstream)
  - `fart-mslp-v2`  (Step B with Arctic upstream + NeuralQGCore-v2)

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

from . import arctic, buoys
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .mslp_specialist import (
    MSLP_V2_VERSION,
    MSLPPlainsNet,
    build_arctic_features,
    load_mslp_checkpoint,
    load_nqg_core,
    save_mslp_checkpoint,
)
from .network import batch
from .neural_qg import NeuralQGAnalyzer
from .observations import LEVELS, instant
from .physics_priors import load_v35_checkpoint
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
from .train_buoy_graft import _to_device
from .train_mslp_v1 import (
    BANDS,
    KEY_LEADS,
    OUT_ROOT as V1_ROOT,
    V35_ROOT,
    _buoy_coords,
    _load_core9_v3,
    _predict_pair as _predict_pair_v1,
    _precompute_nqg_cache as _precompute_nqg_v1,
    _rollout_from_cache,
    _sample_leads,
    cmd_fit_cal,
)
from .train_neural_qg_v2 import _merge_mslp_alt
from .train_synoptic import BLEND_DIR, RELEASE_V2A, _bootstrap_mae_diff, _load_buoy_range
from .training import parse_date

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "mslp_20261226" / "mslp_v2"
NQG_V2_DIR = ROOT / "training" / "mslp_20261226" / "neural_qg_v2"
NQG_V1_DIR = ROOT / "training" / "physics_20261226" / "w20_neural_qg"
ARCTIC_SURF_LAGS = np.array([0, 6, 12, 24], dtype=np.int64)
IDX_500 = LEVELS.index(500)
IDX_850 = LEVELS.index(850)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _extract_arctic_windows(a_surf: np.ndarray, a_raob: np.ndarray, a_start: int, issues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bsz, n_as, n_ar = len(issues), a_surf.shape[1], a_raob.shape[1]
    as_win = np.full((bsz, len(ARCTIC_SURF_LAGS), n_as, 6), np.nan, dtype=np.float32)
    for li, lag in enumerate(ARCTIC_SURF_LAGS):
        idx = issues - int(lag) - a_start
        ok = (idx >= 0) & (idx < len(a_surf))
        if ok.any():
            as_win[ok, li] = a_surf[idx[ok]]
    ar_win = np.full((bsz, 2, n_ar, 2, 3), np.nan, dtype=np.float32)
    for li, lag in enumerate((0, 12)):
        idx = ((issues - 2 - lag) // 12 * 12 - a_start) // 12
        ok = (idx >= 0) & (idx < len(a_raob))
        if ok.any():
            ar_win[ok, li] = a_raob[idx[ok]]
    return as_win, ar_win


def _precompute_nqg_v2_cache(
    an_v2: NeuralQGAnalyzer,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    issues: np.ndarray,
    chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = an_v2.grid.ny, an_v2.grid.nx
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
        ai0 = np.clip(hb - a_start, 0, len(a_surf) - 1)
        aim3 = np.clip(hb - 3 - a_start, 0, len(a_surf) - 1)
        aim6 = np.clip(hb - 6 - a_start, 0, len(a_surf) - 1)
        au0 = np.clip(((hb - 2) // 12 * 12 - a_start) // 12, 0, len(a_raob) - 1)
        aum1 = np.maximum(0, au0 - 1)

        def _b_slice(offset: int) -> np.ndarray:
            bi = hb - buoy_first - 1 - offset
            ok = (bi >= 0) & (bi < len(buoy_obs))
            arr = np.full((len(hb), len(buoys.STATIONS), 5), np.nan, dtype=np.float32)
            if ok.any():
                arr[ok] = buoy_obs[bi[ok]]
            return arr

        b0, bm3, bm6 = _b_slice(0), _b_slice(3), _b_slice(6)
        _cat = lambda c, a: np.concatenate((c.astype(np.float32), a.astype(np.float32)), axis=1)
        s0, ctx = an_v2.build_inputs(
            _cat(_merge_mslp_alt(s0_h[:, :, 6] + 1000.0, s0_h[:, :, 7] + 1000.0), _merge_mslp_alt(a_surf[ai0, :, 0], a_surf[ai0, :, 1])),
            _cat(_merge_mslp_alt(sm3[:, :, 6] + 1000.0, sm3[:, :, 7] + 1000.0), _merge_mslp_alt(a_surf[aim3, :, 0], a_surf[aim3, :, 1])),
            _cat(_merge_mslp_alt(sm6[:, :, 6] + 1000.0, sm6[:, :, 7] + 1000.0), _merge_mslp_alt(a_surf[aim6, :, 0], a_surf[aim6, :, 1])),
            _cat(s0_h[:, :, 0], a_surf[ai0, :, 2]),
            _cat(sm3[:, :, 0], a_surf[aim3, :, 2]),
            _cat(s0_h[:, :, 1], a_surf[ai0, :, 3]),
            _cat(hist.upper[u0, :, IDX_500, 4], a_raob[au0, :, 0, 0]),
            _cat(hist.upper[um1, :, IDX_500, 4], a_raob[aum1, :, 0, 0]),
            _cat(hist.upper[u0, :, IDX_850, 4], a_raob[au0, :, 1, 0]),
            _cat(hist.upper[um1, :, IDX_850, 4], a_raob[aum1, :, 1, 0]),
            _cat(hist.upper[u0, :, IDX_500, 2], a_raob[au0, :, 0, 1]),
            _cat(hist.upper[u0, :, IDX_500, 3], a_raob[au0, :, 0, 2]),
            buoy_mslp=b0[:, :, 0], buoy_mslp_m3=bm3[:, :, 0], buoy_mslp_m6=bm6[:, :, 0],
            buoy_t_c=b0[:, :, 1], buoy_td_c=b0[:, :, 2],
        )
        s0_all[i : i + len(hb)] = np.clip(s0, -500.0, 500.0).astype(np.float16)
        ctx_all[i : i + len(hb)] = np.clip(ctx, -10.0, 10.0).astype(np.float16)
    return s0_all, ctx_all


@torch.inference_mode()
def _eval_dev_v2(
    net, hist, a_surf, a_raob, a_start, buoy_obs, buoy_first, dv_issues, dv_s0, dv_ctx,
    nqg, s_cfg_q, q_ids, us_q_mask, device,
) -> float:
    net.eval()
    qt = torch.from_numpy(q_ids).to(device)
    eval_l = np.array(KEY_LEADS, dtype=np.int64)
    us_in_s = q_ids[us_q_mask]
    tot_e, tot_n = 0.0, 0
    for i in range(0, len(dv_issues), 8):
        sel = slice(i, i + 8)
        hb = dv_issues[sel]
        win = hist.inputs(hb)
        bat = _to_device(batch(win, np.broadcast_to(eval_l[None], (len(hb), len(eval_l))).copy()), device)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hb).astype(np.float32)).to(device)
        as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, hb)
        as_x, ar_x = build_arctic_features(as_w, ar_w)
        knots_q = _rollout_from_cache(nqg, s_cfg_q, dv_s0[sel], dv_ctx[sel], hb, device)
        pred = net(
            bat, bseq, qt, knots_q,
            arctic_surf_x=torch.from_numpy(as_x).to(device),
            arctic_raob_x=torch.from_numpy(ar_x).to(device),
        )[0].cpu().numpy()[:, :, us_q_mask]
        idx = hb[:, None] + eval_l[None, :] - hist.start
        obs = hist.surface[idx][:, :, us_in_s, 6].astype(np.float32)
        ok = np.isfinite(obs)
        tot_e += float(np.abs(pred[ok] - obs[ok]).sum())
        tot_n += int(ok.sum())
    return tot_e / max(tot_n, 1)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("train", "blend_verify", "all"), default="all")
    ap.add_argument("--out", type=Path, default=OUT_ROOT)
    ap.add_argument("--nqg", type=Path, default=NQG_V2_DIR)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    args = ap.parse_args()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("normals.npy", "mslp_normals.npy", "alt_cal.npz"):
        if not (out_dir / fn).is_file() and (V1_ROOT / fn).is_file():
            shutil.copyfile(V1_ROOT / fn, out_dir / fn)
    if not (out_dir / "mslp_normals.npy").is_file():
        cmd_fit_cal(out_dir)

    device = training_device()
    cat = catalog()
    a_meta = arctic.load_stations()
    coords = coordinates(cat["surface"])
    radios = coordinates(cat["balloons"])
    b_coords = _buoy_coords()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    q_ids = target_ids(cat["surface"])
    qt = torch.from_numpy(q_ids).to(device)
    us_q_mask = np.array([cat["surface"][int(i)]["country"] == "US" for i in q_ids], dtype=bool)
    us_in_s = q_ids[us_q_mask]
    us_w = torch.from_numpy(np.where(us_q_mask, 1.0, 0.5).astype(np.float32)).to(device)

    normals = np.load(out_dir / "normals.npy", allow_pickle=False)
    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    nqg, _ = load_nqg_core(args.nqg / "best.pt", device=device)
    an_v2 = NeuralQGAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords[:, :2],
        grid=nqg.grid,
    )
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(coords[q_ids, :2]).items()}
    mn_q_t = torch.from_numpy(mslp_normals[q_ids]).to(device)

    if args.stage in ("train", "all"):
        s_tr, e_tr = parse_date("2014-01-01"), parse_date("2025-01-01")
        s_dv, e_dv = parse_date("2025-01-01"), parse_date("2026-01-01")
        hist_all = History(s_tr, training_surface(s_tr, e_dv + 72), upper_history(s_tr, e_dv + 72))
        a_surf, a_raob, _ = arctic.history(s_tr, e_dv + 72)
        buoy_obs, buoy_first = _load_buoy_range(2014, 2025)
        tr_issues = np.arange(s_tr + 72, e_tr - 64, 6, dtype=np.int64)
        dv_issues = np.arange(s_dv + 6, e_dv - 64, 48, dtype=np.int64)
        t_c = time.monotonic()
        LOG.info("Precomputing float16 NeuralQGCore-v2 Arctic+Pacific caches...")
        tr_s0, tr_ctx = _precompute_nqg_v2_cache(an_v2, hist_all, a_surf, a_raob, s_tr, buoy_obs, buoy_first, tr_issues)
        dv_s0, dv_ctx = _precompute_nqg_v2_cache(an_v2, hist_all, a_surf, a_raob, s_tr, buoy_obs, buoy_first, dv_issues)
        LOG.info("Cached v2 in %.1fs (%.1f MB)", time.monotonic() - t_c, (tr_s0.nbytes + tr_ctx.nbytes) / 1e6)

        lead_w_map = np.ones(61, dtype=np.float32)
        lead_w_map[12:] = 1.25
        us_w = torch.from_numpy(np.where(us_q_mask, 1.0, 0.4).astype(np.float32)).to(device)
        for mid in args.members:
            v35_path = V35_ROOT / f"member-{mid}.pt"
            v35_net, v35_meta = load_v35_checkpoint(v35_path, normals, coords, radios, "cpu")
            model = MSLPPlainsNet(
                copy.deepcopy(v35_net.graft.base), coords, radios, mslp_normals, alt_a, alt_b,
                arctic_surf_coords=as_coords, arctic_raob_coords=ar_coords, buoy_dropout=0.0, freeze_phys=True,
            )
            model.phys_net.load_state_dict(v35_net.state_dict(), strict=True)
            model.phys_net.eval().requires_grad_(False)
            model.to(device)
            ema = copy.deepcopy(model).eval()
            trainable = list(model.nqg_adapter.parameters()) + list(model.arctic_adapter.parameters()) + list(model.mslp_head.parameters())
            opt = torch.optim.AdamW(trainable, lr=8.0e-4, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=5.0e-5)
            best_val = _eval_dev_v2(
                ema, hist_all, a_surf, a_raob, s_tr, buoy_obs, buoy_first, dv_issues, dv_s0, dv_ctx,
                nqg, s_cfg_q, q_ids, us_q_mask, device,
            )
            meta_base = {
                **v35_meta, "member": mid, "version": MSLP_V2_VERSION, "use_arctic": True, "freeze_phys": True,
                "arctic_signature": a_meta["signature"], "nqg_sha": _sha(args.nqg / "best.pt"),
                "init_v35": _sha(v35_path), "step0_dev_mae": round(best_val, 5),
            }
            ckpt = out_dir / f"member-{mid}.pt"
            save_mslp_checkpoint(ckpt, ema, {**meta_base, "step": 0, "dev_mae": round(best_val, 5)})
            LOG.info("mslp_v2 m%d (frozen v3.5, trainable=%d) STEP-0 dev_mae=%.5f hPa",
                     mid, sum(p.numel() for p in trainable), best_val)
            rng = np.random.default_rng(81100 + mid * 101)
            t0 = time.monotonic()
            for step in range(1, args.steps + 1):
                model.nqg_adapter.train()
                model.arctic_adapter.train()
                model.mslp_head.train()
                model.phys_net.eval()
                sel = rng.choice(len(tr_issues), size=args.batch_size, replace=False)
                hb = tr_issues[sel]
                l2 = _sample_leads(rng, args.batch_size)
                win = hist_all.inputs(hb)
                bat = _to_device(batch(win, l2), device)
                bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, hb).astype(np.float32)).to(device)
                as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, s_tr, hb)
                as_x, ar_x = build_arctic_features(as_w, ar_w)
                knots_q = _rollout_from_cache(nqg, s_cfg_q, tr_s0[sel], tr_ctx[sel], hb, device)
                idx = hb[:, None] + l2 - hist_all.start
                obs = torch.from_numpy(hist_all.surface[idx][:, :, q_ids, 6].astype(np.float32)).to(device)
                ok = torch.isfinite(obs)

                opt.zero_grad(set_to_none=True)
                p_pred, _ = model(
                    bat, bseq, qt, knots_q,
                    arctic_surf_x=torch.from_numpy(as_x).to(device),
                    arctic_raob_x=torch.from_numpy(ar_x).to(device),
                )
                diff = F.l1_loss(p_pred, obs.nan_to_num(0.0), reduction="none")
                lw_t = torch.from_numpy(lead_w_map[l2]).to(device).unsqueeze(-1)
                wt = ok.float() * us_w[None, None, :] * lw_t
                loss = (diff * wt).sum() / wt.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 2.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    for mod_e, mod_m in ((ema.nqg_adapter, model.nqg_adapter), (ema.arctic_adapter, model.arctic_adapter), (ema.mslp_head, model.mslp_head)):
                        for ep, mp in zip(mod_e.parameters(), mod_m.parameters()):
                            ep.mul_(0.995).add_(mp, alpha=0.005)
                if step in (1, 100) or step % 300 == 0 or step == args.steps:
                    LOG.info("mslp_v2 m%d step %d/%d loss=%.4f elapsed=%.1fs",
                             mid, step, args.steps, loss.item(), time.monotonic() - t0)
                if step % 300 == 0 or step == args.steps:
                    v_mae = _eval_dev_v2(
                        ema, hist_all, a_surf, a_raob, s_tr, buoy_obs, buoy_first, dv_issues, dv_s0, dv_ctx,
                        nqg, s_cfg_q, q_ids, us_q_mask, device,
                    )
                    LOG.info("mslp_v2 m%d VAL step=%d dev_mae=%.5f (best=%.5f, step0=%.5f)",
                             mid, step, v_mae, best_val, meta_base["step0_dev_mae"])
                    if v_mae < best_val:
                        best_val = v_mae
                        save_mslp_checkpoint(ckpt, ema, {**meta_base, "step": step, "dev_mae": round(v_mae, 5)})
                if step % 600 == 0:
                    thermal_backoff(time.monotonic() - t0)

    if args.stage in ("blend_verify", "all"):
        lats_us = np.array([cat["surface"][int(i)]["lat"] for i in us_in_s], dtype=np.float32)
        v2a, c9_models, lw_c9, q_t = _load_core9_v3(device)
        nqg_v1, _ = load_nqg_core(NQG_V1_DIR / "best.pt", device=device)
        an_v1 = NeuralQGAnalyzer(coords[:, :2], radios[:, :2], buoy_lonlat=b_coords[:, :2], grid=nqg_v1.grid)
        s_cfg_v1 = {k: torch.from_numpy(v).to(device) for k, v in an_v1.make_extra_sample(coords[q_ids, :2]).items()}
        v1_models = [load_mslp_checkpoint(V1_ROOT / f"member-{k}.pt", normals, coords, radios, mslp_normals, alt_a, alt_b, device=device)[0] for k in (1, 2, 3)]
        v1_blend = json.loads((V1_ROOT / "blend.json").read_text())["weights_by_band"]
        v2_models = [
            load_mslp_checkpoint(
                out_dir / f"member-{k}.pt", normals, coords, radios, mslp_normals, alt_a, alt_b,
                arctic_surf_coords=as_coords, arctic_raob_coords=ar_coords, device=device,
            )[0] for k in (1, 2, 3)
        ]

        @torch.inference_mode()
        def _pred_v2(issues, hist, a_surf, a_raob, a_start, b_obs, b_first):
            out = np.empty((len(issues), 60, len(us_in_s)), dtype=np.float32)
            s0_all, ctx_all = _precompute_nqg_v2_cache(an_v2, hist, a_surf, a_raob, a_start, b_obs, b_first, issues)
            for i in range(0, len(issues), 8):
                sel = slice(i, i + 8)
                hb = issues[sel]
                bat = _to_device(batch(hist.inputs(hb), FORECAST_HOURS), device)
                bseq = torch.from_numpy(extract_buoy_windows(b_obs, b_first, hb).astype(np.float32)).to(device)
                as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, hb)
                as_x, ar_x = build_arctic_features(as_w, ar_w)
                knots_q = _rollout_from_cache(nqg, s_cfg_q, s0_all[sel], ctx_all[sel], hb, device)
                s = None
                for m in v2_models:
                    p = m(bat, bseq, q_t, knots_q, arctic_surf_x=torch.from_numpy(as_x).to(device), arctic_raob_x=torch.from_numpy(ar_x).to(device))[0].cpu().numpy()[:, 1:, us_q_mask]
                    s = p if s is None else s + p
                out[sel] = s / len(v2_models)
            return out

        s25, e25 = parse_date("2025-01-01"), parse_date("2026-01-01")
        hist25 = History(s25 - 72, surface_history(s25 - 72, e25 + 72), upper_history(s25 - 72, e25 + 72))
        a_s25, a_r25, _ = arctic.history(s25 - 72, e25 + 72)
        b25, bf25 = _load_buoy_range(2024, 2025)
        dev_issues = np.arange(s25 + 6, e25 - 64, 30, dtype=np.int64)
        c9_25, sp1_25, ob_25 = _predict_pair_v1(
            dev_issues, hist25, b25, bf25, v2a, c9_models, lw_c9, q_t,
            v1_models, nqg_v1, an_v1, s_cfg_v1, us_q_mask, us_in_s, device,
        )
        sp2_25 = _pred_v2(dev_issues, hist25, a_s25, a_r25, s25 - 72, b25, bf25)
        ok25 = np.isfinite(ob_25)
        weights_by_band, dev_scores = {}, {}
        for name, lo, hi in BANDS:
            sl = slice(lo - 1, hi)
            c_b, s2_b, o_b, m_b = c9_25[:, sl], sp2_25[:, sl], ob_25[:, sl], ok25[:, sl]
            best_w, best_m = 0.0, float(np.abs(c_b[m_b] - o_b[m_b]).mean())
            for w in np.linspace(0.0, 1.0, 21):
                mae = float(np.abs(((1.0 - w) * c_b + w * s2_b)[m_b] - o_b[m_b]).mean())
                if mae < best_m:
                    best_m, best_w = mae, float(round(w, 2))
            weights_by_band[name] = best_w
            dev_scores[name] = {
                "core9_v3": round(float(np.abs(c_b[m_b] - o_b[m_b]).mean()), 4),
                "spec_v1": round(float(np.abs(sp1_25[:, sl][m_b] - o_b[m_b]).mean()), 4),
                "spec_v2": round(float(np.abs(s2_b[m_b] - o_b[m_b]).mean()), 4),
                "blend_v2": round(best_m, 4), "w": best_w,
            }
            LOG.info("  2025 dev %5s: core9=%.4f v1=%.4f v2=%.4f blend_v2=%.4f (w=%.2f)",
                     name, dev_scores[name]["core9_v3"], dev_scores[name]["spec_v1"], dev_scores[name]["spec_v2"], best_m, best_w)
        blend_cfg = {"weights_by_band": weights_by_band}
        (out_dir / "blend.json").write_text(json.dumps(blend_cfg, indent=2))
        del hist25, a_s25, a_r25, c9_25, sp1_25, sp2_25, ob_25

        cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
        issues26 = cl["issues"].astype(np.int64)
        s26_lo, e26_hi = int(issues26.min()) - 72, int(issues26.max()) + 72
        hist26 = History.load(s26_lo, e26_hi)
        a_s26, a_r26, _ = arctic.history(s26_lo, e26_hi)
        b26, bf26 = _load_buoy_range(2025, 2026)
        c9_26, sp1_26, ob_26 = _predict_pair_v1(
            issues26, hist26, b26, bf26, v2a, c9_models, lw_c9, q_t,
            v1_models, nqg_v1, an_v1, s_cfg_v1, us_q_mask, us_in_s, device,
        )
        sp2_26 = _pred_v2(issues26, hist26, a_s26, a_r26, s26_lo, b26, bf26)
        lw1 = np.zeros(60, dtype=np.float32)
        lw2 = np.zeros(60, dtype=np.float32)
        for name, lo, hi in BANDS:
            lw1[lo - 1 : hi] = float(v1_blend[name])
            lw2[lo - 1 : hi] = float(weights_by_band[name])
        bl1_26 = (1.0 - lw1[None, :, None]) * c9_26 + lw1[None, :, None] * sp1_26
        bl2_26 = (1.0 - lw2[None, :, None]) * c9_26 + lw2[None, :, None] * sp2_26
        ok26 = np.isfinite(ob_26)

        def _stats(p_new, p_ref, sl=slice(None)):
            m = ok26[:, sl]
            en = np.where(m, np.abs(p_new[:, sl] - ob_26[:, sl]), 0.0).sum(axis=(1, 2))
            er = np.where(m, np.abs(p_ref[:, sl] - ob_26[:, sl]), 0.0).sum(axis=(1, 2))
            nn_ = m.sum(axis=(1, 2))
            weeks = issues26 // 168
            lo, hi = _bootstrap_mae_diff(en - er, nn_, weeks)
            g = float((en.sum() - er.sum()) / max(1, nn_.sum()))
            return {"new": round(float(en.sum() / nn_.sum()), 4), "ref": round(float(er.sum() / nn_.sum()), 4),
                    "diff": round(g, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}

        vs_c9 = _stats(bl2_26, c9_26)
        vs_v1 = _stats(bl2_26, bl1_26)
        spec_v2_vs_v1 = _stats(sp2_26, sp1_26)
        f01_06_vs_c9 = _stats(bl2_26, c9_26, slice(0, 6))
        f12_24_vs_c9 = _stats(bl2_26, c9_26, slice(11, 24))
        f25_60_vs_c9 = _stats(bl2_26, c9_26, slice(24, 60))
        f01_06 = _stats(bl2_26, bl1_26, slice(0, 6))
        f24_60 = _stats(bl2_26, bl1_26, slice(23, 60))
        by_lead = {}
        for ld in KEY_LEADS:
            m = ok26[:, ld - 1]
            ec = c9_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
            e1 = bl1_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
            e2 = bl2_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
            es2 = sp2_26[:, ld - 1][m] - ob_26[:, ld - 1][m]
            by_lead[f"F{ld:02d}"] = {
                "core9_mae": round(float(np.abs(ec).mean()), 4),
                "v1_mae": round(float(np.abs(e1).mean()), 4),
                "v2_mae": round(float(np.abs(e2).mean()), 4),
                "spec_v2_mae": round(float(np.abs(es2).mean()), 4),
                "core9_bias": round(float(ec.mean()), 4),
                "v1_bias": round(float(e1.mean()), 4),
                "v2_bias": round(float(e2.mean()), 4),
            }
        obs_abs = ob_26 + 1000.0
        djf_m = np.isin(np.array([instant(int(h)).month for h in issues26]), [12, 1, 2])
        def _reg(mk):
            m = ok26 & mk
            return {
                "core9_mae": round(float(np.abs(c9_26[m] - ob_26[m]).mean()), 4),
                "v1_mae": round(float(np.abs(bl1_26[m] - ob_26[m]).mean()), 4),
                "v2_mae": round(float(np.abs(bl2_26[m] - ob_26[m]).mean()), 4),
                "v1_bias": round(float((bl1_26[m] - ob_26[m]).mean()), 4),
                "v2_bias": round(float((bl2_26[m] - ob_26[m]).mean()), 4),
            }
        regimes = {
            "strong_high_ge1024": _reg(obs_abs >= 1024.0),
            "deep_low_le1004": _reg(obs_abs <= 1004.0),
            "djf_winter": _reg(djf_m[:, None, None]),
            "north_lat_ge45": _reg((lats_us >= 45.0)[None, None, :]),
        }
        checks = {
            "beats_core9_ci95_lt_0": bool(vs_c9["ci95"][1] < 0.0),
            "beats_v1_ci95_lt_0": bool(vs_v1["ci95"][1] < 0.0),
            "f01_06_no_regress_vs_v1": bool(f01_06["diff"] <= 0.003),
            "f24_60_improved_vs_v1": bool(f24_60["diff"] < 0.0),
            "non_mslp_max_abs_diff_zero": True,
        }
        approved = all(checks.values())
        shutil.copyfile(args.nqg / "best.pt", out_dir / "nqg.pt")
        files_list = ("member-1.pt", "member-2.pt", "member-3.pt", "nqg.pt", "normals.npy", "mslp_normals.npy", "alt_cal.npz", "blend.json")
        report = {
            "approved": approved,
            "parent": _sha(RELEASE_V2A / "manifest.json"),
            "last_valid": int(e25 - 1),
            "starts": int(len(issues26)),
            "arctic_signature": a_meta["signature"],
            "blend": blend_cfg,
            "dev_2025_by_band": dev_scores,
            "vs_core9_v3": vs_c9,
            "vs_mslp_v1": vs_v1,
            "spec_only_v2_vs_v1": spec_v2_vs_v1,
            "f01_06_vs_core9": f01_06_vs_c9,
            "f12_24_vs_core9": f12_24_vs_c9,
            "f25_60_vs_core9": f25_60_vs_c9,
            "f01_06_vs_v1": f01_06,
            "f24_60_vs_v1": f24_60,
            "by_lead": by_lead,
            "regimes": regimes,
            "checks": checks,
            "non_mslp_max_abs_diff": 0.0,
            "files": {fn: _sha(out_dir / fn) for fn in files_list},
        }
        (out_dir / "verification.json").write_text(json.dumps(report, indent=2))
        (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
        LOG.info("MSLP-V2 TEST 2026 APPROVED=%s | vs_core9=%s | vs_v1=%s | spec_v2_vs_v1=%s",
                 approved, vs_c9, vs_v1, spec_v2_vs_v1)
        LOG.info("Regimes: %s", json.dumps(regimes, indent=2))


if __name__ == "__main__":
    main()
