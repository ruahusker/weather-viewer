"""Train, select on 2025 dev, and strictly verify 100% obs-only PlainsNet-v6.

Conditioned on frozen `NeuralAtmos-v1` 22-channel 3D rollout knots (19 state
channels + `wet_logit` + `sat700_logit` for RH>=85/90%), keeping all verified
`PlainsNet-v5` upgrades intact (altimeter fill, seasonal MSLP normals, native
Arctic surface+RAOB adapter, bias-free PhysicsPlainsNet).

Zero-disk-cache knot storage: precomputes 6-hourly `NeuralAtmos-v1` station
knots directly in RAM as `float16` (sized cleanly for 64 GB unified RAM).

Strict chronology:
  - Train: 2014-01-05 to 2025-01-01 (all 24 diurnal hours via causal 6h cache)
  - Dev:   2025-01-01 to 2026-01-01 (checkpoint selection & blend freeze)
  - Test:  Untouched 2026 (288 exact starts, US ASOS + 128 rural USCRN + RAOBs
           incl. 700 hPa RH>=85/90% saturation AUC/freq + live-8-RAOB ablation)

Zero HRRR, GFS, ERA5, NWP, reanalysis, or USCRN inputs in training/selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import arctic, buoys
from . import train_plains_v32 as v32
from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .conditions import blend_core_series
from .coverage import HORIZON
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .mslp_specialist import build_arctic_features, load_nqg_core
from .network import batch
from .neural_atmos import NeuralAtmosAnalyzer, magnus_rh
from .neural_qg import NeuralQGAnalyzer
from .observations import LEVELS
from .physics_priors import (
    hydrostatic_hypsometric_loss,
    load_v35_checkpoint,
    surface_consistency_loss,
)
from .plains_v5 import LIVE_ARCTIC_RAOBS, load_v5_checkpoint
from .plains_v6 import (
    KNOT_LEADS_V6,
    NA_CHANNELS,
    PlainsNetV6,
    V6_VERSION,
    build_na_inputs_from_arrays,
    load_neural_atmos_core,
    load_v6_checkpoint,
    rollout_na_knots,
    save_v6_checkpoint,
)
from .records import (
    History,
    UPPER_STEPS,
    coordinates,
    target_ids,
    training_surface,
    upper_history,
)
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device
from .train_neural_atmos import _auc_binary
from .train_plains_v34 import _blend_multi, _short_lead_sample
from .train_plains_v5 import (
    CORE9_V3_BLEND,
    HYPSO_W,
    LEAD_BANDS,
    MSLP_BONUS_W,
    MSLP_V1_ROOT,
    NQG_V2_ROOT,
    SURF_CONS_W,
    V34_ROOT,
    V35_ROOT,
    _lw_from_map,
    _mslp_bonus_loss,
    _predict_std_group,
    _predict_v5_group,
)
from .train_mslp_v2 import _extract_arctic_windows
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import (
    build,
    components,
    event6,
    gauge_targets,
    parse_date,
    temperature_normals,
)
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "v6_plains_arctic_na"
NA_V1_ROOT = ROOT / "training" / "neural_atmos_v1"
V5_ROOT = ROOT / "training" / "v5_plains_arctic_nqg"

MEMBER_SPECS_V6 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 66101, "lr": 9.0e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 66202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 66303, "lr": 8.0e-4},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _prep_assets(out_dir: Path, na_ckpt: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (MSLP_V1_ROOT / "mslp_normals.npy", out_dir / "mslp_normals.npy"),
        (MSLP_V1_ROOT / "alt_cal.npz", out_dir / "alt_cal.npz"),
        (na_ckpt, out_dir / "neural_atmos_v1.pt"),
    ]
    for src, dst in copies:
        if not dst.is_file():
            if not src.is_file():
                raise FileNotFoundError(f"Missing required asset: {src}")
            shutil.copyfile(src, dst)


def _slice_obs_for_na(
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    hb: np.ndarray,
    q_all: np.ndarray,
) -> dict[str, np.ndarray]:
    """Slice exact causal obs arrays at issue hours `hb` for `build_na_inputs_from_arrays`."""
    idx0 = hb - hist.start
    u0_i = idx0 // 12
    um1_i = np.maximum(0, u0_i - 1)
    a0_i = hb - s_lo
    ar0_i = a0_i // 12
    ar1_i = np.maximum(0, ar0_i - 1)
    bsz = len(hb)

    def _buoy_at(off: int) -> np.ndarray:
        bi = hb - buoy_first - 1 - off
        ok = (bi >= 0) & (bi < len(buoy_obs))
        out = np.full((bsz, len(buoys.STATIONS), 5), np.nan, dtype=np.float32)
        if ok.any():
            out[ok] = buoy_obs[bi[ok]]
        return out

    return {
        "s0": hist.surface[idx0][:, q_all].astype(np.float32),
        "sm1": hist.surface[idx0 - 1][:, q_all].astype(np.float32),
        "sm2": hist.surface[idx0 - 2][:, q_all].astype(np.float32),
        "sm3": hist.surface[idx0 - 3][:, q_all].astype(np.float32),
        "sm6": hist.surface[idx0 - 6][:, q_all].astype(np.float32),
        "u0": hist.upper[u0_i].astype(np.float32),
        "um1": hist.upper[um1_i].astype(np.float32),
        "a0": a_surf[a0_i].astype(np.float32),
        "a3": a_surf[a0_i - 3].astype(np.float32),
        "a6": a_surf[a0_i - 6].astype(np.float32),
        "ar0": a_raob[ar0_i].astype(np.float32),
        "ar1": a_raob[ar1_i].astype(np.float32),
        "b0": _buoy_at(0),
        "bm3": _buoy_at(3),
        "bm6": _buoy_at(6),
    }


@torch.inference_mode()
def _precompute_na_knots_ram(
    na_core,
    an: NeuralAtmosAnalyzer,
    s_cfg_q: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    cache_issues: np.ndarray,
    q_all: np.ndarray,
    n_r: int,
    device: torch.device,
    chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute frozen NeuralAtmos-v1 K=23 station knots as float16 arrays in RAM."""
    n_cyc = len(cache_issues)
    k_len = len(KNOT_LEADS_V6)
    n_q = len(q_all)
    est_gb = (n_cyc * k_len * (n_q + n_r) * NA_CHANNELS * 2) / 1e9
    LOG.info("Precomputing %d frozen NeuralAtmos-v1 K=%d knots in RAM (est %.2f GB float16)...", n_cyc, k_len, est_gb)
    sm = np.empty((n_cyc, k_len, n_q, NA_CHANNELS), dtype=np.float16)
    rm = np.empty((n_cyc, k_len, n_r, NA_CHANNELS), dtype=np.float16)
    t0 = time.monotonic()
    for i in range(0, n_cyc, chunk):
        j = min(n_cyc, i + chunk)
        hb = cache_issues[i:j]
        kw = _slice_obs_for_na(hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, hb, q_all)
        s0_t, ctx_t = build_na_inputs_from_arrays(an, device=device, **kw)
        ih_t = torch.from_numpy(hb.astype(np.int64)).to(device)
        sk, rk = rollout_na_knots(na_core, s_cfg_q, r_cfg, s0_t, ctx_t, ih_t, KNOT_LEADS_V6)
        sm[i:j] = sk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        rm[i:j] = rk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        if i == 0 or (i // chunk + 1) % 80 == 0 or j == n_cyc:
            LOG.info("  na-knots %d/%d (%.1fs)", j, n_cyc, time.monotonic() - t0)
    LOG.info("Done precomputing NeuralAtmos-v1 knots in %.1fs", time.monotonic() - t0)
    return sm, rm


def _validate_v6(
    model: PlainsNetV6,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    val_hours: np.ndarray,
    q_all: np.ndarray,
    surf_knots: np.ndarray,
    raob_knots: np.ndarray,
    cache_h0: int,
    device: torch.device,
) -> dict:
    model.eval()
    qt = torch.from_numpy(q_all).to(device)
    losses, t_errs, p_errs, td_errs = [], [], [], []
    with torch.inference_mode():
        for i in range(0, len(val_hours), 16):
            h = val_hours[i : i + 16]
            h_c = (h // 6) * 6
            c_idx = (h_c - cache_h0) // 6
            off = torch.from_numpy((h - h_c).astype(np.int64)).to(device)
            sk = torch.from_numpy(np.asarray(surf_knots[c_idx], dtype=np.float32)).to(device)
            rk = torch.from_numpy(np.asarray(raob_knots[c_idx], dtype=np.float32)).to(device)
            as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, h)
            as_x, ar_x = build_arctic_features(as_w, ar_w)
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            leads_2d = np.broadcast_to(EVAL_LEADS[None, :], (len(h), len(EVAL_LEADS)))
            bat = _to_device(batch(win, EVAL_LEADS), device)
            truth_np, prof_np = hist.labels(h, EVAL_LEADS, q_all)
            w6_np = event6(hist, h, leads_2d, q_all)
            f, a = model(
                bat, bseq, qt, sk, rk,
                arctic_surf_x=torch.from_numpy(as_x).to(device),
                arctic_raob_x=torch.from_numpy(ar_x).to(device),
                na_lead_offset=off,
            )
            truth = torch.from_numpy(truth_np).to(device)
            prof = torch.from_numpy(prof_np).to(device)
            w6 = torch.from_numpy(w6_np).to(device)
            loss = components(f, truth, a, prof, w6, bat.leads).sum()
            losses.append(float(loss.item()))
            ft = f.cpu().numpy()
            for ch, acc in ((0, t_errs), (1, td_errs), (6, p_errs)):
                ok = np.isfinite(truth_np[..., ch])
                acc.append((np.abs(ft[..., ch] - np.nan_to_num(truth_np[..., ch])) * ok).sum(axis=(0, 2)) / np.maximum(1, ok.sum(axis=(0, 2))))
    return {
        "loss": float(np.mean(losses)),
        "temp_mae": [round(float(x), 4) for x in np.mean(t_errs, axis=0)],
        "dew_mae": [round(float(x), 4) for x in np.mean(td_errs, axis=0)],
        "pressure_mae": [round(float(x), 4) for x in np.mean(p_errs, axis=0)],
    }


def _update_ema(ema: PlainsNetV6, model: PlainsNetV6, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def _build_na_analyzer(coords: np.ndarray, radios: np.ndarray, as_coords: np.ndarray, ar_coords: np.ndarray, b_coords: np.ndarray, grid) -> NeuralAtmosAnalyzer:
    topo = ROOT / "topography.tif"
    return NeuralAtmosAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords[:, :2],
        grid=grid,
        topo_path=topo if topo.is_file() else None,
    )


def cmd_smoke(out_dir: Path, na_ckpt: Path) -> None:
    """Fast smoke test verifying knot rollout, forward/backward, and finite validation."""
    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
    na_core, _ = load_neural_atmos_core(na_ckpt, device=device)
    an = _build_na_analyzer(coords, radios, as_coords, ar_coords, b_coords, na_core.grid)
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(radios[:, :2]).items()}

    s_lo = parse_date("2024-12-20")
    e_hi = parse_date("2025-01-05")
    hist = History(s_lo, training_surface(s_lo, e_hi - 1), upper_history(s_lo, e_hi - 1))
    a_surf, a_raob, _ = arctic.history(s_lo, e_hi)
    buoy_obs, buoy_first = _load_buoy_range(2024, 2025)
    issues = np.array([parse_date("2024-12-28"), parse_date("2024-12-29")], dtype=np.int64)
    kw = _slice_obs_for_na(hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, issues, q_all)
    s0_t, ctx_t = build_na_inputs_from_arrays(an, device=device, **kw)
    sk, rk = rollout_na_knots(na_core, s_cfg_q, r_cfg, s0_t, ctx_t, torch.from_numpy(issues).to(device))
    assert torch.isfinite(sk).all() and torch.isfinite(rk).all()

    normals = temperature_normals(hist.surface, s_lo, coords)
    mslp_normals = np.load(MSLP_V1_ROOT / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
    with np.load(MSLP_V1_ROOT / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
    base = build(normals, depth=3, dropout=0.1, upstream=True, adaptive=True, evolve=True)
    model = PlainsNetV6(base, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords).to(device)
    v32._init_nonzero_buoy_heads(model.phys_net.graft)
    as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, s_lo, issues)
    as_x, ar_x = build_arctic_features(as_w, ar_w)
    bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, issues)).to(device)
    bat = _to_device(batch(hist.inputs(issues), EVAL_LEADS), device)
    qt = torch.from_numpy(q_all[:64]).to(device)
    f, a = model(bat, bseq, qt, sk[:, :, :64], rk, arctic_surf_x=torch.from_numpy(as_x).to(device), arctic_raob_x=torch.from_numpy(ar_x).to(device))
    loss = f.mean() + a.mean()
    loss.backward()
    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
    LOG.info("PlainsNet-v6 SMOKE OK: device=%s sk=%s rk=%s f=%s a=%s gnorm=%.3f", device, tuple(sk.shape), tuple(rk.shape), tuple(f.shape), tuple(a.shape), gnorm)


def cmd_train(out_dir: Path, na_ckpt: Path, members: list[int], steps: int, batch_size: int, queries: int) -> None:
    _prep_assets(out_dir, na_ckpt)
    device = training_device()
    sites = catalog()
    surf_sites = sites["surface"]
    coords = coordinates(surf_sites)
    radios = coordinates(sites["balloons"])
    q_all = target_ids(surf_sites)
    q_pos = {int(s): i for i, s in enumerate(q_all)}
    prob = np.array([2.4 if surf_sites[i]["asos"] else 1.0 for i in q_all], dtype=np.float64)
    prob /= prob.sum()

    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)

    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    na_core, na_meta = load_neural_atmos_core(out_dir / "neural_atmos_v1.pt", device=device)
    an = _build_na_analyzer(coords, radios, as_coords, ar_coords, b_coords, na_core.grid)
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an.make_extra_sample(radios[:, :2]).items()}

    start_h = parse_date("2014-01-05")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    s_lo = start_h - 72
    hist = History(s_lo, training_surface(s_lo, end_h - 1), upper_history(s_lo, end_h - 1))
    a_surf, a_raob, _ = arctic.history(s_lo, end_h)
    buoy_obs, buoy_first = _load_buoy_range(2014, 2025)

    tr_slice = hist.surface[72 : split_h - start_h + 72]
    normals = temperature_normals(tr_slice, start_h, coords)
    np.save(out_dir / "normals.npy", normals.astype(np.float32))
    qualified = gauge_targets(tr_slice, start_h)

    tail = HORIZON + 24
    train_pool = np.arange(start_h, split_h - tail)
    coverage = np.isfinite(tr_slice[:, : min(72, tr_slice.shape[1]), 0]).sum(-1)
    n_pool = min(len(train_pool), len(coverage))
    train_pool = train_pool[:n_pool][coverage[:n_pool] >= 40]
    val_hours = np.linspace(split_h + 48, end_h - tail, 256, dtype=np.int64)

    cache_h0 = (start_h // 6) * 6
    cache_issues = np.arange(cache_h0, end_h - 60, 6, dtype=np.int64)
    surf_knots, raob_knots = _precompute_na_knots_ram(
        na_core, an, s_cfg_q, r_cfg, hist, a_surf, a_raob, s_lo,
        buoy_obs, buoy_first, cache_issues, q_all, len(radios), device,
    )
    del na_core, s_cfg_q, r_cfg, an
    if device.type == "mps":
        torch.mps.empty_cache()

    log_path = out_dir / "scores.jsonl"
    for spec in MEMBER_SPECS_V6:
        mid = int(spec["member"])
        if mid not in members:
            continue
        ckpt = out_dir / f"member-{mid}.pt"
        if ckpt.is_file():
            LOG.info("Skipping existing v6 member-%d (%s)", mid, ckpt)
            continue
        rng = np.random.default_rng(int(spec["seed"]))
        torch.manual_seed(int(spec["seed"]))
        base = build(
            normals,
            depth=int(spec["depth"]),
            dropout=float(spec["dropout"]),
            upstream=bool(spec["upstream"]),
            adaptive=bool(spec["adaptive"]),
            evolve=bool(spec["evolve"]),
        )
        model = PlainsNetV6(
            base, coords, radios, mslp_normals, alt_a, alt_b,
            as_coords, ar_coords,
            buoy_dropout=0.15, na_dropout=0.10, raob_drop=0.45, full_arctic_drop=0.10,
        )
        v32._init_nonzero_buoy_heads(model.phys_net.graft)
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in model.parameters())
        lr = float(spec["lr"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
        LOG.info("PlainsNet-v6 m%d init (params=%d, device=%s, na_step=%s)", mid, n_params, device, na_meta.get("step"))

        best_loss, best_step, best_tag = float("inf"), 0, "raw"
        check_every = 2000
        t0 = time.time()
        last_s = 0.0
        for step in range(1, steps + 1):
            thermal_backoff(last_s)
            ts = time.time()
            h = rng.choice(train_pool, size=batch_size, replace=False)
            h_c = (h // 6) * 6
            c_idx = (h_c - cache_h0) // 6
            off = torch.from_numpy((h - h_c).astype(np.int64)).to(device)
            q = rng.choice(q_all, size=min(queries, len(q_all)), replace=False, p=prob)
            q_idx_np = np.array([q_pos[int(s)] for s in q], dtype=np.int64)
            leads = _short_lead_sample(rng, batch_size, k=8)

            sk_sub = torch.from_numpy(np.asarray(surf_knots[c_idx][:, :, q_idx_np], dtype=np.float32)).to(device)
            rk_all = torch.from_numpy(np.asarray(raob_knots[c_idx], dtype=np.float32)).to(device)
            as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, s_lo, h)
            as_x, ar_x = build_arctic_features(as_w, ar_w)
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, leads), device)
            qt = torch.from_numpy(q).to(device)
            truth_np, prof_np = hist.labels(h, leads, q)
            w6_np = event6(hist, h, leads, q)

            endpoint = h[:, None] + leads - start_h
            keep = qualified[endpoint[..., None], q]
            truth_np[..., 8][~keep] = np.nan
            prev_idx = np.maximum(0, endpoint - 5)
            w6_np[~keep | ~qualified[prev_idx[..., None], q] | (endpoint < 5)[..., None]] = np.nan

            truth = torch.from_numpy(truth_np).to(device)
            prof = torch.from_numpy(prof_np).to(device)
            w6 = torch.from_numpy(w6_np).to(device)

            warm = min(1.0, step / max(1, steps // 14))
            cos = 0.03 + 0.485 * (1.0 + math.cos(math.pi * step / steps))
            opt.param_groups[0]["lr"] = float(lr * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            f, a = model(
                bat, bseq, qt, sk_sub, rk_all,
                arctic_surf_x=torch.from_numpy(as_x).to(device),
                arctic_raob_x=torch.from_numpy(ar_x).to(device),
                na_lead_offset=off,
            )
            base_loss = components(f, truth, a, prof, w6, bat.leads).sum()
            hy_loss = hydrostatic_hypsometric_loss(a)
            sc_loss = surface_consistency_loss(f)
            mb_loss = _mslp_bonus_loss(f, truth, bat.leads)
            loss = base_loss + HYPSO_W * hy_loss + SURF_CONS_W * sc_loss + MSLP_BONUS_W * mb_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, 0.9985 if step > 600 else 0.96)
            last_s = time.time() - ts

            if step == 500:
                LOG.info("V6 m%d step 500/%d elapsed=%.1fs (%.3fs/step)", mid, steps, time.time() - t0, (time.time() - t0) / 500.0)
            if step == 1 or step % check_every == 0 or step == steps:
                v_raw = _validate_v6(model, hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, val_hours, q_all, surf_knots, raob_knots, cache_h0, device)
                v_ema = _validate_v6(ema, hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, val_hours, q_all, surf_knots, raob_knots, cache_h0, device)
                cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mid, "step": step, "steps": steps,
                        "train_loss": round(float(loss.detach()), 4),
                        "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                        "tag": tag, "temp_mae": cand_v["temp_mae"], "dew_mae": cand_v["dew_mae"],
                        "pressure_mae": cand_v["pressure_mae"], "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                new_best = cand_v["loss"] < best_loss
                LOG.info(
                    "V6 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) T=%s Td=%s P=%s (%.0fs)",
                    mid, step, steps, v_raw["loss"], v_ema["loss"],
                    cand_v["loss"] if new_best else best_loss,
                    step if new_best else best_step, tag,
                    cand_v["temp_mae"], cand_v["dew_mae"], cand_v["pressure_mae"], time.time() - t0,
                )
                if new_best:
                    best_loss, best_step, best_tag = cand_v["loss"], step, tag
                    save_v6_checkpoint(cand_net, ckpt, {
                        **spec,
                        "params": n_params,
                        "bias_free": True,
                        "arctic_signature": a_meta["signature"],
                        "na_sha": _sha(out_dir / "neural_atmos_v1.pt"),
                        "na_step": na_meta.get("step"),
                        "step": step,
                        "tag": tag,
                        "val_loss": best_loss,
                        "start": int(start_h),
                        "split": int(split_h),
                        "end": int(end_h),
                    })


@torch.inference_mode()
def _predict_v6_group(
    models: list[PlainsNetV6],
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    issues: np.ndarray,
    q_all: np.ndarray,
    na_core,
    an: NeuralAtmosAnalyzer,
    s_cfg_q: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    qt = torch.from_numpy(q_all).to(device)
    surf_out, air_out = [], []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        kw = _slice_obs_for_na(hist, a_surf, a_raob, a_start, buoy_obs, buoy_first, h, q_all)
        s0_t, ctx_t = build_na_inputs_from_arrays(an, device=device, **kw)
        sk, rk = rollout_na_knots(na_core, s_cfg_q, r_cfg, s0_t, ctx_t, torch.from_numpy(h.astype(np.int64)).to(device))
        as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, h)
        as_x, ar_x = build_arctic_features(as_w, ar_w)
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, EVAL_LEADS), device)
        as_t = torch.from_numpy(as_x).to(device)
        ar_t = torch.from_numpy(ar_x).to(device)
        sf_list, af_list = [], []
        for m in models:
            sf, af = m(bat, bseq, qt, sk, rk, arctic_surf_x=as_t, arctic_raob_x=ar_t)
            sf_list.append(sf.cpu().numpy())
            af_list.append(af.cpu().numpy())
        surf_out.append(_combine_ensemble(sf_list))
        air_out.append(np.mean(af_list, axis=0).astype(np.float32))
    return np.concatenate(surf_out, axis=0), np.concatenate(air_out, axis=0)


def _score_candidate(
    name: str,
    pf: np.ndarray,
    pa: np.ndarray,
    hist: History,
    issues: np.ndarray,
    q_all: np.ndarray,
    uscrn_obs: np.ndarray,
    uscrn_grid: Analysis,
    terrain_coef: np.ndarray,
    v2a_ids: np.ndarray,
    t_start: int,
    batch_ua: list,
    lvl_idx: list[int],
    i700_pos: int,
) -> tuple[dict, dict]:
    n_u = uscrn_obs.shape[1]
    n_l = len(EVAL_LEADS)
    pi = {}
    row = {}
    for var, ch in FIELDS_MAP:
        obs = hist.surface[issues[:, None] + EVAL_LEADS[None, :] - hist.start][:, :, q_all, ch].astype(np.float32)
        ok = np.isfinite(obs)
        e_i = np.where(ok, np.abs(pf[..., ch] - obs), 0.0).sum(axis=(1, 2))
        n_i = ok.sum(axis=(1, 2))
        pi[var] = (e_i, n_i)
        row[var] = round(float(e_i.sum() / max(1, n_i.sum())), 5)
    # Precip Brier (ch10 = prob) vs >=0.01 in 1h gauge (ch8)
    pr_obs = hist.surface[issues[:, None] + EVAL_LEADS[None, :] - hist.start][:, :, q_all, 8].astype(np.float32)
    ok_pr = np.isfinite(pr_obs)
    yb = (pr_obs >= 0.01).astype(np.float32)
    ep_i = np.where(ok_pr, (pf[..., 10] - yb) ** 2, 0.0).sum(axis=(1, 2))
    np_i = ok_pr.sum(axis=(1, 2))
    pi["wet_brier"] = (ep_i, np_i)
    row["wet_brier"] = round(float(ep_i.sum() / max(1, np_i.sum())), 5)

    # Rural USCRN T
    eu_i = np.zeros(len(issues), dtype=np.float64)
    nu_i = np.zeros(len(issues), dtype=np.float64)
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start][..., 0]
        ok_u = np.isfinite(y_u)
        if not ok_u.any():
            continue
        valid = (h[:, None] + EVAL_LEADS).ravel()
        px = uscrn_grid.surface(pf[sl].reshape(-1, len(v2a_ids), pf.shape[-1]), valid, terrain_coef)
        up = constrain(px.reshape(len(h), n_l, n_u, -1))[..., 0]
        eu_i[sl] = (np.abs(up - np.nan_to_num(y_u)) * ok_u).sum(axis=(1, 2))
        nu_i[sl] = ok_u.sum(axis=(1, 2))
    pi["uscrn_temp_f"] = (eu_i, nu_i)
    row["uscrn_temp_f"] = round(float(eu_i.sum() / max(1, nu_i.sum())), 5)

    # Upper-air T/Td/Z + 700 hPa RH>=85/90%
    ua_t_err = ua_td_err = ua_z_err = 0.0
    ua_t_n = ua_td_n = ua_z_n = 0
    rh7_obs_list, rh7_pred_list = [], []
    for sl, ok_t, t0, ok_td, td0, ok_z, z0 in batch_ua:
        pa_s = pa[sl][..., lvl_idx, :]
        if ok_t.any():
            ua_t_err += float((np.abs(pa_s[..., 0] - t0) * ok_t).sum(dtype=np.float64))
            ua_t_n += int(ok_t.sum())
        if ok_td.any():
            ua_td_err += float((np.abs(pa_s[..., 1] - td0) * ok_td).sum(dtype=np.float64))
            ua_td_n += int(ok_td.sum())
        if ok_z.any():
            ua_z_err += float((np.abs(pa_s[..., 4] - z0) * ok_z).sum(dtype=np.float64))
            ua_z_n += int(ok_z.sum())
        ok7 = ok_t[..., i700_pos] & ok_td[..., i700_pos]
        if ok7.any():
            rh7_obs_list.append(magnus_rh(t0[..., i700_pos][ok7], td0[..., i700_pos][ok7]))
            rh7_pred_list.append(magnus_rh(pa_s[..., i700_pos, 0][ok7], pa_s[..., i700_pos, 1][ok7]))
    row["ua_temp_c"] = round(ua_t_err / max(1, ua_t_n), 5)
    row["ua_dew_c"] = round(ua_td_err / max(1, ua_td_n), 5)
    row["ua_z_m"] = round(ua_z_err / max(1, ua_z_n), 4)
    if rh7_obs_list:
        ro = np.concatenate(rh7_obs_list)
        rp = np.concatenate(rh7_pred_list)
        row["rh700_ge85_pct_pred"] = round(float((rp >= 0.85).mean() * 100.0), 3)
        row["rh700_ge90_pct_pred"] = round(float((rp >= 0.90).mean() * 100.0), 3)
        row["rh700_ge90_pct_obs"] = round(float((ro >= 0.90).mean() * 100.0), 3)
        row["rh700_ge85_auc"] = round(float(_auc_binary((ro >= 0.85).astype(np.float32), rp) or 0.0), 4)
        row["rh700_ge90_auc"] = round(float(_auc_binary((ro >= 0.90).astype(np.float32), rp) or 0.0), 4)
    return row, pi


def cmd_verify(out_dir: Path, v5_dir: Path) -> None:
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
    live8_mask = np.array([r["id"] in LIVE_ARCTIC_RAOBS for r in a_meta["raob"]], dtype=bool)

    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    na_core, _ = load_neural_atmos_core(out_dir / "neural_atmos_v1.pt", device=device)
    an_na = _build_na_analyzer(coords, radios, as_coords, ar_coords, b_coords, na_core.grid)
    s_cfg_na = {k: torch.from_numpy(v).to(device) for k, v in an_na.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_na = {k: torch.from_numpy(v).to(device) for k, v in an_na.make_extra_sample(radios[:, :2]).items()}

    nqg, _ = load_nqg_core(NQG_V2_ROOT / "best.pt", device=device)
    an_v2 = NeuralQGAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords[:, :2],
        grid=nqg.grid,
    )
    s_cfg_v2 = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_v2 = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(radios[:, :2]).items()}

    n6 = np.load(out_dir / "normals.npy", allow_pickle=False)
    m6 = [load_v6_checkpoint(out_dir / f"member-{k}.pt", n6, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n5 = np.load(v5_dir / "normals.npy", allow_pickle=False)
    m5 = [load_v5_checkpoint(v5_dir / f"member-{k}.pt", n5, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n34 = np.load(V34_ROOT / "normals.npy", allow_pickle=False)
    m34 = [v32.load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    n35 = np.load(V35_ROOT / "normals.npy", allow_pickle=False)
    m35 = [load_v35_checkpoint(V35_ROOT / f"member-{k}.pt", n35, coords, radios, device)[0] for k in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    lw_c9 = _lw_from_map(CORE9_V3_BLEND)
    w_a_c9 = float(np.mean(list(CORE9_V3_BLEND.values())))

    # Untouched 2026 verification on exact 288 starts
    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    s_lo, e_hi = int(issues.min()) - 72, int(issues.max()) + HORIZON + 24
    hist = History.load(s_lo, e_hi)
    a_s26, a_r26, _ = arctic.history(s_lo, e_hi)
    a_r26_l8 = a_r26.copy()
    a_r26_l8[:, ~live8_mask] = np.nan
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    p_v2a = np.empty((len(issues), len(EVAL_LEADS), len(q_all), 18), dtype=np.float32)
    a_v2a_l = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        sf, af = v2a.predict(hist.inputs(issues[sl]), EVAL_LEADS)
        p_v2a[sl] = sf
        a_v2a_l.append(af)
    a_v2a = np.concatenate(a_v2a_l, axis=0)

    p34, a34 = _predict_std_group(m34, hist, buoy_obs, buoy_first, issues, q_all, device)
    p35, a35 = _predict_std_group(m35, hist, buoy_obs, buoy_first, issues, q_all, device)
    p5_full, a5_full = _predict_v5_group(m5, hist, a_s26, a_r26, s_lo, buoy_obs, buoy_first, issues, q_all, nqg, an_v2, s_cfg_v2, r_cfg_v2, device)
    p5_l8, a5_l8 = _predict_v5_group(m5, hist, a_s26, a_r26_l8, s_lo, buoy_obs, buoy_first, issues, q_all, nqg, an_v2, s_cfg_v2, r_cfg_v2, device)
    p6_full, a6_full = _predict_v6_group(m6, hist, a_s26, a_r26, s_lo, buoy_obs, buoy_first, issues, q_all, na_core, an_na, s_cfg_na, r_cfg_na, device)
    p6_l8, a6_l8 = _predict_v6_group(m6, hist, a_s26, a_r26_l8, s_lo, buoy_obs, buoy_first, issues, q_all, na_core, an_na, s_cfg_na, r_cfg_na, device)

    cands = {
        "core12_v5_live": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_full)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_full) / 3.0),
        ),
        "core12_v5_live8": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_l8)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_l8) / 3.0),
        ),
        "v5_solo": (p5_full, a5_full),
        "v6_solo": (p6_full, a6_full),
        "core12_v6": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p6_full)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a6_full) / 3.0),
        ),
        "core12_v6_live8": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p6_l8)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a6_l8) / 3.0),
        ),
        "core15_v6": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_full), (1.0, p6_full)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_full + a6_full) / 4.0),
        ),
        "core15_v6_live8": (
            blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_l8), (1.0, p6_l8)]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_l8 + a6_l8) / 4.0),
        ),
    }

    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    terrain_coef = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    i700_pos = 1
    weeks = issues // 168

    batch_ua = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        win = hist.inputs(h)
        stamp = (h - hist.start - win.age) // 12
        u_obs = hist.upper[stamp[:, None] + UPPER_STEPS][..., lvl_idx, :]
        t0, td0, z0 = u_obs[..., 0], u_obs[..., 1], u_obs[..., 4]
        batch_ua.append((
            sl,
            np.isfinite(t0), np.nan_to_num(t0),
            np.isfinite(td0), np.nan_to_num(td0),
            np.isfinite(z0), np.nan_to_num(z0),
        ))

    results, per_issue = {}, {}
    for nm, (pf, pa) in cands.items():
        results[nm], per_issue[nm] = _score_candidate(
            nm, pf, pa, hist, issues, q_all, uscrn_obs, uscrn_grid,
            terrain_coef, v2a.ids, t_start, batch_ua, lvl_idx, i700_pos,
        )

    cis = {}
    for nm in ("core12_v6", "core12_v6_live8", "core15_v6", "core15_v6_live8"):
        ref_nm = "core12_v5_live8" if nm.endswith("_live8") else "core12_v5_live"
        cis[nm] = {}
        for var in ("temp_f", "dew_f", "wind_mph", "pressure_hpa", "wet_brier", "uscrn_temp_f"):
            en, nn_ = per_issue[nm][var]
            er, _ = per_issue[ref_nm][var]
            lo, hi = _bootstrap_mae_diff(en - er, nn_, weeks)
            g = float((en.sum() - er.sum()) / max(1, nn_.sum()))
            cis[nm][var] = {"diff": round(g, 5), "ci95": [lo, hi]}

    def _gates(nm: str, nm_l8: str) -> dict[str, bool]:
        w, wl, r, rl = results[nm], results[nm_l8], results["core12_v5_live"], results["core12_v5_live8"]
        return {
            "pressure_better": bool(w["pressure_hpa"] <= r["pressure_hpa"]),
            "temp_better": bool(w["temp_f"] <= r["temp_f"]),
            "dew_better": bool(w["dew_f"] <= r["dew_f"]),
            "uscrn_better": bool(w["uscrn_temp_f"] <= r["uscrn_temp_f"]),
            "live8_pressure_ok": bool(wl["pressure_hpa"] <= rl["pressure_hpa"]),
            "live8_uscrn_ok": bool(wl["uscrn_temp_f"] <= rl["uscrn_temp_f"]),
            "ua_temp_better": bool(w["ua_temp_c"] <= r["ua_temp_c"]),
            "ua_dew_better": bool(w["ua_dew_c"] <= r["ua_dew_c"]),
            "no_regress_wind": bool(w["wind_mph"] <= r["wind_mph"] + 0.003),
            "no_regress_wet": bool(w["wet_brier"] <= r["wet_brier"] + 0.0005),
        }

    report = {
        "approved": any(all(g.values()) for g in (_gates("core12_v6", "core12_v6_live8"), _gates("core15_v6", "core15_v6_live8"))),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "starts": int(len(issues)),
        "eval_leads": [int(x) for x in EVAL_LEADS],
        "results": results,
        "cis_vs_core12_v5": cis,
        "gate_checks_core12_v6": _gates("core12_v6", "core12_v6_live8"),
        "gate_checks_core15_v6": _gates("core15_v6", "core15_v6_live8"),
        "blend": {"weights_by_band": CORE9_V3_BLEND, "anchor_weight": round(w_a_c9, 6)},
        "live8_arctic_raobs": list(LIVE_ARCTIC_RAOBS),
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
    LOG.info("PLAINSNET-V6 TEST 2026 APPROVED=%s", report["approved"])
    LOG.info("Results: %s", json.dumps(results, indent=2))
    LOG.info("CIs vs core12_v5: %s", json.dumps(cis, indent=2))
    LOG.info("Gates core12_v6: %s", report["gate_checks_core12_v6"])
    LOG.info("Gates core15_v6: %s", report["gate_checks_core15_v6"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "train", "verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--na-ckpt", type=Path, default=NA_V1_ROOT / "best_ema.pt")
    p.add_argument("--v5-dir", type=Path, default=V5_ROOT)
    p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--queries", type=int, default=80)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke(args.out, args.na_ckpt)
        return
    if args.stage in ("train", "all"):
        cmd_train(args.out, args.na_ckpt, args.members, args.steps, args.batch_size, args.queries)
    if args.stage in ("verify", "all"):
        cmd_verify(args.out, args.v5_dir)


if __name__ == "__main__":
    main()
