"""Train, select on 2025 dev, and strictly verify 100% obs-only PlainsNet-v9 (`core24_v9` / `r35`).

Conditioned on frozen 47-channel `NeuralAtmos-v3 (21 km) + NeuralAtmos-v4-Nest (10.5 km)` knots:
  - 30 outer `NeuralAtmos-v3` channels (38 ocean buoys, GOES, F00 NEXRAD, ATMS, dual-rate 1h/3h)
  - 17 nested `10.5 km` mesoscale residual channels (`delta_16` + `nest_wet_logit - outer_wet_logit`)

Strict chronology:
  - Train: 2014-01-05 to 2025-01-01 (all 24 diurnal hours via causal 6h cache)
  - Dev:   2025-01-01 to 2026-01-01 (checkpoint selection only)
  - Test:  Untouched 2026 (288 exact starts, strictly vs LIVE r34a `core21_v8`,
           including rural USCRN T, upper-air T/Td/Z, 700 hPa RH>=85/90% AUC,
           live-8-RAOB ablation, and `no_nest` ablation)

Zero HRRR, GFS, ERA5, NWP, reanalysis, USCRN, or GFS-backed satellite retrievals.
Standalone module: touches 0/22 `echo_scores.DEPENDENCIES` files.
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
from .forecast import Forecaster
from .interpolation import Analysis
from .mslp_specialist import build_arctic_features, load_nqg_core
from .network import batch
from .neural_atmos_nest import NeuralAtmosNestAnalyzer, NeuralAtmosNestGrid
from .neural_qg import NeuralQGAnalyzer
from .observations import LEVELS
from .physics_priors import (
    hydrostatic_hypsometric_loss,
    load_v35_checkpoint,
    surface_consistency_loss,
)
from .plains_v5 import LIVE_ARCTIC_RAOBS, load_v5_checkpoint
from .plains_v6 import load_neural_atmos_core, load_v6_checkpoint
from .plains_v7 import load_neural_atmos_v2_core, load_v7_checkpoint
from .plains_v8 import load_neural_atmos_v3_core, load_v8_checkpoint
from .plains_v9 import (
    KNOT_LEADS_V9,
    NA_V4_NEST_CHANNELS,
    PlainsNetV9,
    V9_VERSION,
    build_na_v4_nest_inputs_from_arrays,
    load_neural_atmos_nest_core,
    load_v9_checkpoint,
    rollout_na_v4_nest_knots,
    save_v9_checkpoint,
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
from .train_mslp_v2 import _extract_arctic_windows
from .train_neural_atmos_v2 import _load_goes_years
from .train_neural_atmos_v3 import _load_atms_years, _load_f00_refl_years
from .train_plains_v34 import _blend_multi, _short_lead_sample
from .train_plains_v5 import (
    CORE9_V3_BLEND,
    HYPSO_W,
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
from .train_plains_v6 import _build_na_analyzer, _predict_v6_group, _score_candidate
from .train_plains_v7 import _build_na_v2_analyzer, _predict_v7_group, _slice_goes_u8
from .train_plains_v8 import (
    ATMS_DIR,
    GOES_DIR,
    NA_V3_ROOT,
    REFL_DIR,
    V5_ROOT,
    V6_ROOT,
    V7_ROOT,
    _buoy_coords_38,
    _load_buoy_range_38,
    _predict_v8_group,
    _slice_obs_for_na_v3,
    _slice_sensor_u8,
)
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import components, event6, gauge_targets, parse_date, temperature_normals
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "v9_plains_arctic_na4nest"
NEST_ROOT_PRIMARY = ROOT / "training" / "wave3_nest_20261231"
NEST_ROOT_FALLBACK = ROOT / "training" / "mac-approved" / "neural-atmos-v4-nest-20261231"
V8_ROOT = ROOT / "training" / "v8_plains_arctic_na3"

MEMBER_SPECS_V9 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 99101, "lr": 9.0e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 99202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 99303, "lr": 8.0e-4},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _default_nest_ckpt() -> Path:
    p1 = NEST_ROOT_PRIMARY / "best_ema.pt"
    if p1.is_file():
        return p1
    return NEST_ROOT_FALLBACK / "best_ema.pt"


def _prep_assets(out_dir: Path, na3_ckpt: Path, nest_ckpt: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (MSLP_V1_ROOT / "mslp_normals.npy", out_dir / "mslp_normals.npy"),
        (MSLP_V1_ROOT / "alt_cal.npz", out_dir / "alt_cal.npz"),
        (na3_ckpt, out_dir / "neural_atmos_v3.pt"),
        (nest_ckpt, out_dir / "neural_atmos_v4_nest.pt"),
    ]
    for src, dst in copies:
        if not dst.is_file():
            if not src.is_file():
                raise FileNotFoundError(f"Missing required asset: {src}")
            shutil.copyfile(src, dst)


def _build_nest_analyzer(
    coords: np.ndarray,
    buoy_coords_38: np.ndarray,
    nest_grid: NeuralAtmosNestGrid,
    outer_grid,
) -> NeuralAtmosNestAnalyzer:
    topo = ROOT / "topography.tif"
    return NeuralAtmosNestAnalyzer(
        coords[:, :2],
        buoy_lonlat=buoy_coords_38[:, :2],
        grid=nest_grid,
        outer_grid=outer_grid,
        topo_path=topo if topo.is_file() else None,
    )


def _update_ema(ema: PlainsNetV9, model: PlainsNetV9, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


@torch.inference_mode()
def _precompute_na4_knots(
    na3_core,
    nest_core,
    outer_an,
    nest_an: NeuralAtmosNestAnalyzer,
    s_cfg_q_out: dict[str, torch.Tensor],
    r_cfg_out: dict[str, torch.Tensor],
    s_cfg_q_nest: dict[str, torch.Tensor],
    r_cfg_nest: dict[str, torch.Tensor],
    s_in_mask: np.ndarray,
    r_in_mask: np.ndarray,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs_38: np.ndarray,
    buoy_first: int,
    goes_tbl: dict[int, np.ndarray],
    refl_tbl: dict[int, np.ndarray],
    atms_tbl: dict[int, np.ndarray],
    cache_issues: np.ndarray,
    q_all: np.ndarray,
    n_r: int,
    device: torch.device,
    cache_dir: Path,
    *,
    short_1h_until: int = 18,
    chunk: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute or reuse cached 47-ch `NeuralAtmos-v3 + Nest` K=23 float16 knots."""
    sm_path = cache_dir / "na4_surf_knots_f16.npy"
    rm_path = cache_dir / "na4_raob_knots_f16.npy"
    n_cyc = len(cache_issues)
    k_len = len(KNOT_LEADS_V9)
    n_q = len(q_all)
    if sm_path.is_file() and rm_path.is_file():
        sm_m = np.load(sm_path, mmap_mode="r")
        rm_m = np.load(rm_path, mmap_mode="r")
        if sm_m.shape == (n_cyc, k_len, n_q, NA_V4_NEST_CHANNELS) and rm_m.shape == (n_cyc, k_len, n_r, NA_V4_NEST_CHANNELS):
            LOG.info("Reusing cached 47-ch na4 knots at %s (%s, %s)", cache_dir, sm_m.shape, rm_m.shape)
            return sm_m, rm_m

    est_gb = (n_cyc * k_len * (n_q + n_r) * NA_V4_NEST_CHANNELS * 2) / 1e9
    LOG.info(
        "Precomputing %d frozen NeuralAtmos-v3+Nest K=%d 47-ch knots (chunk=%d, est %.2f GB float16)...",
        n_cyc, k_len, chunk, est_gb,
    )
    sm = np.lib.format.open_memmap(sm_path, mode="w+", dtype=np.float16, shape=(n_cyc, k_len, n_q, NA_V4_NEST_CHANNELS))
    rm = np.lib.format.open_memmap(rm_path, mode="w+", dtype=np.float16, shape=(n_cyc, k_len, n_r, NA_V4_NEST_CHANNELS))
    ny, nx = outer_an.grid.ny, outer_an.grid.nx
    t0 = time.monotonic()
    g_hits = r_hits = a_hits = 0
    for i in range(0, n_cyc, chunk):
        j = min(n_cyc, i + chunk)
        hb = cache_issues[i:j]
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
        s0_o, ctx_o, d0_n, ctx_n = build_na_v4_nest_inputs_from_arrays(
            outer_an, nest_an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw
        )
        ih_t = torch.from_numpy(hb.astype(np.int64)).to(device)
        sk, rk = rollout_na_v4_nest_knots(
            na3_core, nest_core,
            s_cfg_q_out, r_cfg_out, s_cfg_q_nest, r_cfg_nest,
            s_in_mask, r_in_mask,
            s0_o, ctx_o, d0_n, ctx_n, ih_t, KNOT_LEADS_V9,
            short_1h_until=short_1h_until,
        )
        sm[i:j] = sk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        rm[i:j] = rk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        if i == 0 or (i // chunk + 1) % 150 == 0 or j == n_cyc:
            dt = time.monotonic() - t0
            LOG.info("  na4-knots %d/%d (goes=%d refl=%d atms=%d, %.1fs, %.3fs/cyc)", j, n_cyc, g_hits, r_hits, a_hits, dt, dt / max(1, j))
    sm.flush()
    rm.flush()
    LOG.info("Done precomputing 47-ch na4 knots (goes=%d refl=%d atms=%d / %d) in %.1fs", g_hits, r_hits, a_hits, n_cyc, time.monotonic() - t0)
    return np.load(sm_path, mmap_mode="r"), np.load(rm_path, mmap_mode="r")


def _validate_v9(
    model: PlainsNetV9,
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs_20: np.ndarray,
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
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs_20, buoy_first, h)).to(device)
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
            loss = components(
                f, torch.from_numpy(truth_np).to(device), a,
                torch.from_numpy(prof_np).to(device),
                torch.from_numpy(w6_np).to(device), bat.leads,
            ).sum()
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


def cmd_smoke(out_dir: Path, na3_ckpt: Path, nest_ckpt: Path, goes_dir: Path, refl_dir: Path, atms_dir: Path) -> None:
    from .training import build

    out_dir.mkdir(parents=True, exist_ok=True)
    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords_38 = _buoy_coords_38()

    na3_core, na3_meta = load_neural_atmos_v3_core(na3_ckpt, device=device)
    nest_core, _ = load_neural_atmos_nest_core(nest_ckpt, device=device, outer_grid=na3_core.grid)
    outer_an = _build_na_v2_analyzer(coords, radios, as_coords, ar_coords, b_coords_38, na3_core.grid)
    nest_an = _build_nest_analyzer(coords, b_coords_38, nest_core.grid, na3_core.grid)

    s_cfg_q_out = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_out = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(radios[:, :2]).items()}
    s_cfg_q_nest = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_nest = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(radios[:, :2]).items()}
    s_in_mask = nest_an.interior_mask(coords[q_all, :2])
    r_in_mask = nest_an.interior_mask(radios[:, :2])

    s_lo = parse_date("2024-12-20")
    e_hi = parse_date("2025-01-05")
    hist = History(s_lo, training_surface(s_lo, e_hi - 1), upper_history(s_lo, e_hi - 1))
    a_surf, a_raob, _ = arctic.history(s_lo, e_hi)
    b38, b20, b_first = _load_buoy_range_38(2024, 2025)
    goes_tbl = _load_goes_years(2024, 2025, goes_dir, half_res=False)
    refl_tbl = _load_f00_refl_years(2024, 2025, refl_dir, half_res=False)
    atms_tbl = _load_atms_years(2024, 2025, atms_dir, half_res=False)

    issues = np.array([parse_date("2024-12-28"), parse_date("2024-12-29")], dtype=np.int64)
    kw = _slice_obs_for_na_v3(hist, a_surf, a_raob, s_lo, b38, b_first, issues, q_all)
    goes_u8 = _slice_goes_u8(goes_tbl, issues, outer_an.grid.ny, outer_an.grid.nx, use_goes=True)
    refl_u8 = _slice_sensor_u8(refl_tbl, issues, 2, outer_an.grid.ny, outer_an.grid.nx, enabled=True)
    atms_u8 = _slice_sensor_u8(atms_tbl, issues, 6, outer_an.grid.ny, outer_an.grid.nx, enabled=True)

    t0 = time.monotonic()
    s0_o, ctx_o, d0_n, ctx_n = build_na_v4_nest_inputs_from_arrays(
        outer_an, nest_an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw
    )
    sk, rk = rollout_na_v4_nest_knots(
        na3_core, nest_core,
        s_cfg_q_out, r_cfg_out, s_cfg_q_nest, r_cfg_nest,
        s_in_mask, r_in_mask,
        s0_o, ctx_o, d0_n, ctx_n, torch.from_numpy(issues).to(device),
        short_1h_until=int(na3_meta["short_1h_until"]),
    )
    assert torch.isfinite(sk).all() and torch.isfinite(rk).all()
    assert sk.shape[-1] == NA_V4_NEST_CHANNELS and rk.shape[-1] == NA_V4_NEST_CHANNELS
    if (~s_in_mask).any():
        assert float(sk[:, :, ~s_in_mask, 30:].abs().max().item()) == 0.0
    dt_roll = time.monotonic() - t0

    normals = temperature_normals(hist.surface, s_lo, coords)
    mslp_normals = np.load(MSLP_V1_ROOT / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
    with np.load(MSLP_V1_ROOT / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
    base = build(normals, depth=3, dropout=0.1, upstream=True, adaptive=True, evolve=True)
    model = PlainsNetV9(base, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords).to(device)
    v32._init_nonzero_buoy_heads(model.phys_net.graft)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, s_lo, issues)
    as_x, ar_x = build_arctic_features(as_w, ar_w)
    bseq = torch.from_numpy(extract_buoy_windows(b20, b_first, issues)).to(device)
    bat = _to_device(batch(hist.inputs(issues), EVAL_LEADS), device)
    qt = torch.from_numpy(q_all[:64]).to(device)
    as_t, ar_t = torch.from_numpy(as_x).to(device), torch.from_numpy(ar_x).to(device)

    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        f, a = model(bat, bseq, qt, sk[:, :, :64], rk, arctic_surf_x=as_t, arctic_raob_x=ar_t)
        loss = f.mean() + a.mean()
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
        opt.step()

    ckpt = out_dir / "smoke_v9.pt"
    save_v9_checkpoint(model, ckpt, {"depth": 3, "dropout": 0.1, "upstream": True, "adaptive": True, "evolve": True})
    loaded, _ = load_v9_checkpoint(ckpt, normals, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)
    with torch.inference_mode():
        f2, _ = loaded(bat, bseq, qt, sk[:, :, :64], rk, arctic_surf_x=as_t, arctic_raob_x=ar_t)
        f1, _ = model.eval()(bat, bseq, qt, sk[:, :, :64], rk, arctic_surf_x=as_t, arctic_raob_x=ar_t)
    assert torch.allclose(f1, f2, atol=1e-4)
    LOG.info(
        "PlainsNet-v9 SMOKE OK: device=%s rollout=%.2fs/2cyc (%.2fs/cyc) sk=%s rk=%s f=%s gnorm=%.3f",
        device, dt_roll, dt_roll / 2.0, tuple(sk.shape), tuple(rk.shape), tuple(f.shape), gnorm,
    )


def cmd_precompute_and_train(
    out_dir: Path,
    na3_ckpt: Path,
    nest_ckpt: Path,
    goes_dir: Path,
    refl_dir: Path,
    atms_dir: Path,
    members: list[int],
    steps: int,
    eval_every: int,
    batch_size: int,
    queries: int,
    chunk: int,
    precompute_only: bool = False,
) -> None:
    from .training import build

    _prep_assets(out_dir, na3_ckpt, nest_ckpt)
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
    b_coords_38 = _buoy_coords_38()

    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False).astype(np.float32)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    na3_core, na3_meta = load_neural_atmos_v3_core(out_dir / "neural_atmos_v3.pt", device=device)
    nest_core, nest_meta = load_neural_atmos_nest_core(out_dir / "neural_atmos_v4_nest.pt", device=device, outer_grid=na3_core.grid)
    short_1h = int(na3_meta["short_1h_until"])
    outer_an = _build_na_v2_analyzer(coords, radios, as_coords, ar_coords, b_coords_38, na3_core.grid)
    nest_an = _build_nest_analyzer(coords, b_coords_38, nest_core.grid, na3_core.grid)
    s_cfg_q_out = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_out = {k: torch.from_numpy(v).to(device) for k, v in outer_an.make_extra_sample(radios[:, :2]).items()}
    s_cfg_q_nest = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_nest = {k: torch.from_numpy(v).to(device) for k, v in nest_an.make_extra_sample(radios[:, :2]).items()}
    s_in_mask = nest_an.interior_mask(coords[q_all, :2])
    r_in_mask = nest_an.interior_mask(radios[:, :2])

    start_h = parse_date("2014-01-05")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    s_lo = start_h - 72
    hist = History(s_lo, training_surface(s_lo, end_h - 1), upper_history(s_lo, end_h - 1))
    a_surf, a_raob, _ = arctic.history(s_lo, end_h)
    b38, b20, b_first = _load_buoy_range_38(2014, 2025)
    goes_tbl = _load_goes_years(2019, 2026, goes_dir, half_res=False)
    refl_tbl = _load_f00_refl_years(2020, 2026, refl_dir, half_res=False)
    atms_tbl = _load_atms_years(2023, 2026, atms_dir, half_res=False)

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
    surf_knots, raob_knots = _precompute_na4_knots(
        na3_core, nest_core, outer_an, nest_an,
        s_cfg_q_out, r_cfg_out, s_cfg_q_nest, r_cfg_nest,
        s_in_mask, r_in_mask,
        hist, a_surf, a_raob, s_lo, b38, b_first,
        goes_tbl, refl_tbl, atms_tbl,
        cache_issues, q_all, len(radios), device, out_dir,
        short_1h_until=short_1h, chunk=chunk,
    )
    del na3_core, nest_core, outer_an, nest_an, goes_tbl, refl_tbl, atms_tbl, b38
    if device.type == "mps":
        torch.mps.empty_cache()
    if precompute_only:
        return

    log_path = out_dir / "scores.jsonl"
    for spec in MEMBER_SPECS_V9:
        mid = int(spec["member"])
        if mid not in members:
            continue
        ckpt = out_dir / f"member-{mid}.pt"
        if ckpt.is_file():
            LOG.info("Skipping existing v9 member-%d (%s)", mid, ckpt)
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
        model = PlainsNetV9(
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
        LOG.info("PlainsNet-v9 m%d init (params=%d, device=%s, nest_step=%s)", mid, n_params, device, nest_meta.get("step"))

        best_loss, best_step, best_tag = float("inf"), 0, "raw"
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
            bseq = torch.from_numpy(extract_buoy_windows(b20, b_first, h)).to(device)
            bat = _to_device(batch(win, leads), device)
            qt = torch.from_numpy(q).to(device)
            truth_np, prof_np = hist.labels(h, leads, q)
            w6_np = event6(hist, h, leads, q)

            endpoint = h[:, None] + leads - start_h
            keep = qualified[endpoint[..., None], q]
            truth_np[..., 8][~keep] = np.nan
            prev_idx = np.maximum(0, endpoint - 5)
            w6_np[~keep | ~qualified[prev_idx[..., None], q] | (endpoint < 5)[..., None]] = np.nan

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
            base_loss = components(
                f, torch.from_numpy(truth_np).to(device), a,
                torch.from_numpy(prof_np).to(device),
                torch.from_numpy(w6_np).to(device), bat.leads,
            ).sum()
            loss = (
                base_loss
                + HYPSO_W * hydrostatic_hypsometric_loss(a)
                + SURF_CONS_W * surface_consistency_loss(f)
                + MSLP_BONUS_W * _mslp_bonus_loss(f, torch.from_numpy(truth_np).to(device), bat.leads)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            _update_ema(ema, model, 0.9985 if step > 600 else 0.96)
            last_s = time.time() - ts

            if step == 500:
                LOG.info("V9 m%d step 500/%d elapsed=%.1fs (%.3fs/step)", mid, steps, time.time() - t0, (time.time() - t0) / 500.0)
            if step == 1 or step % eval_every == 0 or step == steps:
                v_raw = _validate_v9(model, hist, a_surf, a_raob, s_lo, b20, b_first, val_hours, q_all, surf_knots, raob_knots, cache_h0, device)
                v_ema = _validate_v9(ema, hist, a_surf, a_raob, s_lo, b20, b_first, val_hours, q_all, surf_knots, raob_knots, cache_h0, device)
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
                    "V9 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) T=%s Td=%s P=%s (%.0fs)",
                    mid, step, steps, v_raw["loss"], v_ema["loss"],
                    cand_v["loss"] if new_best else best_loss,
                    step if new_best else best_step, tag,
                    cand_v["temp_mae"], cand_v["dew_mae"], cand_v["pressure_mae"], time.time() - t0,
                )
                if new_best:
                    best_loss, best_step, best_tag = cand_v["loss"], step, tag
                    save_v9_checkpoint(cand_net, ckpt, {
                        **spec,
                        "params": n_params,
                        "bias_free": True,
                        "arctic_signature": a_meta["signature"],
                        "na3_sha": _sha(out_dir / "neural_atmos_v3.pt"),
                        "nest_sha": _sha(out_dir / "neural_atmos_v4_nest.pt"),
                        "nest_step": nest_meta.get("step"),
                        "short_1h_until": short_1h,
                        "atlantic_buoys": True,
                        "step": step,
                        "tag": tag,
                        "val_loss": best_loss,
                        "start": int(start_h),
                        "split": int(split_h),
                        "end": int(end_h),
                    })


@torch.inference_mode()
def _predict_v9_group(
    models: list[PlainsNetV9],
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs_38: np.ndarray,
    buoy_obs_20: np.ndarray,
    buoy_first: int,
    goes_tbl: dict[int, np.ndarray],
    refl_tbl: dict[int, np.ndarray],
    atms_tbl: dict[int, np.ndarray],
    issues: np.ndarray,
    q_all: np.ndarray,
    na3_core,
    nest_core,
    outer_an,
    nest_an: NeuralAtmosNestAnalyzer,
    s_cfg_q_out,
    r_cfg_out,
    s_cfg_q_nest,
    r_cfg_nest,
    s_in_mask: np.ndarray,
    r_in_mask: np.ndarray,
    device: torch.device,
    *,
    short_1h_until: int = 18,
    zero_nest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    qt = torch.from_numpy(q_all).to(device)
    surf_out, air_out = [], []
    ny, nx = outer_an.grid.ny, outer_an.grid.nx
    for i in range(0, len(issues), 8):
        sl = slice(i, min(i + 8, len(issues)))
        h = issues[sl]
        kw = _slice_obs_for_na_v3(hist, a_surf, a_raob, a_start, buoy_obs_38, buoy_first, h, q_all)
        goes_u8 = _slice_goes_u8(goes_tbl, h, ny, nx, use_goes=True)
        refl_u8 = _slice_sensor_u8(refl_tbl, h, 2, ny, nx, enabled=True)
        atms_u8 = _slice_sensor_u8(atms_tbl, h, 6, ny, nx, enabled=True)
        s0_o, ctx_o, d0_n, ctx_n = build_na_v4_nest_inputs_from_arrays(
            outer_an, nest_an, goes_u8=goes_u8, refl_u8=refl_u8, atms_u8=atms_u8, device=device, **kw
        )
        sk, rk = rollout_na_v4_nest_knots(
            na3_core, nest_core,
            s_cfg_q_out, r_cfg_out, s_cfg_q_nest, r_cfg_nest,
            s_in_mask, r_in_mask,
            s0_o, ctx_o, d0_n, ctx_n,
            torch.from_numpy(h.astype(np.int64)).to(device),
            short_1h_until=short_1h_until,
        )
        if zero_nest:
            sk = sk.clone()
            rk = rk.clone()
            sk[..., 30:] = 0.0
            rk[..., 30:] = 0.0
        as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, h)
        as_x, ar_x = build_arctic_features(as_w, ar_w)
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs_20, buoy_first, h)).to(device)
        bat = _to_device(batch(win, EVAL_LEADS), device)
        as_t, ar_t = torch.from_numpy(as_x).to(device), torch.from_numpy(ar_x).to(device)
        sf_list, af_list = [], []
        for m in models:
            sf, af = m(bat, bseq, qt, sk, rk, arctic_surf_x=as_t, arctic_raob_x=ar_t)
            sf_list.append(sf.cpu().numpy())
            af_list.append(af.cpu().numpy())
        surf_out.append(_combine_ensemble(sf_list))
        air_out.append(np.mean(af_list, axis=0).astype(np.float32))
    return np.concatenate(surf_out, axis=0), np.concatenate(air_out, axis=0)


def cmd_verify(
    out_dir: Path,
    v5_dir: Path,
    v6_dir: Path,
    v7_dir: Path,
    v8_dir: Path,
    goes_dir: Path,
    refl_dir: Path,
    atms_dir: Path,
) -> None:
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords_20 = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
    b_coords_38 = _buoy_coords_38()
    live8_mask = np.array([r["id"] in LIVE_ARCTIC_RAOBS for r in a_meta["raob"]], dtype=bool)

    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)

    na3_core, na3_meta = load_neural_atmos_v3_core(out_dir / "neural_atmos_v3.pt", device=device)
    nest_core, _ = load_neural_atmos_nest_core(out_dir / "neural_atmos_v4_nest.pt", device=device, outer_grid=na3_core.grid)
    short_1h = int(na3_meta["short_1h_until"])
    an_na3 = _build_na_v2_analyzer(coords, radios, as_coords, ar_coords, b_coords_38, na3_core.grid)
    an_nest = _build_nest_analyzer(coords, b_coords_38, nest_core.grid, na3_core.grid)
    s_cfg_na3 = {k: torch.from_numpy(v).to(device) for k, v in an_na3.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_na3 = {k: torch.from_numpy(v).to(device) for k, v in an_na3.make_extra_sample(radios[:, :2]).items()}
    s_cfg_nest = {k: torch.from_numpy(v).to(device) for k, v in an_nest.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_nest = {k: torch.from_numpy(v).to(device) for k, v in an_nest.make_extra_sample(radios[:, :2]).items()}
    s_in_mask = an_nest.interior_mask(coords[q_all, :2])
    r_in_mask = an_nest.interior_mask(radios[:, :2])

    na2_core, _ = load_neural_atmos_v2_core(v7_dir / "neural_atmos_v2.pt", device=device)
    an_na2 = _build_na_v2_analyzer(coords, radios, as_coords, ar_coords, b_coords_20, na2_core.grid)
    s_cfg_na2 = {k: torch.from_numpy(v).to(device) for k, v in an_na2.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_na2 = {k: torch.from_numpy(v).to(device) for k, v in an_na2.make_extra_sample(radios[:, :2]).items()}

    na_core, _ = load_neural_atmos_core(v6_dir / "neural_atmos_v1.pt", device=device)
    an_na = _build_na_analyzer(coords, radios, as_coords, ar_coords, b_coords_20, na_core.grid)
    s_cfg_na = {k: torch.from_numpy(v).to(device) for k, v in an_na.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_na = {k: torch.from_numpy(v).to(device) for k, v in an_na.make_extra_sample(radios[:, :2]).items()}

    nqg, _ = load_nqg_core(NQG_V2_ROOT / "best.pt", device=device)
    an_v2 = NeuralQGAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords_20[:, :2], grid=nqg.grid,
    )
    s_cfg_v2 = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg_v2 = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(radios[:, :2]).items()}

    n9 = np.load(out_dir / "normals.npy", allow_pickle=False)
    m9 = [load_v9_checkpoint(out_dir / f"member-{k}.pt", n9, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n8 = np.load(v8_dir / "normals.npy", allow_pickle=False)
    m8 = [load_v8_checkpoint(v8_dir / f"member-{k}.pt", n8, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n7 = np.load(v7_dir / "normals.npy", allow_pickle=False)
    m7 = [load_v7_checkpoint(v7_dir / f"member-{k}.pt", n7, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n6 = np.load(v6_dir / "normals.npy", allow_pickle=False)
    m6 = [load_v6_checkpoint(v6_dir / f"member-{k}.pt", n6, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n5 = np.load(v5_dir / "normals.npy", allow_pickle=False)
    m5 = [load_v5_checkpoint(v5_dir / f"member-{k}.pt", n5, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
    n34 = np.load(V34_ROOT / "normals.npy", allow_pickle=False)
    m34 = [v32.load_v32_checkpoint(V34_ROOT / f"member-{k}.pt", n34, coords, radios, device)[0] for k in (1, 2, 3)]
    n35 = np.load(V35_ROOT / "normals.npy", allow_pickle=False)
    m35 = [load_v35_checkpoint(V35_ROOT / f"member-{k}.pt", n35, coords, radios, device)[0] for k in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{k}.pt" for k in (1, 2, 3)])
    lw_c9 = _lw_from_map(CORE9_V3_BLEND)
    w_a_c9 = float(np.mean(list(CORE9_V3_BLEND.values())))

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    s_lo, e_hi = int(issues.min()) - 72, int(issues.max()) + HORIZON + 24
    hist = History.load(s_lo, e_hi)
    a_s26, a_r26, _ = arctic.history(s_lo, e_hi)
    a_r26_l8 = a_r26.copy()
    a_r26_l8[:, ~live8_mask] = np.nan
    b38_26, b20_26, b_first_26 = _load_buoy_range_38(2025, 2026)
    goes_26 = _load_goes_years(2026, 2027, goes_dir, half_res=False)
    refl_26 = _load_f00_refl_years(2026, 2027, refl_dir, half_res=False)
    atms_26 = _load_atms_years(2026, 2027, atms_dir, half_res=False)

    p_v2a = np.empty((len(issues), len(EVAL_LEADS), len(q_all), 18), dtype=np.float32)
    a_v2a_l = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        sf, af = v2a.predict(hist.inputs(issues[sl]), EVAL_LEADS)
        p_v2a[sl] = sf
        a_v2a_l.append(af)
    a_v2a = np.concatenate(a_v2a_l, axis=0)

    p34, a34 = _predict_std_group(m34, hist, b20_26, b_first_26, issues, q_all, device)
    p35, a35 = _predict_std_group(m35, hist, b20_26, b_first_26, issues, q_all, device)
    p5_full, a5_full = _predict_v5_group(m5, hist, a_s26, a_r26, s_lo, b20_26, b_first_26, issues, q_all, nqg, an_v2, s_cfg_v2, r_cfg_v2, device)
    p5_l8, a5_l8 = _predict_v5_group(m5, hist, a_s26, a_r26_l8, s_lo, b20_26, b_first_26, issues, q_all, nqg, an_v2, s_cfg_v2, r_cfg_v2, device)
    p6_full, a6_full = _predict_v6_group(m6, hist, a_s26, a_r26, s_lo, b20_26, b_first_26, issues, q_all, na_core, an_na, s_cfg_na, r_cfg_na, device)
    p6_l8, a6_l8 = _predict_v6_group(m6, hist, a_s26, a_r26_l8, s_lo, b20_26, b_first_26, issues, q_all, na_core, an_na, s_cfg_na, r_cfg_na, device)
    p7_full, a7_full = _predict_v7_group(m7, hist, a_s26, a_r26, s_lo, b20_26, b_first_26, goes_26, issues, q_all, na2_core, an_na2, s_cfg_na2, r_cfg_na2, device, use_goes=True)
    p7_l8, a7_l8 = _predict_v7_group(m7, hist, a_s26, a_r26_l8, s_lo, b20_26, b_first_26, goes_26, issues, q_all, na2_core, an_na2, s_cfg_na2, r_cfg_na2, device, use_goes=True)
    p8_full, a8_full = _predict_v8_group(m8, hist, a_s26, a_r26, s_lo, b38_26, b20_26, b_first_26, goes_26, refl_26, atms_26, issues, q_all, na3_core, an_na3, s_cfg_na3, r_cfg_na3, device, short_1h_until=short_1h)
    p8_l8, a8_l8 = _predict_v8_group(m8, hist, a_s26, a_r26_l8, s_lo, b38_26, b20_26, b_first_26, goes_26, refl_26, atms_26, issues, q_all, na3_core, an_na3, s_cfg_na3, r_cfg_na3, device, short_1h_until=short_1h)

    p9_full, a9_full = _predict_v9_group(
        m9, hist, a_s26, a_r26, s_lo, b38_26, b20_26, b_first_26, goes_26, refl_26, atms_26,
        issues, q_all, na3_core, nest_core, an_na3, an_nest,
        s_cfg_na3, r_cfg_na3, s_cfg_nest, r_cfg_nest, s_in_mask, r_in_mask, device, short_1h_until=short_1h,
    )
    p9_l8, a9_l8 = _predict_v9_group(
        m9, hist, a_s26, a_r26_l8, s_lo, b38_26, b20_26, b_first_26, goes_26, refl_26, atms_26,
        issues, q_all, na3_core, nest_core, an_na3, an_nest,
        s_cfg_na3, r_cfg_na3, s_cfg_nest, r_cfg_nest, s_in_mask, r_in_mask, device, short_1h_until=short_1h,
    )
    p9_nonest, a9_nonest = _predict_v9_group(
        m9, hist, a_s26, a_r26, s_lo, b38_26, b20_26, b_first_26, goes_26, refl_26, atms_26,
        issues, q_all, na3_core, nest_core, an_na3, an_nest,
        s_cfg_na3, r_cfg_na3, s_cfg_nest, r_cfg_nest, s_in_mask, r_in_mask, device, short_1h_until=short_1h, zero_nest=True,
    )

    def _ens(ps: list[np.ndarray], air_l: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return (
            blend_core_series(p_v2a, _blend_multi([(1.0, x) for x in ps]), lw_c9),
            (1.0 - w_a_c9) * a_v2a + w_a_c9 * (sum(air_l) / float(len(air_l))),
        )

    cands = {
        "core21_v8_live": _ens([p34, p35, p5_full, p6_full, p7_full, p8_full], [a34, a35, a5_full, a6_full, a7_full, a8_full]),
        "core21_v8_live8": _ens([p34, p35, p5_l8, p6_l8, p7_l8, p8_l8], [a34, a35, a5_l8, a6_l8, a7_l8, a8_l8]),
        "v8_solo": (p8_full, a8_full),
        "v9_solo": (p9_full, a9_full),
        "v9_solo_no_nest": (p9_nonest, a9_nonest),
        "core24_v9": _ens([p34, p35, p5_full, p6_full, p7_full, p8_full, p9_full], [a34, a35, a5_full, a6_full, a7_full, a8_full, a9_full]),
        "core24_v9_live8": _ens([p34, p35, p5_l8, p6_l8, p7_l8, p8_l8, p9_l8], [a34, a35, a5_l8, a6_l8, a7_l8, a8_l8, a9_l8]),
        "core24_v9_no_nest": _ens([p34, p35, p5_full, p6_full, p7_full, p8_full, p9_nonest], [a34, a35, a5_full, a6_full, a7_full, a8_full, a9_nonest]),
        "core21_v9_replace": _ens([p34, p35, p6_full, p7_full, p8_full, p9_full], [a34, a35, a6_full, a7_full, a8_full, a9_full]),
        "core21_v9_replace_live8": _ens([p34, p35, p6_l8, p7_l8, p8_l8, p9_l8], [a34, a35, a6_l8, a7_l8, a8_l8, a9_l8]),
    }

    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    terrain_coef = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    weeks = issues // 168

    batch_ua = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        win = hist.inputs(h)
        stamp = (h - hist.start - win.age) // 12
        u_obs = hist.upper[stamp[:, None] + UPPER_STEPS][..., lvl_idx, :]
        t0, td0, z0 = u_obs[..., 0], u_obs[..., 1], u_obs[..., 4]
        batch_ua.append((sl, np.isfinite(t0), np.nan_to_num(t0), np.isfinite(td0), np.nan_to_num(td0), np.isfinite(z0), np.nan_to_num(z0)))

    results, per_issue = {}, {}
    for nm, (pf, pa) in cands.items():
        results[nm], per_issue[nm] = _score_candidate(
            nm, pf, pa, hist, issues, q_all, uscrn_obs, uscrn_grid,
            terrain_coef, v2a.ids, t_start, batch_ua, lvl_idx, 1,
        )

    cis = {}
    for nm in ("core24_v9", "core24_v9_live8", "core24_v9_no_nest", "core21_v9_replace", "core21_v9_replace_live8"):
        ref_nm = "core21_v8_live8" if nm.endswith("_live8") else "core21_v8_live"
        cis[nm] = {}
        for var in ("temp_f", "dew_f", "wind_mph", "pressure_hpa", "wet_brier", "uscrn_temp_f"):
            en, nn_ = per_issue[nm][var]
            er, _ = per_issue[ref_nm][var]
            lo, hi = _bootstrap_mae_diff(en - er, nn_, weeks)
            g = float((en.sum() - er.sum()) / max(1, nn_.sum()))
            cis[nm][var] = {"diff": round(g, 5), "ci95": [lo, hi]}

    def _gates(nm: str, nm_l8: str) -> dict[str, bool]:
        w, wl, r, rl = results[nm], results[nm_l8], results["core21_v8_live"], results["core21_v8_live8"]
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

    gate_map = {
        "core24_v9": _gates("core24_v9", "core24_v9_live8"),
        "core21_v9_replace": _gates("core21_v9_replace", "core21_v9_replace_live8"),
    }
    report = {
        "approved": any(all(g.values()) for g in gate_map.values()),
        "beats_core21_v8": all(gate_map["core24_v9"].values()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "starts": int(len(issues)),
        "eval_leads": [int(x) for x in EVAL_LEADS],
        "results": results,
        "cis_vs_core21_v8": cis,
        "gate_checks": gate_map,
        "blend": {"weights_by_band": CORE9_V3_BLEND, "anchor_weight": round(w_a_c9, 6)},
        "live8_arctic_raobs": list(LIVE_ARCTIC_RAOBS),
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
    LOG.info("PLAINSNET-V9 TEST 2026 APPROVED=%s BEATS_CORE21_V8=%s", report["approved"], report["beats_core21_v8"])
    LOG.info("Results: %s", json.dumps(results, indent=2))
    LOG.info("CIs vs core21_v8: %s", json.dumps(cis, indent=2))
    LOG.info("Gate checks: %s", json.dumps(gate_map, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("smoke", "precompute", "train", "verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--na3-ckpt", type=Path, default=NA_V3_ROOT / "best_ema.pt")
    p.add_argument("--nest-ckpt", type=Path, default=_default_nest_ckpt())
    p.add_argument("--v5-dir", type=Path, default=V5_ROOT)
    p.add_argument("--v6-dir", type=Path, default=V6_ROOT)
    p.add_argument("--v7-dir", type=Path, default=V7_ROOT)
    p.add_argument("--v8-dir", type=Path, default=V8_ROOT)
    p.add_argument("--goes-dir", type=Path, default=GOES_DIR)
    p.add_argument("--refl-dir", type=Path, default=REFL_DIR)
    p.add_argument("--atms-dir", type=Path, default=ATMS_DIR)
    p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--queries", type=int, default=80)
    p.add_argument("--chunk", type=int, default=8)
    args = p.parse_args()
    if args.stage == "smoke":
        cmd_smoke(args.out, args.na3_ckpt, args.nest_ckpt, args.goes_dir, args.refl_dir, args.atms_dir)
        return
    if args.stage in ("precompute", "train", "all"):
        cmd_precompute_and_train(
            args.out, args.na3_ckpt, args.nest_ckpt, args.goes_dir, args.refl_dir, args.atms_dir,
            args.members, args.steps, args.eval_every, args.batch_size, args.queries, args.chunk,
            precompute_only=(args.stage == "precompute"),
        )
    if args.stage in ("verify", "all"):
        cmd_verify(args.out, args.v5_dir, args.v6_dir, args.v7_dir, args.v8_dir, args.goes_dir, args.refl_dir, args.atms_dir)


if __name__ == "__main__":
    main()
