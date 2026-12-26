"""Train, select, and strictly verify end-to-end 100% obs-only PlainsNet-v5.

Bakes all four verified obs-only upgrades into a fresh 11-year (2014-2024)
`PhysicsPlainsNet` backbone:
  - Altimeter-enriched input pressure (64.1% -> 95.1% US coverage)
  - Seasonal+diurnal station MSLP normal anchor (replaces flat 1015 hPa)
  - ArcticUpstreamV5Adapter (105 AK/YT/NT/NU/QC surface + 25 Arctic RAOBs,
    raob_drop=0.45 / full_drop=0.10 calibrated for live BUFR+IEM feeds)
  - Frozen NeuralQGCore-v2 (112x72 Arctic+Pacific, 2.8078 hPa MSLP / 34.86 m Z500)

Strict chronology:
  - Train:   2014-01-05 to 2025-01-01 (all 24 diurnal hours via causal 6h cache)
  - Dev:     2025-01-01 to 2026-01-01 (checkpoint selection & ensemble blend freeze)
  - Test:    Untouched 2026 (288 exact starts, US ASOS + 128 rural USCRN + RAOBs)
             PLUS mandatory live-8-RAOB availability ablation!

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
from .neural_qg import NeuralQGAnalyzer, sample_sites
from .observations import LEVELS
from .physics_priors import (
    V35_VERSION,
    hydrostatic_hypsometric_loss,
    load_v35_checkpoint,
    surface_consistency_loss,
)
from .plains_v5 import (
    KNOT_LEADS_V5,
    LIVE_ARCTIC_RAOBS,
    PlainsNetV5,
    V5_VERSION,
    load_v5_checkpoint,
    save_v5_checkpoint,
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
from .train_mslp_v2 import _extract_arctic_windows, _precompute_nqg_v2_cache
from .train_plains_v34 import _blend_multi, _short_lead_sample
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
OUT_ROOT = ROOT / "training" / "v5_plains_arctic_nqg"
MSLP_V1_ROOT = ROOT / "training" / "mslp_20261226" / "mslp_v1"
NQG_V2_ROOT = ROOT / "training" / "mslp_20261226" / "neural_qg_v2"
V34_ROOT = ROOT / "training" / "priority_20261225" / "v34_plains_short_bf"
V35_ROOT = ROOT / "training" / "physics_20261226" / "v35_plains_phys_bf"

CORE9_V3_BLEND = {
    "1-3": 0.0,
    "4-12": 0.60,
    "13-24": 0.75,
    "25-36": 0.75,
    "37-48": 0.67,
    "49-60": 0.67,
}
LEAD_BANDS = (
    ("1-3", (1, 3)),
    ("4-12", (4, 12)),
    ("13-24", (13, 24)),
    ("25-36", (25, 36)),
    ("37-48", (37, 48)),
    ("49-60", (49, 60)),
)
HYPSO_W = 0.04
SURF_CONS_W = 0.025
MSLP_BONUS_W = 0.50

MEMBER_SPECS_V5 = (
    {"member": 1, "depth": 4, "dropout": 0.090, "upstream": True, "adaptive": True, "evolve": True, "seed": 55101, "lr": 9.0e-4},
    {"member": 2, "depth": 3, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 55202, "lr": 8.0e-4},
    {"member": 3, "depth": 4, "dropout": 0.100, "upstream": True, "adaptive": True, "evolve": True, "seed": 55303, "lr": 8.0e-4},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _lw_from_map(w_map: dict[str, float]) -> np.ndarray:
    lw = np.zeros(len(EVAL_LEADS), dtype=np.float32)
    for bname, (lo, hi) in LEAD_BANDS:
        lw[(EVAL_LEADS >= lo) & (EVAL_LEADS <= hi)] = float(w_map[bname])
    return lw


def _prep_assets(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    copies = [
        (MSLP_V1_ROOT / "mslp_normals.npy", out_dir / "mslp_normals.npy"),
        (MSLP_V1_ROOT / "alt_cal.npz", out_dir / "alt_cal.npz"),
        (NQG_V2_ROOT / "best.pt", out_dir / "nqg_v2.pt"),
    ]
    for src, dst in copies:
        if not dst.is_file():
            if not src.is_file():
                raise FileNotFoundError(f"Missing required asset: {src}")
            shutil.copyfile(src, dst)


@torch.inference_mode()
def _rollout_v5_knots(
    nqg,
    s_cfg_q: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    s0_f16: np.ndarray,
    ctx_f16: np.ndarray,
    cache_hours: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    s0 = torch.from_numpy(s0_f16.astype(np.float32)).to(device)
    ctx = torch.from_numpy(ctx_f16.astype(np.float32)).to(device)
    ih = torch.from_numpy(cache_hours.astype(np.int64)).to(device)
    traj = nqg(s0, ctx, ih, KNOT_LEADS_V5)  # (B, 23, 8, NY, NX)
    sk = sample_sites(traj, s_cfg_q).permute(0, 1, 3, 2).contiguous()  # (B, 23, N_q, 8)
    rk = sample_sites(traj, r_cfg).permute(0, 1, 3, 2).contiguous()    # (B, 23, N_r, 8)
    return sk, rk


def _mslp_bonus_loss(f: torch.Tensor, truth: torch.Tensor, leads: torch.Tensor) -> torch.Tensor:
    err_p = f[..., 6] - truth[..., 6].nan_to_num()
    valid_p = torch.isfinite(truth[..., 6])
    h_f = leads.float()
    unc = torch.sqrt(0.06 + h_f / (h_f + 10.0)).unsqueeze(-1)
    norm_p = (err_p / 6.0) / (0.25 + unc)
    return ((torch.sqrt(1.0 + norm_p.square()) - 1.0) * valid_p).sum() / valid_p.sum().clamp_min(1)


@torch.inference_mode()
def _ensure_knot_memmaps(
    out_dir: Path,
    nqg,
    an_v2: NeuralQGAnalyzer,
    s_cfg_q: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    s_lo: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    cache_issues: np.ndarray,
    n_q: int,
    n_r: int,
    device: torch.device,
    chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute frozen NeuralQGCore-v2 K=23 station knots ONCE into float16 .npy memmaps."""
    s_path = out_dir / "nqg_v2_surf_knots.npy"
    r_path = out_dir / "nqg_v2_raob_knots.npy"
    n_cyc = len(cache_issues)
    k_len = len(KNOT_LEADS_V5)
    if s_path.is_file() and r_path.is_file():
        sm = np.load(s_path, mmap_mode="r")
        rm = np.load(r_path, mmap_mode="r")
        if sm.shape == (n_cyc, k_len, n_q, 8) and rm.shape == (n_cyc, k_len, n_r, 8):
            LOG.info("Reusing existing knot memmaps: %s (%.2f GB)", s_path.name, sm.nbytes / 1e9)
            return sm, rm

    s_tmp = out_dir / "nqg_v2_surf_knots.tmp.npy"
    r_tmp = out_dir / "nqg_v2_raob_knots.tmp.npy"
    sm = np.lib.format.open_memmap(s_tmp, mode="w+", dtype=np.float16, shape=(n_cyc, k_len, n_q, 8))
    rm = np.lib.format.open_memmap(r_tmp, mode="w+", dtype=np.float16, shape=(n_cyc, k_len, n_r, 8))
    t0 = time.monotonic()
    LOG.info("Precomputing %d frozen NeuralQGCore-v2 K=%d station-knot cycles (bs=%d)...", n_cyc, k_len, chunk)
    for i in range(0, n_cyc, chunk):
        j = min(n_cyc, i + chunk)
        hb = cache_issues[i:j]
        s0_c, ctx_c = _precompute_nqg_v2_cache(
            an_v2, hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, hb, chunk=len(hb)
        )
        sk, rk = _rollout_v5_knots(nqg, s_cfg_q, r_cfg, s0_c, ctx_c, hb, device)
        sm[i:j] = sk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        rm[i:j] = rk.clamp(-500.0, 500.0).cpu().numpy().astype(np.float16)
        if i == 0 or (i // chunk + 1) % 50 == 0 or j == n_cyc:
            LOG.info("  knots %d/%d (%.1fs)", j, n_cyc, time.monotonic() - t0)
    sm.flush()
    rm.flush()
    del sm, rm
    s_tmp.replace(s_path)
    r_tmp.replace(r_path)
    LOG.info("Saved knot memmaps in %.1fs (%.2f GB + %.2f GB)",
             time.monotonic() - t0, s_path.stat().st_size / 1e9, r_path.stat().st_size / 1e9)
    return np.load(s_path, mmap_mode="r"), np.load(r_path, mmap_mode="r")


def _validate_v5(
    model: PlainsNetV5,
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
    losses, t_errs, p_errs = [], [], []
    with torch.inference_mode():
        for i in range(0, len(val_hours), 16):
            h = val_hours[i : i + 16]
            h_c = (h // 6) * 6
            c_idx = (h_c - cache_h0) // 6
            off = torch.from_numpy((h - h_c).astype(np.int64)).to(device)
            sk = torch.from_numpy(np.array(surf_knots[c_idx], dtype=np.float32)).to(device)
            rk = torch.from_numpy(np.array(raob_knots[c_idx], dtype=np.float32)).to(device)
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
                nqg_lead_offset=off,
            )
            truth = torch.from_numpy(truth_np).to(device)
            prof = torch.from_numpy(prof_np).to(device)
            w6 = torch.from_numpy(w6_np).to(device)
            loss = components(f, truth, a, prof, w6, bat.leads).sum()
            losses.append(float(loss.item()))
            ft = f.cpu().numpy()
            ok_t = np.isfinite(truth_np[..., 0])
            ok_p = np.isfinite(truth_np[..., 6])
            t_errs.append((np.abs(ft[..., 0] - np.nan_to_num(truth_np[..., 0])) * ok_t).sum(axis=(0, 2)) / np.maximum(1, ok_t.sum(axis=(0, 2))))
            p_errs.append((np.abs(ft[..., 6] - np.nan_to_num(truth_np[..., 6])) * ok_p).sum(axis=(0, 2)) / np.maximum(1, ok_p.sum(axis=(0, 2))))
    return {
        "loss": float(np.mean(losses)),
        "temp_mae": [round(float(x), 4) for x in np.mean(t_errs, axis=0)],
        "pressure_mae": [round(float(x), 4) for x in np.mean(p_errs, axis=0)],
    }


def _update_ema(ema: PlainsNetV5, model: PlainsNetV5, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def cmd_train(out_dir: Path, members: list[int], steps: int, batch_size: int, queries: int) -> None:
    _prep_assets(out_dir)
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

    nqg, _ = load_nqg_core(out_dir / "nqg_v2.pt", device=device)
    an_v2 = NeuralQGAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords[:, :2],
        grid=nqg.grid,
    )
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(radios[:, :2]).items()}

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

    # Precompute frozen NeuralQGCore-v2 K=23 station knots ONCE into float16 memmaps,
    # then free nqg from MPS so training does a 0.01ms slice lookup (6x faster!).
    cache_h0 = (start_h // 6) * 6
    cache_issues = np.arange(cache_h0, end_h - 60, 6, dtype=np.int64)
    surf_knots, raob_knots = _ensure_knot_memmaps(
        out_dir, nqg, an_v2, s_cfg_q, r_cfg, hist, a_surf, a_raob, s_lo,
        buoy_obs, buoy_first, cache_issues, len(q_all), len(radios), device,
    )
    del nqg, s_cfg_q, r_cfg, an_v2
    if device.type == "mps":
        torch.mps.empty_cache()

    log_path = out_dir / "scores.jsonl"
    for spec in MEMBER_SPECS_V5:
        mid = int(spec["member"])
        if mid not in members:
            continue
        ckpt = out_dir / f"member-{mid}.pt"
        if ckpt.is_file():
            LOG.info("Skipping existing v5 member-%d (%s)", mid, ckpt)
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
        model = PlainsNetV5(
            base, coords, radios, mslp_normals, alt_a, alt_b,
            as_coords, ar_coords,
            buoy_dropout=0.15, nqg_dropout=0.10, raob_drop=0.45, full_arctic_drop=0.10,
        )
        v32._init_nonzero_buoy_heads(model.phys_net.graft)
        model.to(device)
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        n_params = sum(p.numel() for p in model.parameters())
        lr = float(spec["lr"])
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
        LOG.info("PlainsNet-v5 m%d init (params=%d, device=%s, mslp_bonus=%.2f, raob_drop=0.45)",
                 mid, n_params, device, MSLP_BONUS_W)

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

            sk_sub = torch.from_numpy(np.array(surf_knots[c_idx][:, :, q_idx_np], dtype=np.float32)).to(device)
            rk_all = torch.from_numpy(np.array(raob_knots[c_idx], dtype=np.float32)).to(device)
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
                nqg_lead_offset=off,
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
                LOG.info("V5 m%d step 500/%d elapsed=%.1fs (%.3fs/step)", mid, steps, time.time() - t0, (time.time() - t0) / 500.0)
            if step == 1 or step % check_every == 0 or step == steps:
                v_raw = _validate_v5(
                    model, hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, val_hours, q_all,
                    surf_knots, raob_knots, cache_h0, device,
                )
                v_ema = _validate_v5(
                    ema, hist, a_surf, a_raob, s_lo, buoy_obs, buoy_first, val_hours, q_all,
                    surf_knots, raob_knots, cache_h0, device,
                )
                cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
                with log_path.open("a") as fh:
                    fh.write(json.dumps({
                        "member": mid, "step": step, "steps": steps,
                        "train_loss": round(float(loss.detach()), 4),
                        "mslp_bonus": round(float(mb_loss.detach()), 4),
                        "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                        "tag": tag, "temp_mae": cand_v["temp_mae"], "pressure_mae": cand_v["pressure_mae"],
                        "elapsed_s": round(time.time() - t0, 1),
                    }) + "\n")
                new_best = cand_v["loss"] < best_loss
                LOG.info(
                    "V5 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) P=%s (%.0fs)",
                    mid, step, steps, v_raw["loss"], v_ema["loss"],
                    cand_v["loss"] if new_best else best_loss,
                    step if new_best else best_step, tag,
                    cand_v["pressure_mae"], time.time() - t0,
                )
                if new_best:
                    best_loss, best_step, best_tag = cand_v["loss"], step, tag
                    save_v5_checkpoint(cand_net, ckpt, {
                        **spec,
                        "params": n_params,
                        "bias_free": True,
                        "arctic_signature": a_meta["signature"],
                        "nqg_sha": _sha(out_dir / "nqg_v2.pt"),
                        "step": step,
                        "tag": tag,
                        "val_loss": best_loss,
                        "start": int(start_h),
                        "split": int(split_h),
                        "end": int(end_h),
                    })


@torch.inference_mode()
def _predict_v5_group(
    models: list[PlainsNetV5],
    hist: History,
    a_surf: np.ndarray,
    a_raob: np.ndarray,
    a_start: int,
    buoy_obs: np.ndarray,
    buoy_first: int,
    issues: np.ndarray,
    q_all: np.ndarray,
    nqg,
    an_v2: NeuralQGAnalyzer,
    s_cfg_q: dict[str, torch.Tensor],
    r_cfg: dict[str, torch.Tensor],
    device: torch.device,
    *,
    raob_keep_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    qt = torch.from_numpy(q_all).to(device)
    s0_all, ctx_all = _precompute_nqg_v2_cache(
        an_v2, hist, a_surf, a_raob, a_start, buoy_obs, buoy_first, issues
    )
    surf_out, air_out = [], []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        sk, rk = _rollout_v5_knots(nqg, s_cfg_q, r_cfg, s0_all[sl], ctx_all[sl], h, device)
        as_w, ar_w = _extract_arctic_windows(a_surf, a_raob, a_start, h)
        if raob_keep_mask is not None:
            ar_w[:, :, ~raob_keep_mask] = np.nan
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


@torch.inference_mode()
def _predict_std_group(models: list, hist: History, buoy_obs, buoy_first, issues: np.ndarray, q_all: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    qt = torch.from_numpy(q_all).to(device)
    surf_out, air_out = [], []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, EVAL_LEADS), device)
        sf_list, af_list = [], []
        for m in models:
            sf, af = m(bat, bseq, qt)
            sf_list.append(sf.cpu().numpy())
            af_list.append(af.cpu().numpy())
        surf_out.append(_combine_ensemble(sf_list))
        air_out.append(np.mean(af_list, axis=0).astype(np.float32))
    return np.concatenate(surf_out, axis=0), np.concatenate(air_out, axis=0)


def cmd_verify(out_dir: Path) -> None:
    from .observations import instant
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    us_q = np.array([sites["surface"][int(i)]["country"] == "US" for i in q_all], dtype=bool)
    us_s = q_all[us_q]
    lats_us = np.array([sites["surface"][int(i)]["lat"] for i in us_s], dtype=np.float32)

    a_meta = arctic.load_stations()
    as_coords = np.array([[s["lon"], s["lat"], s["elev_m"]] for s in a_meta["surface"]], dtype=np.float32)
    ar_coords = np.array([[r["lon"], r["lat"], r["elev_m"]] for r in a_meta["raob"]], dtype=np.float32)
    b_coords = np.array([[lon, lat, 0.0] for lat, lon in buoys.STATIONS.values()], dtype=np.float32)
    live8_mask = np.array([r["id"] in LIVE_ARCTIC_RAOBS for r in a_meta["raob"]], dtype=bool)

    n5 = np.load(out_dir / "normals.npy", allow_pickle=False)
    mslp_normals = np.load(out_dir / "mslp_normals.npy", allow_pickle=False)
    with np.load(out_dir / "alt_cal.npz", allow_pickle=False) as z:
        alt_a, alt_b = z["alt_a"].astype(np.float32), z["alt_b"].astype(np.float32)
    nqg, _ = load_nqg_core(out_dir / "nqg_v2.pt", device=device)
    an_v2 = NeuralQGAnalyzer(
        np.concatenate((coords[:, :2], as_coords[:, :2]), axis=0),
        np.concatenate((radios[:, :2], ar_coords[:, :2]), axis=0),
        buoy_lonlat=b_coords[:, :2],
        grid=nqg.grid,
    )
    s_cfg_q = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(coords[q_all, :2]).items()}
    r_cfg = {k: torch.from_numpy(v).to(device) for k, v in an_v2.make_extra_sample(radios[:, :2]).items()}

    m5 = [load_v5_checkpoint(out_dir / f"member-{k}.pt", n5, coords, radios, mslp_normals, alt_a, alt_b, as_coords, ar_coords, device)[0] for k in (1, 2, 3)]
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
    p5_full, a5_full = _predict_v5_group(m5, hist, a_s26, a_r26, s_lo, buoy_obs, buoy_first, issues, q_all, nqg, an_v2, s_cfg_q, r_cfg, device)

    # Mask Arctic RAOBs inside NeuralQGCore-v2 and ArcticUpstreamV5Adapter for true end-to-end live-8 ablation.
    a_r26_l8 = a_r26.copy()
    a_r26_l8[:, ~live8_mask] = np.nan
    p5_l8_full, a5_l8_full = _predict_v5_group(m5, hist, a_s26, a_r26_l8, s_lo, buoy_obs, buoy_first, issues, q_all, nqg, an_v2, s_cfg_q, r_cfg, device)

    cands = {
        "core9_v3_live": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35)]), lw_c9),
                          (1.0 - w_a_c9) * a_v2a + w_a_c9 * (0.5 * a34 + 0.5 * a35)),
        "v35_solo": (p35, a35),
        "v5_solo": (p5_full, a5_full),
        "core6_v5": (blend_core_series(p_v2a, p5_full, lw_c9),
                     (1.0 - w_a_c9) * a_v2a + w_a_c9 * a5_full),
        "core9_v4_35_5": (blend_core_series(p_v2a, _blend_multi([(1.0, p35), (1.0, p5_full)]), lw_c9),
                          (1.0 - w_a_c9) * a_v2a + w_a_c9 * (0.5 * a35 + 0.5 * a5_full)),
        "core9_v4_34_5": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p5_full)]), lw_c9),
                          (1.0 - w_a_c9) * a_v2a + w_a_c9 * (0.5 * a34 + 0.5 * a5_full)),
        "core12_34_35_5": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_full)]), lw_c9),
                           (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_full) / 3.0)),
        "core9_v4_35_5_live8": (blend_core_series(p_v2a, _blend_multi([(1.0, p35), (1.0, p5_l8_full)]), lw_c9),
                                (1.0 - w_a_c9) * a_v2a + w_a_c9 * (0.5 * a35 + 0.5 * a5_l8_full)),
        "core12_34_35_5_live8": (blend_core_series(p_v2a, _blend_multi([(1.0, p34), (1.0, p35), (1.0, p5_l8_full)]), lw_c9),
                                 (1.0 - w_a_c9) * a_v2a + w_a_c9 * ((a34 + a35 + a5_l8_full) / 3.0)),
    }

    # Score ASOS + independent rural USCRN + upper-air T (850, 700, 500 hPa)
    t_start, t_end = int(issues.min()), int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)
    terrain_coef = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)
    n_u = len(uscrn_sites)
    n_l = len(EVAL_LEADS)
    lvl_idx = [LEVELS.index(lvl) for lvl in (850, 700, 500)]
    weeks = issues // 168

    def _proj_uscrn(arr: np.ndarray, h: np.ndarray) -> np.ndarray:
        valid = (h[:, None] + EVAL_LEADS).ravel()
        px = uscrn_grid.surface(arr.reshape(-1, len(v2a.ids), arr.shape[-1]), valid, terrain_coef)
        return constrain(px.reshape(len(h), n_l, n_u, -1))

    batch_ua = []
    for i in range(0, len(issues), 12):
        sl = slice(i, min(i + 12, len(issues)))
        h = issues[sl]
        win = hist.inputs(h)
        stamp = (h - hist.start - win.age) // 12
        valid_u = stamp[:, None] + UPPER_STEPS
        u_obs = hist.upper[valid_u][..., lvl_idx, 0]
        ok_ua = np.isfinite(u_obs)
        batch_ua.append((sl, ok_ua, np.nan_to_num(u_obs)))

    results = {}
    per_issue = {}
    for nm, (pf, pa) in cands.items():
        pi = {}
        row = {}
        for var, ch in FIELDS_MAP:
            obs = hist.surface[issues[:, None] + EVAL_LEADS[None, :] - hist.start][:, :, q_all, ch].astype(np.float32)
            ok = np.isfinite(obs)
            e_i = np.where(ok, np.abs(pf[..., ch] - obs), 0.0).sum(axis=(1, 2))
            n_i = ok.sum(axis=(1, 2))
            pi[var] = (e_i, n_i)
            row[var] = round(float(e_i.sum() / max(1, n_i.sum())), 5)
        # USCRN
        eu_i = np.zeros(len(issues), dtype=np.float64)
        nu_i = np.zeros(len(issues), dtype=np.float64)
        for i in range(0, len(issues), 12):
            sl = slice(i, min(i + 12, len(issues)))
            h = issues[sl]
            y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start][..., 0]
            ok_u = np.isfinite(y_u)
            if not ok_u.any():
                continue
            up = _proj_uscrn(pf[sl], h)[..., 0]
            eu_i[sl] = (np.abs(up - np.nan_to_num(y_u)) * ok_u).sum(axis=(1, 2))
            nu_i[sl] = ok_u.sum(axis=(1, 2))
        pi["uscrn_temp_f"] = (eu_i, nu_i)
        row["uscrn_temp_f"] = round(float(eu_i.sum() / max(1, nu_i.sum())), 5)
        # Upper-air T (850, 700, 500 hPa)
        ua_err, ua_cnt = 0.0, 0
        for sl, ok_ua, u0 in batch_ua:
            if not ok_ua.any():
                continue
            ua_err += float((np.abs(pa[sl][..., lvl_idx, 0] - u0) * ok_ua).sum(dtype=np.float64))
            ua_cnt += int(ok_ua.sum())
        row["ua_temp_c"] = round(ua_err / max(1, ua_cnt), 5)
        results[nm] = row
        per_issue[nm] = pi

    ref_nm = "core9_v3_live"
    cis = {}
    for nm in cands:
        if nm == ref_nm:
            continue
        cis[nm] = {}
        for var in ("temp_f", "dew_f", "wind_mph", "pressure_hpa", "uscrn_temp_f"):
            en, nn_ = per_issue[nm][var]
            er, _ = per_issue[ref_nm][var]
            lo, hi = _bootstrap_mae_diff(en - er, nn_, weeks)
            g = float((en.sum() - er.sum()) / max(1, nn_.sum()))
            cis[nm][var] = {"diff": round(g, 5), "ci95": [lo, hi]}

    # Detailed MSLP regime breakdown for 9-member and 12-member candidates vs core9_v3_live
    p_ref = cands[ref_nm][0][:, :, us_q, 6]
    p_win = cands["core9_v4_35_5"][0][:, :, us_q, 6]
    p_l8 = cands["core9_v4_35_5_live8"][0][:, :, us_q, 6]
    p_c12 = cands["core12_34_35_5"][0][:, :, us_q, 6]
    p_c12_l8 = cands["core12_34_35_5_live8"][0][:, :, us_q, 6]
    ob_p = hist.surface[issues[:, None] + EVAL_LEADS[None, :] - hist.start][:, :, us_s, 6].astype(np.float32)
    ok_p = np.isfinite(ob_p)
    obs_abs = ob_p + 1000.0
    djf_m = np.isin(np.array([instant(int(h)).month for h in issues]), [12, 1, 2])
    def _reg(mk):
        m = ok_p & mk
        return {
            "core9_mae": round(float(np.abs(p_ref[m] - ob_p[m]).mean()), 4),
            "v5_mae": round(float(np.abs(p_win[m] - ob_p[m]).mean()), 4),
            "v5_live8_mae": round(float(np.abs(p_l8[m] - ob_p[m]).mean()), 4),
            "core12_mae": round(float(np.abs(p_c12[m] - ob_p[m]).mean()), 4),
            "core12_live8_mae": round(float(np.abs(p_c12_l8[m] - ob_p[m]).mean()), 4),
            "core9_bias": round(float((p_ref[m] - ob_p[m]).mean()), 4),
            "v5_bias": round(float((p_win[m] - ob_p[m]).mean()), 4),
            "v5_live8_bias": round(float((p_l8[m] - ob_p[m]).mean()), 4),
            "core12_bias": round(float((p_c12[m] - ob_p[m]).mean()), 4),
            "core12_live8_bias": round(float((p_c12_l8[m] - ob_p[m]).mean()), 4),
        }
    mslp_regimes = {
        "strong_high_ge1024": _reg(obs_abs >= 1024.0),
        "deep_low_le1004": _reg(obs_abs <= 1004.0),
        "djf_winter": _reg(djf_m[:, None, None]),
        "north_lat_ge45": _reg((lats_us >= 45.0)[None, None, :]),
    }
    mslp_by_lead = {}
    for li, ld in enumerate(EVAL_LEADS):
        m = ok_p[:, li]
        mslp_by_lead[f"F{int(ld):02d}"] = {
            "core9_mae": round(float(np.abs(p_ref[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "v5_mae": round(float(np.abs(p_win[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "v5_live8_mae": round(float(np.abs(p_l8[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "core12_mae": round(float(np.abs(p_c12[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "core12_live8_mae": round(float(np.abs(p_c12_l8[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "core9_bias": round(float((p_ref[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "v5_bias": round(float((p_win[:, li][m] - ob_p[:, li][m]).mean()), 4),
            "core12_bias": round(float((p_c12[:, li][m] - ob_p[:, li][m]).mean()), 4),
        }

    # Gate checks on core9_v4_35_5 AND live8 ablation
    w_res = results["core9_v4_35_5"]
    r_res = results[ref_nm]
    l8_res = results["core9_v4_35_5_live8"]
    gate_checks = {
        "pressure_ci95_lt_0": bool(cis["core9_v4_35_5"]["pressure_hpa"]["ci95"][1] < 0.0),
        "live8_pressure_ci95_lt_0": bool(cis["core9_v4_35_5_live8"]["pressure_hpa"]["ci95"][1] < 0.0),
        "uscrn_better": bool(w_res["uscrn_temp_f"] < r_res["uscrn_temp_f"]),
        "live8_uscrn_better": bool(l8_res["uscrn_temp_f"] < r_res["uscrn_temp_f"]),
        "no_major_regress_others": bool(
            all(w_res[k] <= r_res[k] + 0.002 for k in ("temp_f", "dew_f", "wind_mph", "ua_temp_c"))
        ),
        "strong_high_improved": bool(
            mslp_regimes["strong_high_ge1024"]["v5_mae"] < mslp_regimes["strong_high_ge1024"]["core9_mae"]
            and abs(mslp_regimes["strong_high_ge1024"]["v5_bias"]) < abs(mslp_regimes["strong_high_ge1024"]["core9_bias"])
        ),
    }
    report = {
        "approved": all(gate_checks.values()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "starts": int(len(issues)),
        "eval_leads": [int(x) for x in EVAL_LEADS],
        "results": results,
        "cis_vs_core9_v3_live": cis,
        "mslp_by_lead": mslp_by_lead,
        "mslp_regimes": mslp_regimes,
        "gate_checks": gate_checks,
        "blend": {"weights_by_band": CORE9_V3_BLEND, "anchor_weight": round(w_a_c9, 6)},
        "live8_arctic_raobs": list(LIVE_ARCTIC_RAOBS),
    }
    (out_dir / "verification_2026.json").write_text(json.dumps(report, indent=2))
    LOG.info("PLAINSNET-V5 TEST 2026 APPROVED=%s", report["approved"])
    LOG.info("Results: %s", json.dumps(results, indent=2))
    LOG.info("CIs vs core9_v3: %s", json.dumps(cis, indent=2))
    LOG.info("Gate checks: %s", gate_checks)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("train", "verify", "all"), default="all")
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    p.add_argument("--members", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--queries", type=int, default=80)
    args = p.parse_args()
    if args.stage in ("train", "all"):
        cmd_train(args.out, args.members, args.steps, args.batch_size, args.queries)
    if args.stage in ("verify", "all"):
        cmd_verify(args.out)


if __name__ == "__main__":
    main()
