"""Cache 2D tiles (memmap), train StormUNet on Mac MPS, calibrate on 2025, verify on 2026.

Strict chronological and spatial protocol:
  - Train       : spatial-v1/train/site-1..5 (<= 2024)
  - Development : spatial-v1/development/site-1..4 (2025) — checkpoint & cutoff selection
  - Frozen gate : writes selection.json with SHA-256 of weights, cutoffs, and source code
  - Test (2026) : spatial-v1/check/site-1..6 (2026) — paired cell-for-cell comparison
                  against frozen r12 fart-echo-12-track-v1 and advection-only baseline.

No HRRR or NWP data is ever read here.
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

from . import echo_metrics
from .accelerator import thermal_backoff, training_device
from .coverage import ROOT
from .echo_satellite import MISSING as _ABI_MISS
from .sensors import PAD
from .storm_cases import CONTEXT, align, sha
from .storm_features import ECHO_KEYS, STORM_LEADS, atmosphere, projection
from .storm_model import BINS, HEADS, LEVELS, forecast as mlp_forecast
from .storm_model import probabilities as mlp_probs
from .storm_model import read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import (
    ENV_CHANNELS,
    ENV_KEEP,
    SPATIAL_CHANNELS,
    TILE,
    TIME_CHANNELS,
    StormUNet,
    assemble_tile,
    center_tile_coords,
    decode_tile,
    load_checkpoint,
    probs_from_logits,
    save_checkpoint,
    tile_exceedance_loss,
    time_features,
)

LOG = logging.getLogger(__name__)
ABI_DIR = ROOT / "storm_growth" / "abi-v1"
TRACK_DIR = ROOT / "training" / "echo_track" / "selected"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p1_storm_unet"
CACHE_DIR = OUT_ROOT / "tiles"


def _load_context() -> tuple[dict[tuple[int, int], int], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    with np.load(CONTEXT, allow_pickle=False) as z:
        design = z["design"]
        index = {(int(d), int(h)): i for i, (d, _, h) in enumerate(design)}
        xyz = z["xyz"].astype(np.float32)
        weather = z["weather"].astype(np.float32)
        balloons = z["balloons"].astype(np.float32)
        aloft = z["aloft"].astype(np.float32)
    _, b_idx = cKDTree(balloons[:, :2]).query(xyz[:, :2], k=1)
    return index, xyz, weather, aloft, b_idx


def _tile_env(
    ctx_idx: dict,
    xyz: np.ndarray,
    weather: np.ndarray,
    aloft: np.ndarray,
    b_idx: np.ndarray,
    day: int,
    issue: int,
    lead: int,
    lon: np.ndarray,
    lat: np.ndarray,
) -> np.ndarray:
    i = ctx_idx.get((day, lead))
    if i is None:
        raise KeyError(f"Missing storm-context for day={day} lead={lead}")
    env_sites = atmosphere(issue, lead, weather[i, 0], weather[i, 1], aloft[i, b_idx], xyz)
    pts = np.array([[float(lon.mean()), float(lat.mean()), 0.0]], dtype=np.float32)
    proj = projection(xyz, pts)
    return (proj @ env_sites)[0].astype(np.float32)


def _extract_abi_tile(day: int, r0: int, c0: int) -> np.ndarray | None:
    p = ABI_DIR / f"{day}.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        data = z["data"]  # (4, 1269, 1997): [C13_t0, C09_t0, C13_t-20, C09_t-20]
        y0, y1 = r0 + PAD, r0 + PAD + TILE
        x0, x1 = c0 + PAD, c0 + PAD + TILE
        h, w = data.shape[1:]
        out = np.full((4, TILE, TILE), np.nan, dtype=np.float32)
        sy0, sy1 = max(0, y0), min(h, y1)
        sx0, sx1 = max(0, x0), min(w, x1)
        if sy1 > sy0 and sx1 > sx0:
            crop = data[:, sy0:sy1, sx0:sx1].astype(np.float32)
            crop[crop <= _ABI_MISS + 0.5] = np.nan
            out[:, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = crop
        return out


def _build_one_tile(
    vol_path: Path,
    base_dir: Path,
    ctx_idx: dict,
    xyz: np.ndarray,
    weather: np.ndarray,
    aloft: np.ndarray,
    b_idx: np.ndarray,
) -> dict | None:
    try:
        with np.load(vol_path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            day = int(vol_path.stem)
            site = str(meta["site"])
            issue = int(datetime.fromisoformat(meta["issue"]).timestamp()) // 3600
            lead = int(meta["lead"])
            if (
                datetime.fromisoformat(meta["initial"]["end"]).timestamp() > issue * 3600
                or datetime.fromisoformat(meta["outcome"]["start"]).timestamp() <= issue * 3600
                or lead not in STORM_LEADS
            ):
                return None
            base_path = base_dir / f"{day}_{site}.npz"
            if not base_path.is_file():
                return None
            row = z["row"]
            col = z["col"]
            lon = z["lon"]
            lat = z["lat"]
            initial_vol = z["initial"].astype(np.float32)
            target_vol = z["target"].astype(np.float32)
            pair = meta["pair"]

        with np.load(base_path, allow_pickle=False) as f:
            coords = f["coords"]
            times = f["times"]
            bt = times[pair]
            if (
                list(bt[:, 0]) != [issue * 3600 - 1200, issue * 3600]
                or (bt[:, 2] > bt[:, 0]).any()
                or (bt[:, 0] - bt[:, 1] > 900).any()
            ):
                return None
            i_b, j_b, km = align(coords, lon, lat)
            raw_base = f["dbz"][pair].astype(np.float32)[:, i_b, j_b]
            valid_h = issue + lead
            matched = np.flatnonzero(times[:, 0] == valid_h * 3600)
            if len(matched) != 1:
                return None
            ti = int(matched[0])
            if not (valid_h * 3600 - 900 <= times[ti, 1] <= times[ti, 2] <= valid_h * 3600):
                return None
            tgt_base = f["dbz"][ti, i_b, j_b].astype(np.float32)

        y, x, r0, c0 = center_tile_coords(row, col)
        base_prev = np.full((TILE, TILE), np.nan, np.float32)
        base_curr = np.full((TILE, TILE), np.nan, np.float32)
        init_comp = np.full((TILE, TILE), np.nan, np.float32)
        init_1km = np.full((TILE, TILE), np.nan, np.float32)
        km_grid = np.full((TILE, TILE), np.nan, np.float32)
        tile_valid = np.zeros((TILE, TILE), bool)
        tgt = np.full((3, TILE, TILE), np.nan, np.float32)

        base_prev[y, x] = raw_base[0]
        base_curr[y, x] = raw_base[1]
        init_comp[y, x] = initial_vol[:, 0]
        init_1km[y, x] = initial_vol[:, 1]
        km_grid[y, x] = km
        tile_valid[y, x] = True
        tgt[0, y, x] = target_vol[:, 0]
        tgt[1, y, x] = target_vol[:, 1]
        tgt[2, y, x] = tgt_base

        init_all = np.stack((init_comp, init_1km, base_curr), axis=0)
        init_ok = np.isfinite(base_prev)[None] & np.isfinite(init_all)
        in_ring = (km_grid >= 15.1) & (km_grid <= 143.9) & tile_valid
        valid_mask = init_ok & np.isfinite(tgt) & in_ring[None]
        if valid_mask.sum() < 1000:
            return None

        env_full = _tile_env(ctx_idx, xyz, weather, aloft, b_idx, day, issue, lead, lon, lat)
        abi_tile = _extract_abi_tile(day, r0, c0)
        x_tile, adv_tile = assemble_tile(
            base_prev, base_curr, init_comp, init_1km, km_grid, tile_valid, env_full, lead, abi_tile
        )
        return {
            "x": x_tile.astype(np.float16),
            "env": env_full[list(ENV_KEEP)].astype(np.float32),
            "tfeat": time_features(issue, lead),
            "y": np.where(valid_mask, tgt, np.nan).astype(np.float16),
            "valid": valid_mask,
            "day": day,
            "issue": issue,
            "lead": lead,
            "site": site,
            "r0": r0,
            "c0": c0,
            "has_abi": int(abi_tile is not None),
        }
    except Exception:
        return None


def build_split(split: str, ranks: list[int], max_per_site: int | None = None) -> Path:
    """Write memory-mapped .npy arrays so 16 GB RAM hosts train with minimal footprint."""
    sdir_out = CACHE_DIR / split
    meta_file = sdir_out / "meta.json"
    if meta_file.is_file():
        LOG.info("Tile cache %s already exists", sdir_out)
        return sdir_out
    sdir_out.mkdir(parents=True, exist_ok=True)
    ctx = _load_context()

    # Gather eligible file pairs first.
    jobs: list[tuple[Path, Path]] = []
    for rank in ranks:
        base_d = SPATIAL_BASE / split / f"site-{rank}"
        vdir, bdir = base_d / "volume", base_d / "base"
        if not vdir.is_dir():
            continue
        files = sorted(vdir.glob("*.npz"))
        if max_per_site is not None:
            files = files[:max_per_site]
        for vp in files:
            jobs.append((vp, bdir))

    n_max = len(jobs)
    LOG.info("Building %s memmap cache from %d candidate volumes...", split, n_max)
    # Write to temporary memmaps, then truncate exact row count via copy-slice metadata.
    x_mm = np.lib.format.open_memmap(sdir_out / "x.tmp.npy", mode="w+", dtype=np.float16, shape=(n_max, SPATIAL_CHANNELS, TILE, TILE))
    y_mm = np.lib.format.open_memmap(sdir_out / "y.tmp.npy", mode="w+", dtype=np.float16, shape=(n_max, HEADS, TILE, TILE))
    v_mm = np.lib.format.open_memmap(sdir_out / "valid.tmp.npy", mode="w+", dtype=np.bool_, shape=(n_max, HEADS, TILE, TILE))
    envs, tfeats, days, issues, leads, sites, r0s, c0s, has_abi = [], [], [], [], [], [], [], [], []
    kept = 0
    t0 = time.time()
    for i, (vp, bdir) in enumerate(jobs):
        rec = _build_one_tile(vp, bdir, *ctx)
        if rec is None:
            continue
        x_mm[kept] = rec["x"]
        y_mm[kept] = rec["y"]
        v_mm[kept] = rec["valid"]
        envs.append(rec["env"])
        tfeats.append(rec["tfeat"])
        days.append(rec["day"])
        issues.append(rec["issue"])
        leads.append(rec["lead"])
        sites.append(rec["site"])
        r0s.append(rec["r0"])
        c0s.append(rec["c0"])
        has_abi.append(rec["has_abi"])
        kept += 1
        if (i + 1) % 400 == 0 or (i + 1) == n_max:
            LOG.info("%s progress %d/%d kept=%d (%.1fs)", split, i + 1, n_max, kept, time.time() - t0)

    del x_mm, y_mm, v_mm
    if kept == 0:
        raise RuntimeError(f"No valid tiles produced for {split}")
    # Compact only if rows were dropped so exact shape matches meta.
    for name, src in (("x", "x.tmp.npy"), ("y", "y.tmp.npy"), ("valid", "valid.tmp.npy")):
        src_p = sdir_out / src
        dst_p = sdir_out / f"{name}.npy"
        if kept == n_max:
            src_p.replace(dst_p)
        else:
            arr = np.load(src_p, mmap_mode="r")
            np.save(dst_p, arr[:kept])
            del arr
            src_p.unlink()

    np.save(sdir_out / "env.npy", np.stack(envs).astype(np.float32))
    np.save(sdir_out / "tfeat.npy", np.stack(tfeats).astype(np.float32))
    meta = {
        "split": split,
        "count": kept,
        "candidates": n_max,
        "day": days,
        "issue": issues,
        "lead": leads,
        "site": sites,
        "r0": r0s,
        "c0": c0s,
        "has_abi": int(sum(has_abi)),
        "min_day": int(min(days)),
        "max_day": int(max(days)),
    }
    meta_file.write_text(json.dumps(meta))
    LOG.info("Cached %s: %d tiles (ABI=%d), days=[%d,%d], total %.1fs",
             split, kept, meta["has_abi"], meta["min_day"], meta["max_day"], time.time() - t0)
    return sdir_out


class TileStore:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.meta = json.loads((folder / "meta.json").read_text())
        self.n = int(self.meta["count"])
        self.x = np.load(folder / "x.npy", mmap_mode="r")
        self.y = np.load(folder / "y.npy", mmap_mode="r")
        self.valid = np.load(folder / "valid.npy", mmap_mode="r")
        self.env = np.load(folder / "env.npy")
        self.tfeat = np.load(folder / "tfeat.npy")
        self.day = np.array(self.meta["day"], dtype=np.int32)
        self.issue = np.array(self.meta["issue"], dtype=np.int32)
        self.lead = np.array(self.meta["lead"], dtype=np.int16)
        self.site = list(self.meta["site"])
        self.r0 = np.array(self.meta["r0"], dtype=np.int32)
        self.c0 = np.array(self.meta["c0"], dtype=np.int32)

    def batch(self, idx: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        xb = torch.from_numpy(np.array(self.x[idx], dtype=np.float32)).to(device)
        eb = torch.from_numpy(self.env[idx]).to(device)
        tb = torch.from_numpy(self.tfeat[idx]).to(device)
        yb = torch.from_numpy(np.array(self.y[idx], dtype=np.float32)).to(device)
        vb = torch.from_numpy(np.array(self.valid[idx])).to(device)
        return xb, eb, tb, yb, vb


def _eval_loss(model: StormUNet, dev: TileStore, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    total, weight = 0.0, 0
    with torch.inference_mode():
        for i in range(0, dev.n, batch_size):
            idx = np.arange(i, min(i + batch_size, dev.n))
            xb, eb, tb, yb, vb = dev.batch(idx, device)
            loss = tile_exceedance_loss(model(xb, eb, tb), yb, vb)
            total += float(loss) * len(idx)
            weight += len(idx)
    return total / max(1, weight)


def train_member(
    member: int,
    width: int,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    dropout: float,
    tr: TileStore,
    dv: TileStore,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = StormUNet(base_width=width, dropout=dropout)
    model.env_center.copy_(torch.from_numpy(tr.env.mean(0)))
    model.env_scale.copy_(torch.from_numpy(1.0 / np.maximum(tr.env.std(0), 1.0e-3)))
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.0e-4)
    ckpt = OUT_ROOT / f"network-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(100, steps // 12)
    t0 = time.time()

    last_step_s = 0.0
    for step in range(1, steps + 1):
        thermal_backoff(last_step_s)
        t_step = time.time()
        idx = rng.integers(0, tr.n, size=batch_size)
        xb, eb, tb, yb, vb = tr.batch(idx, device)

        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.08 + 0.46 * (1.0 + np.cos(np.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        loss = tile_exceedance_loss(model(xb, eb, tb), yb, vb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        last_step_s = time.time() - t_step

        if step == 1 or step % check_every == 0 or step == steps:
            dev_loss = _eval_loss(model, dv, device)
            elapsed = time.time() - t0
            rec = {
                "member": member,
                "width": width,
                "seed": seed,
                "step": step,
                "steps": steps,
                "train_loss": round(float(loss), 5),
                "dev_loss": round(dev_loss, 5),
                "elapsed_s": round(elapsed, 1),
                "device": str(device),
            }
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if dev_loss < best_loss:
                best_loss, best_step = dev_loss, step
                save_checkpoint(
                    model,
                    ckpt,
                    {
                        "member": member,
                        "width": width,
                        "seed": seed,
                        "best_step": best_step,
                        "steps": steps,
                        "best_dev_loss": best_loss,
                        "train_tiles": tr.n,
                        "dev_tiles": dv.n,
                        "train_max_day": int(tr.day.max()),
                        "dev_min_day": int(dv.day.min()),
                        "dev_max_day": int(dv.day.max()),
                        "device": str(device),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    },
                )
            LOG.info(
                "m%d step %d/%d train=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                member, step, steps, float(loss), dev_loss, best_loss, best_step, elapsed,
            )
    return ckpt


def _predict_store(models: list[StormUNet], store: TileStore, device: torch.device, batch_size: int = 24) -> np.ndarray:
    """Return float16 exceedance probabilities (N, HEADS, BINS-1, TILE, TILE) on CPU."""
    out = np.empty((store.n, HEADS, BINS - 1, TILE, TILE), dtype=np.float16)
    with torch.inference_mode():
        for i in range(0, store.n, batch_size):
            idx = np.arange(i, min(i + batch_size, store.n))
            xb = torch.from_numpy(np.array(store.x[idx], dtype=np.float32)).to(device)
            eb = torch.from_numpy(store.env[idx]).to(device)
            tb = torch.from_numpy(store.tfeat[idx]).to(device)
            p = sum(probs_from_logits(m(xb, eb, tb)) for m in models) / len(models)
            out[idx] = p.cpu().numpy().astype(np.float16)
    return out


def fit_cutoffs_dev(models: list[StormUNet], dv: TileStore, device: torch.device) -> np.ndarray:
    """Fit per-lead, per-head, per-threshold cutoffs strictly on 2025 dev."""
    LOG.info("Computing 2025 dev probabilities for cutoff calibration (%d tiles)...", dv.n)
    probs = _predict_store(models, dv, device)
    cutoffs = np.full((len(STORM_LEADS), HEADS, BINS - 1), 0.35, dtype=np.float32)
    grid = np.linspace(0.05, 0.72, 28, dtype=np.float32)
    y_all = np.array(dv.y)
    v_all = np.array(dv.valid)

    for li, lead in enumerate(STORM_LEADS):
        sel = dv.lead == lead
        if not sel.any():
            continue
        p_l, y_l, v_l = probs[sel], y_all[sel], v_all[sel]
        for h_i in range(HEADS):
            mask = v_l[:, h_i]
            if mask.sum() < 500:
                continue
            gt = y_l[:, h_i][mask].astype(np.float32)
            # p_l[:, h_i] is (N, 11, H, W) -> move threshold axis first so mask (N, H, W) aligns.
            pr = p_l[:, h_i].transpose(1, 0, 2, 3)[:, mask].astype(np.float32)
            for t_i, lvl in enumerate(LEVELS):
                yb = gt >= lvl
                obs_n = int(yb.sum())
                if obs_n < 25:
                    cutoffs[li, h_i, t_i] = float(cutoffs[li, h_i, t_i - 1]) if t_i > 0 else 0.40
                    continue
                pv = pr[t_i]
                best_csi, best_c = -1.0, 0.35
                for c in grid:
                    pred = pv >= c
                    fcst_n = int(pred.sum())
                    bias = fcst_n / obs_n
                    if not (0.65 <= bias <= 1.50):
                        continue
                    hit = int((pred & yb).sum())
                    csi = hit / max(1, obs_n + fcst_n - hit)
                    if csi > best_csi:
                        best_csi, best_c = csi, float(c)
                if best_csi < 0:
                    q = max(0.0, min(1.0, 1.0 - obs_n / len(yb)))
                    best_c = float(np.clip(np.quantile(pv, q), 0.05, 0.85))
                cutoffs[li, h_i, t_i] = best_c
    cutoffs = np.clip(cutoffs, 0.03, 0.92).astype(np.float32)
    out = OUT_ROOT / "cutoffs.npy"
    np.save(out, cutoffs)
    LOG.info(
        "Saved dev-calibrated cutoffs (F01 comp20=%.3f comp35=%.3f | F12 comp20=%.3f comp35=%.3f)",
        cutoffs[0, 0, 3], cutoffs[0, 0, 6], cutoffs[-1, 0, 3], cutoffs[-1, 0, 6],
    )
    return cutoffs


def freeze_selection() -> Path:
    device = training_device()
    c1, c2 = OUT_ROOT / "network-1.pt", OUT_ROOT / "network-2.pt"
    models = [load_checkpoint(p, device)[0] for p in (c1, c2)]
    metas = [load_checkpoint(p, "cpu")[1] for p in (c1, c2)]
    dv = TileStore(CACHE_DIR / "development")
    cutoffs = fit_cutoffs_dev(models, dv, device)
    assert metas[0]["train_max_day"] < 20250101 and metas[1]["train_max_day"] < 20250101
    assert metas[0]["dev_max_day"] < 20260101 and metas[1]["dev_max_day"] < 20260101
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "StormUNet-v1",
        "files": {
            "network-1.pt": sha(c1),
            "network-2.pt": sha(c2),
            "cutoffs.npy": sha(OUT_ROOT / "cutoffs.npy"),
        },
        "source_sha256": {
            "storm_unet.py": sha(Path(__file__).with_name("storm_unet.py")),
            "train_storm_unet.py": sha(Path(__file__)),
        },
        "members": metas,
        "cutoffs_summary": {
            "lead1_comp": [round(float(x), 4) for x in cutoffs[0, 0]],
            "lead6_comp": [round(float(x), 4) for x in cutoffs[5, 0]],
            "lead12_comp": [round(float(x), 4) for x in cutoffs[11, 0]],
        },
        "chronology": "train<=2024, dev=2025, test=2026 (untouched at freeze time)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN selection.json SHA-256: %s", sha(sel_path))
    return sel_path


def _bootstrap_diff(
    stats_new: np.ndarray, stats_ref: np.ndarray, weeks: np.ndarray,
    metric: str, head_i: int, thr_i: int, n_boot: int = 1200,
) -> list[float] | None:
    uniq = np.unique(weeks)
    if len(uniq) < 5:
        return None
    rng = np.random.default_rng(20261225)
    wn = np.stack([stats_new[weeks == w].sum(0) for w in uniq])
    wr = np.stack([stats_ref[weeks == w].sum(0) for w in uniq])
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        a = wn[pick].sum(0)[head_i, thr_i]
        b = wr[pick].sum(0)[head_i, thr_i]
        if metric == "csi":
            da = a[3] / max(1.0, a[1] + a[2] - a[3])
            db = b[3] / max(1.0, b[1] + b[2] - b[3])
        else:
            da = a[9] / max(1.0, a[10])
            db = b[9] / max(1.0, b[10])
        diffs.append(float(da - db))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def verify_2026() -> Path:
    """Paired head-to-head 2026 evaluation vs frozen r12 fart-echo-12-track-v1."""
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, expected in receipt["files"].items():
        assert sha(OUT_ROOT / fn) == expected, f"Frozen artifact changed: {fn}"

    device = training_device()
    models = [load_checkpoint(OUT_ROOT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    cutoffs = np.load(OUT_ROOT / "cutoffs.npy", allow_pickle=False)

    track_sel = json.loads((TRACK_DIR / "selection.json").read_text())
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(track_sel["detail"])

    chk = TileStore(CACHE_DIR / "check")
    LOG.info("Benchmarking StormUNet CPU latency and scoring %d held-out 2026 tiles...", chk.n)

    cpu_models = [load_checkpoint(OUT_ROOT / f"network-{i}.pt", "cpu")[0] for i in (1, 2)]
    with torch.inference_mode():
        t_bench0 = time.time()
        n_b = min(8, chk.n)
        for k in range(n_b):
            xb, eb, tb, _, _ = chk.batch(np.array([k]), torch.device("cpu"))
            _ = sum(probs_from_logits(m(xb, eb, tb)) for m in cpu_models)
        cpu_ms_per_tile = (time.time() - t_bench0) * 1000.0 / n_b
    del cpu_models
    LOG.info("StormUNet 2-member CPU latency: %.1f ms/tile (128x128)", cpu_ms_per_tile)

    unet_probs = _predict_store(models, chk, device)

    cases_map: dict[tuple[int, str], Path] = {}
    for rank in range(1, 7):
        cdir = SPATIAL_BASE / "check" / f"site-{rank}" / "cases-2"
        if not cdir.is_dir():
            continue
        for cp in cdir.glob("*.npz"):
            with np.load(cp, allow_pickle=False) as z:
                cases_map[(int(z["day"]), str(z["site"]))] = cp

    stats_unet, stats_r12, stats_adv = [], [], []
    mae_unet, mae_r12, mae_adv = [], [], []
    used_leads, used_weeks = [], []

    for idx in range(chk.n):
        day, site, lead, issue = int(chk.day[idx]), chk.site[idx], int(chk.lead[idx]), int(chk.issue[idx])
        r0, c0 = int(chk.r0[idx]), int(chk.c0[idx])
        key = (day, site)
        if key not in cases_map:
            continue
        with np.load(cases_map[key], allow_pickle=False) as cz:
            c_rows = cz["rows"].astype(np.int32)
            c_cols = cz["cols"].astype(np.int32)
            c_feat = cz["features"].astype(np.float32)
            c_init = cz["initial"].astype(np.float32)
            c_mot = cz["motion"].astype(np.float32)
            c_tgt = cz["target"].astype(np.float32)
            if int(cz["lead"]) != lead:
                continue

        # Frozen r12 tracked echo prediction on exact cases-2 rows.
        p_r12 = mlp_probs(r12_models, c_feat)
        f_r12 = mlp_forecast(p_r12, r12_cuts[lead - 1], c_init)
        f_r12 = r12_track.apply(c_rows, c_cols, c_feat[:, -8:-6], lead, c_init, c_mot, f_r12)

        # Sample StormUNet prediction at exact tile coordinates (r0, c0).
        yy = c_rows - r0
        xx = c_cols - c0
        if yy.min() < 0 or xx.min() < 0 or yy.max() >= TILE or xx.max() >= TILE:
            continue
        u_init_ok = np.zeros((HEADS, TILE, TILE), bool)
        u_init_ok[:, yy, xx] = np.isfinite(c_init).T
        f_unet_tile = decode_tile(unet_probs[idx].astype(np.float32), cutoffs[lead - 1], u_init_ok)
        f_unet = f_unet_tile[:, yy, xx].T
        p_unet_pts = unet_probs[idx, :, :, yy, xx].astype(np.float32)
        if p_unet_pts.shape != (len(c_rows), HEADS, BINS - 1):
            p_unet_pts = p_unet_pts.transpose(2, 0, 1)
        assert p_unet_pts.shape == (len(c_rows), HEADS, BINS - 1), p_unet_pts.shape
        f_adv = c_mot

        common = np.isfinite(c_tgt) & np.isfinite(f_r12) & np.isfinite(f_unet) & np.isfinite(f_adv)
        if common.sum() < 200:
            continue
        yt = np.where(common, c_tgt, np.nan)
        fr = np.where(common, f_r12, np.nan)
        fu = np.where(common, f_unet, np.nan)
        fa = np.where(common, f_adv, np.nan)

        stats_unet.append(echo_metrics.counts(c_rows, c_cols, yt, fu, p_unet_pts))
        stats_r12.append(echo_metrics.counts(c_rows, c_cols, yt, fr, p_r12))
        stats_adv.append(echo_metrics.counts(c_rows, c_cols, yt, fa))

        row_mu, row_mr, row_ma = [], [], []
        for k in range(3):
            mk = common[:, k]
            if mk.any():
                gt_c = np.maximum(c_tgt[mk, k], 0.0)
                row_mu.append([float(np.abs(np.maximum(f_unet[mk, k], 0.0) - gt_c).sum()), int(mk.sum())])
                row_mr.append([float(np.abs(np.maximum(f_r12[mk, k], 0.0) - gt_c).sum()), int(mk.sum())])
                row_ma.append([float(np.abs(np.maximum(f_adv[mk, k], 0.0) - gt_c).sum()), int(mk.sum())])
            else:
                row_mu.append([0.0, 0])
                row_mr.append([0.0, 0])
                row_ma.append([0.0, 0])
        mae_unet.append(row_mu)
        mae_r12.append(row_mr)
        mae_adv.append(row_ma)
        used_leads.append(lead)
        used_weeks.append(issue // 168)

    su, sr, sa = np.stack(stats_unet), np.stack(stats_r12), np.stack(stats_adv)
    mu, mr, ma = np.array(mae_unet), np.array(mae_r12), np.array(mae_adv)
    ul, uw = np.array(used_leads), np.array(used_weeks)

    def _mae_summary(m: np.ndarray, mask: np.ndarray) -> dict:
        s = m[mask].sum(0)
        return {ECHO_KEYS[k]: round(float(s[k, 0] / max(1.0, s[k, 1])), 4) for k in range(3)}

    groups_out = {}
    for gname, (lo, hi) in echo_metrics.HOURS.items():
        gm = (ul >= lo) & (ul <= hi)
        if not gm.any():
            continue
        groups_out[gname] = {
            "cases": int(gm.sum()),
            "storm_unet": echo_metrics.summarize(su[gm].sum(0)),
            "r12_track": echo_metrics.summarize(sr[gm].sum(0)),
            "advection": echo_metrics.summarize(sa[gm].sum(0)),
            "mae_dbz": {
                "storm_unet": _mae_summary(mu, gm),
                "r12_track": _mae_summary(mr, gm),
                "advection": _mae_summary(ma, gm),
            },
            "ci95_unet_minus_r12": {
                ECHO_KEYS[hi_k]: {
                    "20_csi": _bootstrap_diff(su[gm], sr[gm], uw[gm], "csi", hi_k, 1),
                    "20_fss": _bootstrap_diff(su[gm], sr[gm], uw[gm], "fss", hi_k, 1),
                    "35_csi": _bootstrap_diff(su[gm], sr[gm], uw[gm], "csi", hi_k, 2),
                    "35_fss": _bootstrap_diff(su[gm], sr[gm], uw[gm], "fss", hi_k, 2),
                }
                for hi_k in range(3)
            },
        }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": sha(sel_path),
        "r12_track_cutoffs_sha256": sha(TRACK_DIR / "cutoffs.npy"),
        "matched_cases": int(len(ul)),
        "weeks": int(len(np.unique(uw))),
        "cpu_ms_per_tile_2members": round(cpu_ms_per_tile, 2),
        "groups": groups_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote 2026 verification report: %s (%d matched cases, %d weeks)", out, report["matched_cases"], report["weeks"])
    for gname in ("1-3", "4-6", "7-12", "1-12"):
        g = groups_out[gname]
        for thr in ("20", "35"):
            u = g["storm_unet"]["reflectivity"][thr]
            r = g["r12_track"]["reflectivity"][thr]
            a = g["advection"]["reflectivity"][thr]
            LOG.info(
                "F%s comp %sdBZ: CSI unet=%.4f r12=%.4f adv=%.4f | FSS33 unet=%.4f r12=%.4f adv=%.4f | Brier unet=%.5f r12=%.5f | bias unet=%.2f r12=%.2f",
                gname, thr, u["csi"], r["csi"], a["csi"], u["fss_33km"], r["fss_33km"], a["fss_33km"], u["brier"], r["brier"], u["bias"], r["bias"],
            )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_cache = sub.add_parser("cache")
    p_cache.add_argument("--split", choices=("train", "development", "check", "all"), default="all")
    p_train = sub.add_parser("train")
    p_train.add_argument("--steps", type=int, default=4200)
    p_train.add_argument("--batch", type=int, default=16)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = parser.parse_args()

    if args.cmd == "cache":
        if args.split in ("train", "all"):
            build_split("train", [1, 2, 3, 4, 5])
        if args.split in ("development", "all"):
            build_split("development", [1, 2, 3, 4])
        if args.split in ("check", "all"):
            build_split("check", [1, 2, 3, 4, 5, 6])
    elif args.cmd == "train":
        tr = TileStore(CACHE_DIR / "train")
        dv = TileStore(CACHE_DIR / "development")
        train_member(1, 32, 31415, args.steps, args.batch, 1.5e-3, 0.06, tr, dv)
        train_member(2, 40, 27182, args.steps, args.batch, 1.2e-3, 0.10, tr, dv)
    elif args.cmd == "freeze":
        freeze_selection()
    elif args.cmd == "verify":
        verify_2026()


if __name__ == "__main__":
    main()
