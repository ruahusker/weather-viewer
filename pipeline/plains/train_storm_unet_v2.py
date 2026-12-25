"""Multi-site F04-12 specialist StormUNet-v2 training, freeze & 4,084-case 2026 audit.

Key lessons from Track 2 v1 audit:
  1. Scaling data diversity matters: combine pre-2025 F04-12 tiles from BOTH
     spatial-v1/train/site-1..5 AND storm_growth/v1 (paired with radar_archive/
     radar_overnight) -> ~100+ unique CONUS NEXRAD sites instead of 5 sites.
  2. Pure (untracked) StormUNet outperforms StormUNet + pixelwise bounded-advection-v2
     because the 2D CNN already receives optical-flow advected radar tiles as input.
  3. Keep frozen r12 (fart-echo-12-track-v1) on F01-03 (exact tie, zero CPU cost),
     and train/calibrate StormUNet-v2 specifically as an F04-12 specialist with EMA
     weights, tighter bias band [0.75, 1.25], and CSI dev selection.

Chronology:
  - Train : pre-2025 ONLY (max_day < 20250101)
  - Dev   : 2025 spatial-v1/development (F04-12 subset) -> EMA ckpt + cutoffs
  - Test  : 2026 spatial-v1/check (1,742) + disjoint echo-audit-v2a/v2b (2,342)
Observation-only: zero HRRR/NWP inputs.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import echo_metrics
from .accelerator import thermal_backoff, training_device
from .coverage import ROOT
from .radar_history import OVERNIGHT, TILES as RADAR_TILES
from .storm_cases import ARCHIVE as V1_ARCHIVE, CONTEXT, sha
from .storm_features import ECHO_KEYS, STORM_LEADS
from .storm_model import BINS, HEADS, LEVELS, read_cuts, read_models
from .storm_spatial import BASE as SPATIAL_BASE
from .storm_track import Tracked
from .storm_unet import (
    SPATIAL_CHANNELS,
    TILE,
    StormUNet,
    decode_tile,
    load_checkpoint,
    probs_from_logits,
    save_checkpoint,
    tile_exceedance_loss,
)
from .storm_unet_track import (
    AUDIT_BASE,
    _index_cases,
    _load_audit_cohort,
    _mae_list,
    _precompute_from_store,
    _score_items,
    _summarize_counts,
)
from .train_storm_unet import (
    TRACK_DIR,
    TileStore,
    _build_one_tile,
    _load_context,
    _predict_store,
    build_split,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p1_storm_unet_v2"
CACHE_DIR = OUT_ROOT / "tiles"
F4_12 = tuple(range(4, 13))


def _resolve_v1_base_dir(day: int, site: str) -> Path | None:
    name = f"{day}_{site}.npz"
    for d in (RADAR_TILES, OVERNIGHT):
        if (d / name).is_file():
            return d
    return None


def _build_f4_12_train_cache() -> Path:
    sdir_out = CACHE_DIR / "train_f4_12"
    meta_file = sdir_out / "meta.json"
    if meta_file.is_file():
        LOG.info("Tile cache %s already exists", sdir_out)
        return sdir_out
    sdir_out.mkdir(parents=True, exist_ok=True)
    ctx = _load_context()

    # Gather pre-2025 F04-12 candidates from spatial-v1/train AND storm_growth/v1!
    jobs: list[tuple[Path, Path]] = []
    seen_keys: set[tuple[int, str]] = set()
    for rank in range(1, 6):
        bd = SPATIAL_BASE / "train" / f"site-{rank}"
        vdir, bdir = bd / "volume", bd / "base"
        if not vdir.is_dir():
            continue
        for vp in sorted(vdir.glob("*.npz")):
            day = int(vp.stem)
            if day >= 20250101:
                continue
            try:
                with np.load(vp, allow_pickle=False) as z:
                    m = json.loads(str(z["meta"]))
                    lead = int(m["lead"])
                    site = str(m["site"])
            except Exception:
                continue
            if lead in F4_12:
                jobs.append((vp, bdir))
                seen_keys.add((day, site))

    n_spatial = len(jobs)
    for vp in sorted(V1_ARCHIVE.glob("*.npz")):
        day = int(vp.stem)
        if day >= 20250101:
            continue
        try:
            with np.load(vp, allow_pickle=False) as z:
                m = json.loads(str(z["meta"]))
                lead = int(m["lead"])
                site = str(m["site"])
        except Exception:
            continue
        if lead not in F4_12 or (day, site) in seen_keys:
            continue
        bd = _resolve_v1_base_dir(day, site)
        if bd is not None:
            jobs.append((vp, bd))
            seen_keys.add((day, site))

    n_max = len(jobs)
    LOG.info("Building multi-site F04-12 train cache: %d candidates (%d spatial + %d v1 extra)",
             n_max, n_spatial, n_max - n_spatial)
    x_mm = np.lib.format.open_memmap(sdir_out / "x.tmp.npy", mode="w+", dtype=np.float16, shape=(n_max, SPATIAL_CHANNELS, TILE, TILE))
    y_mm = np.lib.format.open_memmap(sdir_out / "y.tmp.npy", mode="w+", dtype=np.float16, shape=(n_max, HEADS, TILE, TILE))
    v_mm = np.lib.format.open_memmap(sdir_out / "valid.tmp.npy", mode="w+", dtype=np.bool_, shape=(n_max, HEADS, TILE, TILE))
    envs, tfeats, days, issues, leads, sites, r0s, c0s, has_abi = [], [], [], [], [], [], [], [], []
    kept = 0
    t0 = time.time()
    for i, (vp, bdir) in enumerate(jobs):
        rec = _build_one_tile(vp, bdir, *ctx)
        if rec is None or rec["day"] >= 20250101 or rec["lead"] not in F4_12:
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
        if (i + 1) % 600 == 0 or (i + 1) == n_max:
            LOG.info("train_f4_12 %d/%d kept=%d (%.1fs)", i + 1, n_max, kept, time.time() - t0)

    del x_mm, y_mm, v_mm
    for name, src in (("x", "x.tmp.npy"), ("y", "y.tmp.npy"), ("valid", "valid.tmp.npy")):
        sp, dp = sdir_out / src, sdir_out / f"{name}.npy"
        if kept == n_max:
            sp.replace(dp)
        else:
            arr = np.load(sp, mmap_mode="r")
            np.save(dp, arr[:kept])
            del arr
            sp.unlink()
    np.save(sdir_out / "env.npy", np.stack(envs).astype(np.float32))
    np.save(sdir_out / "tfeat.npy", np.stack(tfeats).astype(np.float32))
    meta = {
        "split": "train_f4_12", "count": kept, "candidates": n_max,
        "unique_sites": len(set(sites)), "has_abi": int(sum(has_abi)),
        "day": days, "issue": issues, "lead": leads, "site": sites,
        "r0": r0s, "c0": c0s, "min_day": int(min(days)), "max_day": int(max(days)),
    }
    meta_file.write_text(json.dumps(meta))
    LOG.info("Cached train_f4_12: %d tiles across %d unique sites (ABI=%d, days=[%d,%d], %.1fs)",
             kept, meta["unique_sites"], meta["has_abi"], meta["min_day"], meta["max_day"], time.time() - t0)
    return sdir_out


def build_caches() -> None:
    import pipeline.plains.train_storm_unet as tsu

    orig = tsu.CACHE_DIR
    tsu.CACHE_DIR = CACHE_DIR
    try:
        _build_f4_12_train_cache()
        build_split("development", [1, 2, 3, 4])
        build_split("check", [1, 2, 3, 4, 5, 6])
    finally:
        tsu.CACHE_DIR = orig


def _eval_loss_leads(model: StormUNet, dv: TileStore, dev_idx: np.ndarray, device: torch.device, batch_size: int = 32) -> float:
    model.eval()
    total, weight = 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(dev_idx), batch_size):
            pick = dev_idx[i : i + batch_size]
            xb, eb, tb, yb, vb = dv.batch(pick, device)
            loss = tile_exceedance_loss(model(xb, eb, tb), yb, vb)
            total += float(loss) * len(pick)
            weight += len(pick)
    return total / max(1, weight)


def _update_ema(ema: StormUNet, model: StormUNet, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def train_member(
    member: int, width: int, seed: int, steps: int, batch_size: int, lr: float, dropout: float,
    tr: TileStore, dv: TileStore, dv_idx: np.ndarray, ema_decay: float = 0.998,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    model = StormUNet(base_width=width, dropout=dropout)
    model.env_center.copy_(torch.from_numpy(tr.env.mean(0)))
    model.env_scale.copy_(torch.from_numpy(1.0 / np.maximum(tr.env.std(0), 1.0e-3)))
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5.0e-4)
    ckpt = OUT_ROOT / f"network-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(500, steps // 16)
    t0 = time.time()
    last_s = 0.0

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        idx = rng.integers(0, tr.n, size=batch_size)
        xb, eb, tb, yb, vb = tr.batch(idx, device)

        # Random 90-degree flips (horizontal/vertical augmentation for spatial diversity? No —
        # advection u/v vectors and wind components are oriented! Only skip flips to preserve physics.)
        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.05 + 0.475 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        loss = tile_exceedance_loss(model(xb, eb, tb), yb, vb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, ema_decay if step > 200 else 0.95)
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            d_raw = _eval_loss_leads(model, dv, dv_idx, device)
            d_ema = _eval_loss_leads(ema, dv, dv_idx, device)
            cand_loss = min(d_raw, d_ema)
            cand_net = ema if d_ema <= d_raw else model
            tag = "ema" if d_ema <= d_raw else "raw"
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "width": width, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 5),
                    "dev_raw": round(d_raw, 5), "dev_ema": round(d_ema, 5),
                    "best_tag": tag, "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            if cand_loss < best_loss:
                best_loss, best_step = cand_loss, step
                save_checkpoint(cand_net, ckpt, {
                    "member": member, "width": width, "seed": seed, "ema_tag": tag,
                    "best_step": best_step, "steps": steps, "best_dev_loss": best_loss,
                    "train_tiles": tr.n, "dev_f4_12_tiles": len(dv_idx),
                    "train_max_day": int(tr.day.max()), "dev_max_day": int(dv.day.max()),
                    "device": str(device), "trained_utc": datetime.now(UTC).isoformat(),
                })
            LOG.info(
                "unet-v2 m%d %d/%d train=%.4f raw=%.4f ema=%.4f best=%.4f@%d(%s) (%.1fs)",
                member, step, steps, float(loss.detach()), d_raw, d_ema, best_loss, best_step, tag, time.time() - t0,
            )
    return ckpt


def freeze_selection() -> Path:
    device = training_device()
    c1, c2 = OUT_ROOT / "network-1.pt", OUT_ROOT / "network-2.pt"
    models = [load_checkpoint(p, device)[0] for p in (c1, c2)]
    metas = [load_checkpoint(p, "cpu")[1] for p in (c1, c2)]
    assert metas[0]["train_max_day"] < 20250101 and metas[1]["train_max_day"] < 20250101

    dv = TileStore(CACHE_DIR / "development")
    assert int(dv.day.max()) < 20260101
    LOG.info("Calibrating F04-12 cutoffs strictly on 2025 dev (tight bias [0.75, 1.25], CSI)...")
    probs = _predict_store(models, dv, device)
    cutoffs = np.full((len(STORM_LEADS), HEADS, BINS - 1), 0.35, dtype=np.float32)
    grid = np.linspace(0.06, 0.78, 37, dtype=np.float32)
    y_all = np.array(dv.y)
    v_all = np.array(dv.valid)

    for li, lead in enumerate(STORM_LEADS):
        if lead not in F4_12:
            continue
        sel = dv.lead == lead
        if not sel.any():
            continue
        p_l, y_l, v_l = probs[sel], y_all[sel], v_all[sel]
        for h_i in range(HEADS):
            mask = v_l[:, h_i]
            if mask.sum() < 500:
                continue
            gt = y_l[:, h_i][mask].astype(np.float32)
            pr = p_l[:, h_i].transpose(1, 0, 2, 3)[:, mask].astype(np.float32)
            for t_i, lvl in enumerate(LEVELS):
                yb = gt >= lvl
                obs_n = int(yb.sum())
                if obs_n < 25:
                    cutoffs[li, h_i, t_i] = float(cutoffs[li, h_i, t_i - 1]) if t_i > 0 else 0.42
                    continue
                pv = pr[t_i]
                best_sc, best_c = -1.0, 0.38
                for c in grid:
                    pred = pv >= c
                    fcst_n = int(pred.sum())
                    bias = fcst_n / obs_n
                    if not (0.75 <= bias <= 1.25):
                        continue
                    hit = int((pred & yb).sum())
                    csi = hit / max(1, obs_n + fcst_n - hit)
                    if csi > best_sc:
                        best_sc, best_c = csi, float(c)
                if best_sc < 0:
                    q = max(0.0, min(1.0, 1.0 - obs_n / len(yb)))
                    best_c = float(np.clip(np.quantile(pv, q), 0.06, 0.85))
                cutoffs[li, h_i, t_i] = best_c

    cut_path = OUT_ROOT / "cutoffs.npy"
    np.save(cut_path, np.clip(cutoffs, 0.04, 0.92).astype(np.float32))
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "StormUNet-v2-F4-12-specialist",
        "detail": None,
        "use_hybrid_early": True,
        "files": {fn: sha(OUT_ROOT / fn) for fn in ("network-1.pt", "network-2.pt", "cutoffs.npy")},
        "source_sha256": {
            "storm_unet.py": sha(Path(__file__).with_name("storm_unet.py")),
            "train_storm_unet_v2.py": sha(Path(__file__)),
        },
        "members": metas,
        "chronology": "train<=2024 (spatial-v1 + v1 multi-site F04-12), dev=2025, test=2026 spatial_check + echo-audit-v2a/v2b",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN StormUNet-v2 selection.json SHA-256: %s", sha(sel_path))
    return sel_path


def _check_v2_gates(groups: dict) -> dict:
    def _d(b: str, thr: str, m: str) -> float:
        return (groups[b]["storm_unet_track"]["reflectivity"][thr][m] or 0.0) - (groups[b]["r12_track"]["reflectivity"][thr][m] or 0.0)

    def _bias(b: str, thr: str) -> float:
        return groups[b]["storm_unet_track"]["reflectivity"][thr]["bias"] or 0.0

    checks = {
        "f4_6_comp20_csi_ge_m005": _d("4-6", "20", "csi") >= -0.005,
        "f4_6_comp35_csi_ge_m005": _d("4-6", "35", "csi") >= -0.005,
        "f4_6_comp20_fss_ge_m005": _d("4-6", "20", "fss_33km") >= -0.005,
        "f4_6_comp35_fss_ge_m005": _d("4-6", "35", "fss_33km") >= -0.005,
        "f7_12_comp20_csi_gt_r12": _d("7-12", "20", "csi") > 0,
        "f7_12_comp35_csi_gt_r12": _d("7-12", "35", "csi") > 0,
        "f7_12_comp20_fss_gt_r12": _d("7-12", "20", "fss_33km") > 0,
        "f7_12_comp35_fss_gt_r12": _d("7-12", "35", "fss_33km") > 0,
        "f1_12_comp20_csi_gt_r12": _d("1-12", "20", "csi") > 0,
        "f1_12_comp35_csi_gt_r12": _d("1-12", "35", "csi") > 0,
        "f1_12_comp20_fss_gt_r12": _d("1-12", "20", "fss_33km") > 0,
        "f1_12_comp35_fss_gt_r12": _d("1-12", "35", "fss_33km") > 0,
        "f4_12_bias_in_band": all(0.65 <= _bias(b, t) <= 1.35 for b in ("4-6", "7-12") for t in ("20", "35")),
    }
    return {"passed": all(checks.values()), "checks": checks}


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen artifact changed: {fn}")

    device = training_device()
    unet_models = [load_checkpoint(OUT_ROOT / f"network-{i}.pt", device)[0] for i in (1, 2)]
    cutoffs = np.load(OUT_ROOT / "cutoffs.npy", allow_pickle=False)
    r12_models = read_models(TRACK_DIR)
    r12_cuts = read_cuts(TRACK_DIR)
    r12_track = Tracked.load(json.loads((TRACK_DIR / "selection.json").read_text())["detail"])

    with np.load(CONTEXT, allow_pickle=False) as ctx:
        ctx_xyz = ctx["xyz"].astype(np.float32)

    chk = TileStore(CACHE_DIR / "check")
    check_cases = _index_cases(SPATIAL_BASE / "check", (1, 2, 3, 4, 5, 6))
    LOG.info("Scoring 2026 spatial-v1/check (%d tiles)...", chk.n)
    items_check = _precompute_from_store(chk, check_cases, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2a...")
    items_v2a = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2a", ctx_xyz, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    LOG.info("Scoring disjoint 2026 echo-audit-v2b...")
    items_v2b = _load_audit_cohort(AUDIT_BASE / "echo-audit-v2b", ctx_xyz, unet_models, cutoffs, r12_models, r12_cuts, r12_track, device)
    items_pooled = items_v2a + items_v2b

    cohorts_out = {}
    for cname, items in (
        ("spatial_check", items_check),
        ("echo_audit_v2a", items_v2a),
        ("echo_audit_v2b", items_v2b),
        ("echo_audit_v2_pooled", items_pooled),
    ):
        if not items:
            continue
        # Pure untracked StormUNet-v2 on F04-12 + frozen r12 on F01-03!
        sn, sr, sa, mn = _score_items(items, curve=None, use_hybrid=True)
        mr = _mae_list(items, "f_r12")
        ma = _mae_list(items, "motion")
        leads = np.array([it["lead"] for it in items])
        weeks = np.array([it["week"] for it in items])
        gr = _summarize_counts(sn, sr, sa, mn, mr, ma, leads, weeks, with_ci=True)
        gate = _check_v2_gates(gr)
        cohorts_out[cname] = {"cases": len(items), "weeks": int(len(np.unique(weeks))), "gate": gate, "groups": gr}
        LOG.info("=== %s (n=%d, weeks=%d, GATE=%s) ===", cname, len(items), len(np.unique(weeks)), gate["passed"])
        for b in ("4-6", "7-12", "1-12"):
            for thr in ("20", "35"):
                u = gr[b]["storm_unet_track"]["reflectivity"][thr]
                r = gr[b]["r12_track"]["reflectivity"][thr]
                ci = gr[b]["ci95_new_minus_r12"]["reflectivity"][f"{thr}_csi"]
                LOG.info(
                    "  F%-4s comp %sdBZ: CSI %.4f vs %.4f (CI %s) | FSS33 %.4f vs %.4f | bias %.2f vs %.2f",
                    b, thr, u["csi"], r["csi"], ci, u["fss_33km"], r["fss_33km"], u["bias"], r["bias"],
                )

    approved = all(cohorts_out[c]["gate"]["passed"] for c in ("spatial_check", "echo_audit_v2_pooled"))
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": approved,
        "selection_sha256": sha(sel_path),
        "use_hybrid_early": True,
        "detail": None,
        "all_cohorts_passed": approved,
        "cohorts": cohorts_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s (approved=%s)", out, approved)
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("cache")
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=12000)
    pt.add_argument("--batch", type=int, default=16)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "cache":
        build_caches()
    elif args.cmd == "train":
        tr = TileStore(CACHE_DIR / "train_f4_12")
        dv = TileStore(CACHE_DIR / "development")
        dv_idx = np.flatnonzero(dv.lead >= 4)
        LOG.info("Training StormUNet-v2 F04-12 specialist: train=%d dev_f4_12=%d", tr.n, len(dv_idx))
        train_member(1, 32, 41414, args.steps, args.batch, 1.2e-3, 0.08, tr, dv, dv_idx)
        train_member(2, 40, 52525, args.steps, args.batch, 1.0e-3, 0.10, tr, dv, dv_idx)
    elif args.cmd == "freeze":
        freeze_selection()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
