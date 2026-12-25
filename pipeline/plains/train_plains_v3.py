"""Train, freeze & verify PlainsNet-v3 (scratch v2a backbone + joint NDBC ocean buoy attention).

Key lesson from v3_buoy_graft:
  - Post-hoc grafting onto an already-converged fart-conus-v2a barely moved (m1 picked step 0,
    m2/m3 picked Stage B step 1) because v2a had already converged on 2020-2024.
  - Real buoy/synoptic gains require training JOINTLY from step 0.
  - PlainsNet-v3 keeps 100% of v2a's proven PlainsNet architecture (depth/dropout/upstream/
    adaptive/evolve across all 3 diverse members) AND trains BuoyGraftAdapter end-to-end from
    step 0 with small Xavier output projections, EMA weights, cosine LR, and outage dropout.

Strict chronology:
  - Train  : 2020-01-05 .. 2024-12-31 (live NDBC buoy era, zero future leakage)
  - Dev    : 2025-01-01 .. 2025-12-31 (EMA vs raw checkpoint selection)
  - Test   : 288 identical 2026 starts across 1,080 ASOS + 128 independent rural USCRN +
             buoy ON/OFF ablation with 50-week block-bootstrap 95% CIs vs live fart-conus-v2a.

Observation-only: zero HRRR/NWP/reanalysis/USCRN in training or selection.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoy_graft import VERSION as GRAFT_VERSION, BuoyGraftedPlainsNet
from .coverage import HORIZON
from .network import Batch, PlainsNet, batch
from .observations import instant
from .records import History, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_buoy_graft import _combine_ensemble, _to_device, _validate
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import (
    GAUGE_QC,
    VALID_LEADS,
    build,
    components,
    event6,
    lead_sample,
    parse_date,
    temperature_normals,
    training_surface,
    upper_history,
)
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v3_plains_joint"
V3_VERSION = "plains-v3-joint-buoy-1"

# Exact architectural diversity matching fart-conus-v2a members 1-3.
MEMBER_SPECS = (
    {"member": 1, "depth": 3, "dropout": 0.130, "upstream": True, "adaptive": False, "evolve": False, "seed": 31011, "lr": 1.6e-3},
    {"member": 2, "depth": 3, "dropout": 0.125, "upstream": True, "adaptive": True, "evolve": False, "seed": 32022, "lr": 1.5e-3},
    {"member": 3, "depth": 2, "dropout": 0.120, "upstream": True, "adaptive": True, "evolve": True, "seed": 33033, "lr": 1.4e-3},
)


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _init_nonzero_buoy_heads(model: BuoyGraftedPlainsNet) -> None:
    """Use small Xavier init on buoy residual heads so gradients flow from step 0."""
    for layer in (model.adapter.out_surface, model.adapter.out_air):
        nn.init.xavier_uniform_(layer.weight, gain=0.05)
        nn.init.zeros_(layer.bias)


def save_v3_checkpoint(model: BuoyGraftedPlainsNet, path: Path, meta: dict) -> None:
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "version": V3_VERSION,
            "graft_version": GRAFT_VERSION,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta,
        },
        tmp,
    )
    tmp.replace(path)


def load_v3_checkpoint(
    path: Path, normals: np.ndarray, coords: np.ndarray, radios: np.ndarray, device: str | torch.device = "cpu"
) -> tuple[BuoyGraftedPlainsNet, dict]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj.get("version") != V3_VERSION:
        raise ValueError(f"Unexpected v3 checkpoint version: {obj.get('version')}")
    meta = obj["meta"]
    base = build(
        normals,
        depth=int(meta["depth"]),
        dropout=float(meta["dropout"]),
        upstream=bool(meta["upstream"]),
        adaptive=bool(meta["adaptive"]),
        evolve=bool(meta["evolve"]),
    )
    model = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.0)
    model.load_state_dict(obj["state"], strict=True)
    return model.to(device).eval().requires_grad_(False), meta


def _update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema.buffers(), model.buffers()):
            eb.copy_(mb)


def train_member(spec: dict, steps: int, batch_size: int = 8, queries: int = 64, ema_decay: float = 0.9985) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    member = int(spec["member"])
    seed = int(spec["seed"])
    lr = float(spec["lr"])
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    sites = catalog()
    surf_sites = sites["surface"]
    coords = coordinates(surf_sites)
    radios = coordinates(sites["balloons"])
    q_all = target_ids(surf_sites)
    prob = np.array([2.4 if surf_sites[i]["asos"] else 1.0 for i in q_all], dtype=np.float64)
    prob /= prob.sum()

    start_h = parse_date("2020-01-05")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    hist = History(start_h - 72, training_surface(start_h - 72, end_h - 1), upper_history(start_h - 72, end_h - 1))
    tr_slice = hist.surface[72 : split_h - start_h + 72]
    normals = temperature_normals(tr_slice, start_h, coords)
    np.save(OUT_ROOT / "normals.npy", normals.astype(np.float32))

    buoy_obs, buoy_first = _load_buoy_range(2020, 2025)
    tail = HORIZON + 24
    train_pool = np.arange(start_h, split_h - tail)
    coverage = np.isfinite(tr_slice[:, : min(72, tr_slice.shape[1]), 0]).sum(-1)
    # align coverage safely with train_pool length
    n_pool = min(len(train_pool), len(coverage))
    train_pool = train_pool[:n_pool][coverage[:n_pool] >= 35]
    val_hours = np.linspace(split_h + 48, end_h - tail, 192, dtype=np.int64)

    base = build(
        normals,
        depth=int(spec["depth"]),
        dropout=float(spec["dropout"]),
        upstream=bool(spec["upstream"]),
        adaptive=bool(spec["adaptive"]),
        evolve=bool(spec["evolve"]),
    )
    model = BuoyGraftedPlainsNet(base, coords, radios, buoy_dropout=0.15)
    _init_nonzero_buoy_heads(model)
    model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info(
        "PlainsNet-v3 m%d init (params=%d, depth=%d, adapt=%s, evolve=%s, train_starts=%d, device=%s)",
        member, n_params, spec["depth"], spec["adaptive"], spec["evolve"], len(train_pool), device,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025, betas=(0.9, 0.98))
    ckpt = OUT_ROOT / f"member-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step, best_tag = float("inf"), 0, "raw"
    check_every = max(500, steps // 16)
    t0 = time.time()
    last_s = 0.0

    for step in range(1, steps + 1):
        thermal_backoff(last_s)
        ts = time.time()
        h = rng.choice(train_pool, size=batch_size, replace=False)
        q = rng.choice(q_all, size=min(queries, len(q_all)), replace=False, p=prob)
        leads = lead_sample(rng, batch_size)
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, leads), device)
        qt = torch.from_numpy(q).to(device)
        truth_np, prof_np = hist.labels(h, leads, q)
        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(event6(hist, h, leads, q)).to(device)

        warm = min(1.0, step / max(1, steps // 12))
        cos = 0.06 + 0.47 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        model.train()
        opt.zero_grad(set_to_none=True)
        f, a = model(bat, bseq, qt)
        loss = components(f, truth, a, prof, w6, bat.leads).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        _update_ema(ema, model, ema_decay if step > 400 else 0.96)
        last_s = time.time() - ts

        if step == 1 or step % check_every == 0 or step == steps:
            v_raw = _validate(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            v_ema = _validate(ema, hist, buoy_obs, buoy_first, val_hours, q_all, device)
            cand_v, cand_net, tag = (v_ema, ema, "ema") if v_ema["loss"] <= v_raw["loss"] else (v_raw, model, "raw")
            with log_path.open("a") as fh:
                fh.write(json.dumps({
                    "member": member, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 4),
                    "val_raw": round(v_raw["loss"], 4), "val_ema": round(v_ema["loss"], 4),
                    "tag": tag, "temp_mae": cand_v["temp_mae"], "pressure_mae": cand_v["pressure_mae"],
                    "elapsed_s": round(time.time() - t0, 1),
                }) + "\n")
            if cand_v["loss"] < best_loss:
                best_loss, best_step, best_tag = cand_v["loss"], step, tag
                save_v3_checkpoint(cand_net, ckpt, {
                    **spec,
                    "params": n_params,
                    "gauge_qc": GAUGE_QC,
                    "best_step": best_step,
                    "best_tag": best_tag,
                    "steps": steps,
                    "best_val_loss": best_loss,
                    "best_val_temp": cand_v["temp_mae"],
                    "best_val_pressure": cand_v["pressure_mae"],
                    "start": int(start_h),
                    "split": int(split_h),
                    "end": int(end_h),
                    "trained_utc": datetime.now(UTC).isoformat(),
                })
            LOG.info(
                "v3 m%d %d/%d raw=%.4f ema=%.4f best=%.4f@%d(%s) T24/48=%.3f/%.3f P24/48=%.3f/%.3f (%.1fs)",
                member, step, steps, v_raw["loss"], v_ema["loss"], best_loss, best_step, best_tag,
                cand_v["temp_mae"][5], cand_v["temp_mae"][9], cand_v["pressure_mae"][5], cand_v["pressure_mae"][9],
                time.time() - t0,
            )
    return ckpt


def freeze_selection() -> Path:
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    normals = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    files, metas = {"normals.npy": _sha(OUT_ROOT / "normals.npy")}, []
    for m in (1, 2, 3):
        p = OUT_ROOT / f"member-{m}.pt"
        _, meta = load_v3_checkpoint(p, normals, coords, radios, "cpu")
        assert meta["split"] <= parse_date("2025-01-01")
        files[p.name] = _sha(p)
        metas.append(meta)
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "PlainsNet-v3-JointBuoy",
        "files": files,
        "source_sha256": {
            "buoy_graft.py": _sha(Path(__file__).with_name("buoy_graft.py")),
            "train_plains_v3.py": _sha(Path(__file__)),
        },
        "members": metas,
        "chronology": "train=2020-2024 (scratch joint buoys), dev=2025, test=2026 ASOS+USCRN (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN PlainsNet-v3 selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def verify_2026() -> Path:
    from .forecast import Forecaster, constrain
    from .interpolation import Analysis
    from .verify_reference import reference

    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen v3 artifact changed: {fn}")

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    normals = np.load(OUT_ROOT / "normals.npy", allow_pickle=False)
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    members = [load_v3_checkpoint(OUT_ROOT / f"member-{m}.pt", normals, coords, radios, device)[0] for m in (1, 2, 3)]
    v2a = Forecaster([RELEASE_V2A / f"member-{m}.pt" for m in (1, 2, 3)])
    terrain = np.load(RELEASE_V2A / "terrain.npy", allow_pickle=False)

    cl = np.load(BLEND_DIR / "core_loss.npz", allow_pickle=False)
    issues = cl["issues"].astype(np.int64)
    hist = History.load(int(issues.min()) - 72, int(issues.max()) + HORIZON + 24)
    buoy_obs, buoy_first = _load_buoy_range(2025, 2026)

    t_start = int(issues.min())
    t_end = int(issues.max()) + int(EVAL_LEADS.max()) + 1
    uscrn_sites, uscrn_obs = reference(t_start, t_end)
    uscrn_grid = Analysis(v2a.ids, station_pixels(uscrn_sites, np.arange(len(uscrn_sites))), upper=False)

    n_i, n_l, n_u = len(issues), len(EVAL_LEADS), len(uscrn_sites)
    names = [k for k, _ in FIELDS_MAP] + ["pop_brier"]

    def _blank(keys: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {k: (np.zeros((n_i, n_l), np.float64), np.zeros((n_i, n_l), np.int64)) for k in keys}

    a_on, a_off, a_v2a = _blank(names), _blank(names), _blank(names)
    u_on, u_off, u_v2a = _blank(["temp_f", "pop_brier"]), _blank(["temp_f", "pop_brier"]), _blank(["temp_f", "pop_brier"])

    def _proj_uscrn(arr: np.ndarray, h: np.ndarray) -> np.ndarray:
        valid = (h[:, None] + EVAL_LEADS).ravel()
        px = uscrn_grid.surface(arr.reshape(-1, len(v2a.ids), arr.shape[-1]), valid, terrain)
        return constrain(px.reshape(len(h), n_l, n_u, -1))

    t0 = time.time()
    with torch.inference_mode():
        for i in range(0, n_i, 8):
            sl = slice(i, min(i + 8, n_i))
            h = issues[sl]
            win = hist.inputs(h)
            b_on = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            b_off = torch.full_like(b_on, float("nan"))
            bat = _to_device(batch(win, EVAL_LEADS), device)

            p_on = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in members])
            p_off = _combine_ensemble([m(bat, b_off, qt)[0].cpu().numpy() for m in members])
            p_ref, _ = v2a.predict(win, EVAL_LEADS)

            truth, _ = hist.labels(h, EVAL_LEADS, q_all)
            for store, pred in ((a_on, p_on), (a_off, p_off), (a_v2a, p_ref)):
                for li in range(n_l):
                    for k, col in FIELDS_MAP:
                        ok = np.isfinite(truth[:, li, :, col])
                        if ok.any():
                            store[k][0][sl, li] = (np.abs(pred[:, li, :, col] - np.nan_to_num(truth[:, li, :, col])) * ok).sum(-1)
                            store[k][1][sl, li] = ok.sum(-1)
                    r = truth[:, li, :, 8]
                    okr = np.isfinite(r)
                    if okr.any():
                        yb = (np.nan_to_num(r) >= 0.01).astype(np.float32)
                        store["pop_brier"][0][sl, li] = ((pred[:, li, :, 10] - yb) ** 2 * okr).sum(-1)
                        store["pop_brier"][1][sl, li] = okr.sum(-1)

            y_u = uscrn_obs[h[:, None] + EVAL_LEADS - t_start]
            for store, pred in ((u_on, _proj_uscrn(p_on, h)), (u_off, _proj_uscrn(p_off, h)), (u_v2a, _proj_uscrn(p_ref, h))):
                for li in range(n_l):
                    tg = y_u[:, li, :, 0]
                    okt = np.isfinite(tg)
                    if okt.any():
                        store["temp_f"][0][sl, li] = (np.abs(pred[:, li, :, 0] - np.nan_to_num(tg)) * okt).sum(-1)
                        store["temp_f"][1][sl, li] = okt.sum(-1)
                    rg = y_u[:, li, :, 1]
                    okr = np.isfinite(rg)
                    if okr.any():
                        yb = (np.nan_to_num(rg) >= 0.01).astype(np.float32)
                        store["pop_brier"][0][sl, li] = ((pred[:, li, :, 10] - yb) ** 2 * okr).sum(-1)
                        store["pop_brier"][1][sl, li] = okr.sum(-1)
            if (i // 8) % 10 == 0:
                LOG.info("Verified %d/%d 2026 starts (%.1fs)", sl.stop, n_i, time.time() - t0)

    weeks = issues // 168

    def _summarize(s_on: dict, s_off: dict, s_ref: dict, keys: list[str]) -> dict:
        out = {}
        for li, lead in enumerate(EVAL_LEADS):
            row = {}
            for k in keys:
                e1, c1 = s_on[k][0][:, li], s_on[k][1][:, li]
                e0, c0 = s_off[k][0][:, li], s_off[k][1][:, li]
                er, cr = s_ref[k][0][:, li], s_ref[k][1][:, li]
                row[k] = {
                    "pairs": int(c1.sum()),
                    "v3": round(float(e1.sum() / max(1, c1.sum())), 5),
                    "v3_no_buoys": round(float(e0.sum() / max(1, c0.sum())), 5),
                    "v2a_core": round(float(er.sum() / max(1, cr.sum())), 5),
                    "ci95_v3_minus_v2a": _bootstrap_mae_diff(e1 - er, c1, weeks),
                    "ci95_buoy_effect": _bootstrap_mae_diff(e1 - e0, c1, weeks),
                }
            out[str(int(lead))] = row
        return out

    asos_out = _summarize(a_on, a_off, a_v2a, names)
    uscrn_out = _summarize(u_on, u_off, u_v2a, ["temp_f", "pop_brier"])
    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "starts": int(n_i),
        "weeks": int(len(np.unique(weeks))),
        "uscrn_stations": int(n_u),
        "first_issue": instant(int(issues.min())).isoformat(),
        "last_issue": instant(int(issues.max())).isoformat(),
        "asos": asos_out,
        "uscrn": uscrn_out,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    for l in ("1", "6", "12", "24", "36", "48", "60"):
        ta, pa = asos_out[l]["temp_f"], asos_out[l]["pressure_hpa"]
        tu = uscrn_out[l]["temp_f"]
        LOG.info(
            "F%02d ASOS T %.3f (nb %.3f) vs v2a %.3f %s | P %.3f vs %.3f | USCRN T %.3f vs %.3f %s",
            int(l), ta["v3"], ta["v3_no_buoys"], ta["v2a_core"], ta["ci95_v3_minus_v2a"],
            pa["v3"], pa["v2a_core"], tu["v3"], tu["v2a_core"], tu["ci95_v3_minus_v2a"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps", type=int, default=16000)
    pt.add_argument("--batch", type=int, default=8)
    pt.add_argument("--queries", type=int, default=64)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        for spec in MEMBER_SPECS:
            train_member(spec, args.steps, args.batch, args.queries)
    elif args.cmd == "freeze":
        freeze_selection()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
