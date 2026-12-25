"""Train, freeze, and independently verify v3 NDBC buoy graft on fart-conus-v2a.

Loads all three proven fart-conus-v2a members intact, attaches the zero-init
BuoyGraftAdapter (exact v2a parity at step 0, exact 0 residual through F06),
trains strictly on 2020-2024 (live buoy era, split=2025-01-01):
  - Stage A (3,500 steps): freeze base_net, train adapter only (lr=8e-4)
  - Stage B (2,500 steps): unfreeze adapter + surface_head (lr=2e-4 / 4e-5)
Tracks 2025 dev loss against step-0 v2a baseline; freezes selection.json
strictly before touching 2026; verifies on identical 288 2026 starts across:
  1) 1,080 ASOS stations (v3_graft ON vs OFF vs v2a_core + 50-week CIs)
  2) 128 independent rural USCRN stations (v3_graft ON vs OFF vs v2a_core + CIs)

Observation-only: zero HRRR, NWP, reanalysis, or USCRN in training/selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .accelerator import thermal_backoff, training_device
from .archive import ROOT, catalog
from .buoy_graft import (
    BuoyGraftedPlainsNet,
    load_graft_checkpoint,
    save_graft_checkpoint,
)
from .coverage import HORIZON
from .forecast import constrain
from .interpolation import Analysis
from .network import Batch, batch
from .observations import instant
from .records import History, coordinates, target_ids
from .synoptic_net import extract_buoy_windows
from .train_synoptic import (
    BLEND_DIR,
    EVAL_LEADS,
    FIELDS_MAP,
    RELEASE_V2A,
    _bootstrap_mae_diff,
    _load_buoy_range,
)
from .training import VALID_LEADS, components, event6, lead_sample, parse_date, restore
from .verification import station_pixels

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "v3_buoy_graft"


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _to_device(b: Batch, device: torch.device) -> Batch:
    return Batch(*(t.to(device) for t in b))


@torch.inference_mode()
def _validate(
    model: BuoyGraftedPlainsNet,
    hist: History,
    buoy_obs: np.ndarray,
    buoy_first: int,
    hours: np.ndarray,
    q: np.ndarray,
    device: torch.device,
) -> dict:
    model.eval()
    qt = torch.from_numpy(q).to(device)
    losses = []
    t_e = np.zeros(len(VALID_LEADS), np.float64)
    t_c = np.zeros(len(VALID_LEADS), np.int64)
    p_e = np.zeros(len(VALID_LEADS), np.float64)
    p_c = np.zeros(len(VALID_LEADS), np.int64)
    for i in range(0, len(hours), 16):
        h = hours[i : i + 16]
        win = hist.inputs(h)
        bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
        bat = _to_device(batch(win, VALID_LEADS), device)
        f, a = model(bat, bseq, qt)
        truth_np, prof_np = hist.labels(h, VALID_LEADS, q)
        truth = torch.from_numpy(truth_np).to(device)
        prof = torch.from_numpy(prof_np).to(device)
        w6 = torch.from_numpy(event6(hist, h, VALID_LEADS[None, :], q)).to(device)
        comp = components(f, truth, a, prof, w6, bat.leads)
        losses.append(float(comp.sum()) * len(h))
        fn = f.cpu().numpy()
        tn = truth.cpu().numpy()
        for li in range(len(VALID_LEADS)):
            for idx, (es, cs) in ((0, (t_e, t_c)), (6, (p_e, p_c))):
                ok = np.isfinite(tn[:, li, :, idx])
                if ok.any():
                    es[li] += float(np.abs(fn[:, li, :, idx][ok] - tn[:, li, :, idx][ok]).sum())
                    cs[li] += int(ok.sum())
    return {
        "loss": sum(losses) / max(1, len(hours)),
        "temp_mae": [round(float(e / max(1, c)), 4) for e, c in zip(t_e, t_c)],
        "pressure_mae": [round(float(e / max(1, c)), 4) for e, c in zip(p_e, p_c)],
    }


def train_member(member: int, seed: int, steps_a: int, steps_b: int, batch_size: int = 8, queries: int = 64) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])

    base_path = RELEASE_V2A / f"member-{member}.pt"
    base_net, base_meta = restore(base_path)
    model = BuoyGraftedPlainsNet(base_net, coords, radios, buoy_dropout=0.15).to(device)
    n_adapt = sum(p.numel() for p in model.adapter.parameters())
    LOG.info("Grafted v2a m%d (adapter params=%d, base split=%d)", member, n_adapt, base_meta.get("split", 0))

    start_h = parse_date("2020-01-05")
    split_h = parse_date("2025-01-01")
    end_h = parse_date("2026-01-01")
    hist = History.load(start_h - 72, end_h - 1)
    buoy_obs, buoy_first = _load_buoy_range(2020, 2025)
    train_pool = np.arange(start_h, split_h - HORIZON - 24)
    val_hours = np.linspace(split_h + 48, end_h - HORIZON - 24, 192, dtype=np.int64)

    # Step 0 MUST reproduce exact v2a dev loss!
    base_val = _validate(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
    best_loss, best_step, best_stage = base_val["loss"], 0, "base"
    ckpt = OUT_ROOT / f"graft-{member}.pt"
    save_graft_checkpoint(model, ckpt, {
        "member": member, "base_sha256": _sha(base_path), "adapter_params": n_adapt,
        "best_stage": "base", "best_step": 0, "base_val_loss": base_val["loss"],
        "best_val_loss": base_val["loss"], "base_val_temp": base_val["temp_mae"],
        "split": int(split_h), "end": int(end_h),
    })
    LOG.info("m%d step 0 (exact v2a): val=%.4f T24/T48=%.3f/%.3f P24/P48=%.3f/%.3f",
             member, base_val["loss"], base_val["temp_mae"][5], base_val["temp_mae"][9],
             base_val["pressure_mae"][5], base_val["pressure_mae"][9])

    log_path = OUT_ROOT / "scores.jsonl"
    t0 = time.time()

    def _run_stage(stage_name: str, steps: int, opt: torch.optim.Optimizer, lrs: list[float]) -> None:
        nonlocal best_loss, best_step, best_stage
        if steps <= 0:
            return
        check_every = max(250, steps // 7)
        last_s = 0.0
        for step in range(1, steps + 1):
            thermal_backoff(last_s)
            ts = time.time()
            h = rng.choice(train_pool, size=batch_size, replace=False)
            q = rng.choice(q_all, size=queries, replace=False)
            leads = lead_sample(rng, batch_size)
            win = hist.inputs(h)
            bseq = torch.from_numpy(extract_buoy_windows(buoy_obs, buoy_first, h)).to(device)
            bat = _to_device(batch(win, leads), device)
            qt = torch.from_numpy(q).to(device)
            truth_np, prof_np = hist.labels(h, leads, q)
            truth = torch.from_numpy(truth_np).to(device)
            prof = torch.from_numpy(prof_np).to(device)
            w6 = torch.from_numpy(event6(hist, h, leads, q)).to(device)

            warm = min(1.0, step / max(1, steps // 10))
            cos = 0.10 + 0.45 * (1.0 + math.cos(math.pi * step / steps))
            for pg, base_lr in zip(opt.param_groups, lrs):
                pg["lr"] = float(base_lr * warm * cos)

            model.train()
            opt.zero_grad(set_to_none=True)
            f, a = model(bat, bseq, qt)
            loss = components(f, truth, a, prof, w6, bat.leads).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for pg in opt.param_groups for p in pg["params"]], 2.0, error_if_nonfinite=True
            )
            opt.step()
            last_s = time.time() - ts

            if step == 1 or step % check_every == 0 or step == steps:
                val = _validate(model, hist, buoy_obs, buoy_first, val_hours, q_all, device)
                rec = {
                    "member": member, "stage": stage_name, "step": step, "steps": steps,
                    "train_loss": round(float(loss.detach()), 4), "val_loss": round(val["loss"], 4),
                    "base_val_loss": round(base_val["loss"], 4),
                    "temp_mae": val["temp_mae"], "pressure_mae": val["pressure_mae"],
                    "elapsed_s": round(time.time() - t0, 1),
                }
                with log_path.open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                if val["loss"] < best_loss:
                    best_loss, best_step, best_stage = val["loss"], step, stage_name
                    save_graft_checkpoint(model, ckpt, {
                        "member": member, "base_sha256": _sha(base_path), "adapter_params": n_adapt,
                        "best_stage": best_stage, "best_step": best_step,
                        "base_val_loss": base_val["loss"], "best_val_loss": best_loss,
                        "base_val_temp": base_val["temp_mae"], "best_val_temp": val["temp_mae"],
                        "best_val_pressure": val["pressure_mae"],
                        "split": int(split_h), "end": int(end_h),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    })
                LOG.info(
                    "graft m%d [%s] %d/%d val=%.4f (base=%.4f best=%.4f@%s:%d) T24/48=%.3f/%.3f P24/48=%.3f/%.3f (%.1fs)",
                    member, stage_name, step, steps, val["loss"], base_val["loss"], best_loss, best_stage, best_step,
                    val["temp_mae"][5], val["temp_mae"][9], val["pressure_mae"][5], val["pressure_mae"][9],
                    time.time() - t0,
                )

    # Stage A: frozen v2a base, train adapter only.
    for p in model.base.parameters():
        p.requires_grad_(False)
    for p in model.adapter.parameters():
        p.requires_grad_(True)
    opt_a = torch.optim.AdamW(model.adapter.parameters(), lr=8.0e-4, weight_decay=2.0e-2)
    _run_stage("A", steps_a, opt_a, [8.0e-4])

    # Reload best Stage A checkpoint before Stage B fine-tuning.
    model, _ = load_graft_checkpoint(base_path, ckpt, coords, radios, device)
    model.adapter.buoy_dropout = 0.15
    for p in model.base.parameters():
        p.requires_grad_(False)
    for p in model.base.surface_head.parameters():
        p.requires_grad_(True)
    for p in model.adapter.parameters():
        p.requires_grad_(True)
    opt_b = torch.optim.AdamW([
        {"params": model.adapter.parameters(), "lr": 2.0e-4, "weight_decay": 2.0e-2},
        {"params": model.base.surface_head.parameters(), "lr": 4.0e-5, "weight_decay": 1.0e-2},
    ])
    _run_stage("B", steps_b, opt_b, [2.0e-4, 4.0e-5])
    return ckpt


def freeze_selection() -> Path:
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    files, metas = {}, []
    for m in (1, 2, 3):
        p = OUT_ROOT / f"graft-{m}.pt"
        _, meta = load_graft_checkpoint(RELEASE_V2A / f"member-{m}.pt", p, coords, radios, "cpu")
        assert meta["split"] <= parse_date("2025-01-01")
        files[p.name] = _sha(p)
        metas.append(meta)
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "v3-BuoyGraftedPlainsNet",
        "parent_manifest_sha256": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "source_sha256": {
            "buoy_graft.py": _sha(Path(__file__).with_name("buoy_graft.py")),
            "train_buoy_graft.py": _sha(Path(__file__)),
        },
        "members": metas,
        "chronology": "graft=2020-2024 (from v2a), dev=2025, test=2026 ASOS+USCRN (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN v3_buoy_graft selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def _combine_ensemble(preds: list[np.ndarray]) -> np.ndarray:
    """Match forecast.Forecaster exact ensemble aggregation rules."""
    fields = None
    for f_raw in preds:
        f = f_raw.copy()
        f[..., 9] = f[..., 9] ** 2 + f[..., 0] ** 2
        f[..., 11] *= f[..., 10]
        fields = f if fields is None else fields + f
    fields /= len(preds)
    fields[..., 9] = np.sqrt(np.maximum(0.0, fields[..., 9] - fields[..., 0] ** 2))
    fields[..., 11] /= np.maximum(1.0e-9, fields[..., 10])
    return constrain(fields)


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen graft changed: {fn}")

    from .forecast import Forecaster
    from .verify_reference import reference

    device = training_device()
    sites = catalog()
    coords = coordinates(sites["surface"])
    radios = coordinates(sites["balloons"])
    q_all = target_ids(sites["surface"])
    qt = torch.from_numpy(q_all).to(device)

    grafts = [
        load_graft_checkpoint(RELEASE_V2A / f"member-{m}.pt", OUT_ROOT / f"graft-{m}.pt", coords, radios, device)[0]
        for m in (1, 2, 3)
    ]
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

            p_on = _combine_ensemble([m(bat, b_on, qt)[0].cpu().numpy() for m in grafts])
            p_off = _combine_ensemble([m(bat, b_off, qt)[0].cpu().numpy() for m in grafts])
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
                    "v3_graft": round(float(e1.sum() / max(1, c1.sum())), 5),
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
            int(l), ta["v3_graft"], ta["v3_no_buoys"], ta["v2a_core"], ta["ci95_v3_minus_v2a"],
            pa["v3_graft"], pa["v2a_core"], tu["v3_graft"], tu["v2a_core"], tu["ci95_v3_minus_v2a"],
        )
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("--steps-a", type=int, default=3500)
    pt.add_argument("--steps-b", type=int, default=2500)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = ap.parse_args()
    if args.cmd == "train":
        for m, seed in ((1, 71111), (2, 82222), (3, 93333)):
            train_member(m, seed, args.steps_a, args.steps_b)
    elif args.cmd == "freeze":
        freeze_selection()
    else:
        verify_2026()


if __name__ == "__main__":
    main()
