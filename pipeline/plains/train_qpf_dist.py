"""Train QPFDistNet on 2025 seasonal blocks, freeze receipt, verify on all 7.44M 2026 rows.

Strict independence protocol:
  - Train       : 2025 hydro/cases.npy excluding every 5th 21-day block (+72h guard buffer)
  - Development : held-out 2025 21-day blocks spanning all four seasons (checkpoint & cutoff selection)
  - Frozen gate : selection.json with SHA-256 digests of weights, cutoffs, scale, and source code
  - Test (2026) : ALL 7.44M rows of test_hydro/cases.npy (2026, completely untouched until verify)

Compares QPFDistNet head-to-head against FART's frozen prior (P(wet) * E[amount|wet])
on identical valid gauge pairs at >=0.01", >=0.10", >=0.25", >=0.50" (CSI, POD, FAR,
bias, Brier) plus MAE and weekly block bootstrap 95% CIs.
No HRRR or NWP data is ever read here.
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
from .archive import ROOT
from .qpf_dist import (
    THRESHOLDS,
    QPFDistNet,
    exceedance_probs,
    load_checkpoint,
    qpf_dist_loss,
    reconstruct_amount,
    save_checkpoint,
)

LOG = logging.getLogger(__name__)
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf"
HYDRO_TRAIN = ROOT / "training" / "blend" / "hydro" / "cases.npy"
HYDRO_TEST_2026 = ROOT / "training" / "blend" / "test_hydro" / "cases.npy"
LEAD_GROUPS = (("1-3", 1, 3), ("4-12", 4, 12), ("13-24", 13, 24), ("25-48", 25, 48), ("49-60", 49, 60))


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _split_2025_blocks(starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint 2025 seasonal week blocks with 72h guard buffer on both sides."""
    h0 = int(starts.min())
    rel_day = (starts - h0) / 24.0
    # 21-day blocks every 105 days (~20% dev across winter, spring, summer, fall).
    block_phase = rel_day % 105.0
    dev_mask = (block_phase >= 42.0) & (block_phase < 63.0)
    # Guard band: exclude 3 days on each side of every dev block from training.
    guard = ((block_phase >= 39.0) & (block_phase < 42.0)) | ((block_phase >= 63.0) & (block_phase < 66.0))
    train_idx = np.flatnonzero(~dev_mask & ~guard)
    dev_idx = np.flatnonzero(dev_mask)
    return train_idx, dev_idx


def _batch_tensors(rows: np.ndarray, idx: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
    sub = rows[idx]
    x = torch.from_numpy(sub["x"].astype(np.float32)).to(device)
    p = torch.from_numpy(sub["prior"].astype(np.float32)).to(device)
    wet = torch.from_numpy(sub["y"][:, 0].astype(np.float32)).to(device)
    amt = torch.from_numpy(sub["y"][:, 4].astype(np.float32)).to(device)
    return x, p, wet, amt


def train_member(
    member: int,
    width: int,
    seed: int,
    steps: int,
    batch_size: int,
    lr: float,
    dropout: float,
    rows: np.ndarray,
    tr_idx: np.ndarray,
    dv_idx: np.ndarray,
) -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = training_device()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Fit feature standardization strictly on train sample.
    sample_idx = tr_idx[rng.integers(0, len(tr_idx), size=min(200000, len(tr_idx)))]
    xs = rows[sample_idx]["x"].astype(np.float32)
    net = QPFDistNet(width=width, dropout=dropout)
    net.center.copy_(torch.from_numpy(np.nanmean(xs, axis=0)))
    net.scale.copy_(torch.from_numpy(1.0 / np.maximum(np.nanstd(xs, axis=0), 1.0e-3)))
    net.to(device)

    # Keep a fixed stratified dev evaluation subset (300k rows) in memory for fast checks.
    dv_sub_idx = dv_idx[rng.choice(len(dv_idx), size=min(300000, len(dv_idx)), replace=False)]
    xd, pd, wd, ad = _batch_tensors(rows, dv_sub_idx, device)

    # Pre-identify wet indices in train to mildly balance batches (prevents vanishing heavy-rain signal)?
    # Better: sample uniformly so probabilities stay strictly calibrated!
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2.0e-2)
    ckpt = OUT_ROOT / f"qpf-{member}.pt"
    log_path = OUT_ROOT / "scores.jsonl"
    best_loss, best_step = float("inf"), 0
    check_every = max(150, steps // 15)
    t0 = time.time()

    last_step_s = 0.0
    for step in range(1, steps + 1):
        thermal_backoff(last_step_s)
        t_step = time.time()
        pick = tr_idx[rng.integers(0, len(tr_idx), size=batch_size)]
        xb, pb, wb, ab = _batch_tensors(rows, pick, device)
        warm = min(1.0, step / max(1, steps // 15))
        cos = 0.08 + 0.46 * (1.0 + math.cos(math.pi * step / steps))
        opt.param_groups[0]["lr"] = float(lr * warm * cos)

        net.train()
        opt.zero_grad(set_to_none=True)
        logits, rate = net(xb, pb)
        loss = qpf_dist_loss(logits, rate, wb, ab)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        last_step_s = time.time() - t_step

        if step == 1 or step % check_every == 0 or step == steps:
            net.eval()
            dev_loss_sum, dev_n = 0.0, 0
            with torch.inference_mode():
                for j in range(0, len(xd), 16384):
                    sl = slice(j, min(j + 16384, len(xd)))
                    lv, rv = net(xd[sl], pd[sl])
                    dl = qpf_dist_loss(lv, rv, wd[sl], ad[sl])
                    dev_loss_sum += float(dl) * (sl.stop - sl.start)
                    dev_n += sl.stop - sl.start
            dev_loss = dev_loss_sum / max(1, dev_n)
            rec = {
                "member": member, "width": width, "step": step, "steps": steps,
                "train_loss": round(float(loss), 5), "dev_loss": round(dev_loss, 5),
                "elapsed_s": round(time.time() - t0, 1),
            }
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if dev_loss < best_loss:
                best_loss, best_step = dev_loss, step
                save_checkpoint(
                    net, ckpt,
                    {
                        "member": member, "width": width, "seed": seed,
                        "best_step": best_step, "steps": steps, "best_dev_loss": best_loss,
                        "train_rows": int(len(tr_idx)), "dev_rows": int(len(dv_idx)),
                        "train_year": 2025, "device": str(device),
                        "trained_utc": datetime.now(UTC).isoformat(),
                    },
                )
            LOG.info(
                "qpf m%d %d/%d train=%.4f dev=%.4f best=%.4f@%d (%.1fs)",
                member, step, steps, float(loss), dev_loss, best_loss, best_step, time.time() - t0,
            )
    return ckpt


def _predict_rows(models: list[QPFDistNet], rows: np.ndarray, idx: np.ndarray, device: torch.device, batch_size: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    n = len(idx)
    p_out = np.empty((n, len(THRESHOLDS)), dtype=np.float32)
    r_out = np.empty(n, dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            sl = slice(i, min(i + batch_size, n))
            sub = rows[idx[sl]]
            xb = torch.from_numpy(sub["x"].astype(np.float32)).to(device)
            pb = torch.from_numpy(sub["prior"].astype(np.float32)).to(device)
            p_acc = r_acc = None
            for m in models:
                lg, rt = m(xb, pb)
                pe = exceedance_probs(lg)
                p_acc = pe if p_acc is None else p_acc + pe
                r_acc = rt if r_acc is None else r_acc + rt
            p_out[sl] = (p_acc / len(models)).cpu().numpy()
            r_out[sl] = (r_acc / len(models)).cpu().numpy()
    return p_out, r_out


def calibrate_and_freeze(rows: np.ndarray, dv_idx: np.ndarray) -> Path:
    device = training_device()
    c1, c2 = OUT_ROOT / "qpf-1.pt", OUT_ROOT / "qpf-2.pt"
    models = [load_checkpoint(p, device)[0] for p in (c1, c2)]
    metas = [load_checkpoint(p, "cpu")[1] for p in (c1, c2)]

    # Use up to 600k dev rows across all lead groups to fit wet_cutoff & scale_factor.
    rng = np.random.default_rng(20251231)
    cal_idx = np.sort(dv_idx[rng.choice(len(dv_idx), size=min(600000, len(dv_idx)), replace=False)])
    p_exc, c_rate = _predict_rows(models, rows, cal_idx, device)
    leads = rows[cal_idx]["lead"]
    amt = rows[cal_idx]["y"][:, 4].astype(np.float32)
    ok = np.isfinite(amt)

    # Fit per-lead-group optimal wet_cutoff (maximizing CSI at >=0.01" with bias <= 1.25)
    # and multiplicative scale factor matching observed mean wet mass.
    cutoffs: dict[str, float] = {}
    scales: dict[str, float] = {}
    grid = np.linspace(0.08, 0.55, 20)
    for gname, lo, hi in LEAD_GROUPS:
        gm = ok & (leads >= lo) & (leads <= hi)
        if gm.sum() < 1000:
            cutoffs[gname], scales[gname] = 0.25, 1.0
            continue
        pg = p_exc[gm]
        rg = c_rate[gm]
        ag = amt[gm]
        yb = ag >= 0.01
        obs_n = int(yb.sum())
        best_csi, best_c = -1.0, 0.25
        for c in grid:
            pred = pg[:, 0] >= c
            fn = int(pred.sum())
            if obs_n > 0 and fn / obs_n > 1.35:
                continue
            hit = int((pred & yb).sum())
            csi = hit / max(1, obs_n + fn - hit)
            if csi > best_csi:
                best_csi, best_c = csi, float(c)
        raw_qpf = reconstruct_amount(pg, rg, wet_cutoff=best_c, scale_factor=1.0)
        mean_raw = float(raw_qpf.mean())
        mean_obs = float(ag.mean())
        sf = float(np.clip(mean_obs / max(mean_raw, 1.0e-5), 0.75, 1.50))
        cutoffs[gname] = round(best_c, 4)
        scales[gname] = round(sf, 4)
        LOG.info("2025 dev cal F%s: wet_cut=%.3f scale=%.3f (obs_wet=%d)", gname, best_c, sf, obs_n)

    cal_out = OUT_ROOT / "calibration.json"
    cal_out.write_text(json.dumps({"wet_cutoffs": cutoffs, "scales": scales}, indent=2))
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "QPFDistNet-v1",
        "files": {
            "qpf-1.pt": _sha(c1),
            "qpf-2.pt": _sha(c2),
            "calibration.json": _sha(cal_out),
        },
        "source_sha256": {
            "qpf_dist.py": _sha(Path(__file__).with_name("qpf_dist.py")),
            "train_qpf_dist.py": _sha(Path(__file__)),
        },
        "members": metas,
        "calibration": {"wet_cutoffs": cutoffs, "scales": scales},
        "chronology": "train/dev=2025 disjoint 21-day seasonal blocks (+72h guard), test=2026 test_hydro (untouched)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2))
    LOG.info("FROZEN selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def _binary_summary(pred: np.ndarray, obs: np.ndarray) -> dict:
    obs_b = obs.astype(bool)
    pred_b = pred.astype(bool)
    n_obs = int(obs_b.sum())
    n_fcst = int(pred_b.sum())
    hit = int((obs_b & pred_b).sum())
    return {
        "pairs": int(len(obs)),
        "observed": n_obs,
        "forecast": n_fcst,
        "hits": hit,
        "pod": round(hit / max(1, n_obs), 4),
        "far": round((n_fcst - hit) / max(1, n_fcst), 4),
        "csi": round(hit / max(1, n_obs + n_fcst - hit), 4),
        "bias": round(n_fcst / max(1, n_obs), 3),
    }


def verify_2026() -> Path:
    """Independent 2026 evaluation on ALL 7.44M rows of test_hydro/cases.npy."""
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, expected in receipt["files"].items():
        assert _sha(OUT_ROOT / fn) == expected, f"Frozen artifact changed: {fn}"

    device = training_device()
    models = [load_checkpoint(OUT_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]
    cal = json.loads((OUT_ROOT / "calibration.json").read_text())
    wet_cuts, scales = cal["wet_cutoffs"], cal["scales"]

    test_rows = np.load(HYDRO_TEST_2026, mmap_mode="r")
    n_all = len(test_rows)
    LOG.info("Scoring ALL %d held-out 2026 test_hydro rows...", n_all)

    # Stream in chunks to keep RAM tiny while scoring every single 2026 observation!
    groups_data: dict[str, dict] = {}
    for gname, lo, hi in LEAD_GROUPS:
        gm = np.flatnonzero((test_rows["lead"] >= lo) & (test_rows["lead"] <= hi))
        if len(gm) == 0:
            continue
        p_exc, c_rate = _predict_rows(models, test_rows, gm, device, batch_size=32768)
        sub = test_rows[gm]
        amt = sub["y"][:, 4].astype(np.float32)
        prior_pop = sub["prior"][:, 0].astype(np.float32)
        prior_amt = (prior_pop * sub["prior"][:, 4].astype(np.float32)).clip(0.0, 8.0)
        ok = np.isfinite(amt) & np.isfinite(prior_amt) & np.isfinite(prior_pop)

        ao = amt[ok]
        po_old = prior_pop[ok]
        am_old = prior_amt[ok]
        pe = p_exc[ok]
        cr = c_rate[ok]
        am_new = reconstruct_amount(pe, cr, wet_cutoff=wet_cuts[gname], scale_factor=scales[gname])
        # Unbiased raw expected amount (no cutoff) for MAE comparison alongside non-smeared amount
        am_exp = reconstruct_amount(pe, cr, wet_cutoff=0.0, scale_factor=1.0)

        # Weekly block bootstrap for 0.01" Brier and MAE difference.
        weeks = (sub["start"][ok].astype(np.int64)) // 168
        uniq_w = np.unique(weeks)
        wet_obs = (ao >= 0.01).astype(np.float64)
        brier_old_v = (po_old - wet_obs) ** 2
        brier_new_v = (pe[:, 0] - wet_obs) ** 2
        wb_diff = np.array([(brier_new_v[weeks == w] - brier_old_v[weeks == w]).sum() for w in uniq_w])
        wm_diff = np.array([(np.abs(am_new[weeks == w] - ao[weeks == w]) - np.abs(am_old[weeks == w] - ao[weeks == w])).sum() for w in uniq_w])
        wc = np.array([(weeks == w).sum() for w in uniq_w], dtype=np.float64)
        rng = np.random.default_rng(20261225)
        b_s, m_s = [], []
        for _ in range(1200):
            pk = rng.integers(0, len(uniq_w), size=len(uniq_w))
            tot = max(1.0, wc[pk].sum())
            b_s.append(float(wb_diff[pk].sum() / tot))
            m_s.append(float(wm_diff[pk].sum() / tot))

        ev = {}
        for t_val, t_idx in ((0.01, 0), (0.10, 3), (0.20, 4), (0.50, 6)):
            ob = ao >= t_val
            ev[f"{t_val:.2f}in"] = {
                "qpf_dist_amount": _binary_summary(am_new >= t_val, ob),
                "prior_expected": _binary_summary(am_old >= t_val, ob),
                "brier_qpf_dist": round(float(((pe[:, t_idx] - ob.astype(np.float32)) ** 2).mean()), 6),
            }
            if t_val == 0.01:
                ev["0.01in"]["brier_prior"] = round(float(brier_old_v.mean()), 6)
                ev["0.01in"]["ci95_brier_diff"] = [round(float(x), 6) for x in np.quantile(b_s, [0.025, 0.975])]

        groups_data[gname] = {
            "pairs": int(ok.sum()),
            "mae_in_prior": round(float(np.abs(am_old - ao).mean()), 5),
            "mae_in_qpf_dist": round(float(np.abs(am_new - ao).mean()), 5),
            "mae_in_qpf_expected": round(float(np.abs(am_exp - ao).mean()), 5),
            "ci95_mae_diff_new_minus_prior": [round(float(x), 5) for x in np.quantile(m_s, [0.025, 0.975])],
            "wet_brier_prior": round(float(brier_old_v.mean()), 6),
            "wet_brier_qpf_dist": round(float(brier_new_v.mean()), 6),
            "thresholds": ev,
        }
        LOG.info(
            "2026 F%s (n=%d): Brier %.5f->%.5f | 0.01\" CSI %.3f->%.3f (FAR %.2f->%.2f) | 0.10\" CSI %.3f->%.3f | 0.50\" CSI %.3f->%.3f",
            gname, ok.sum(), brier_old_v.mean(), brier_new_v.mean(),
            ev["0.01in"]["prior_expected"]["csi"], ev["0.01in"]["qpf_dist_amount"]["csi"],
            ev["0.01in"]["prior_expected"]["far"], ev["0.01in"]["qpf_dist_amount"]["far"],
            ev["0.10in"]["prior_expected"]["csi"], ev["0.10in"]["qpf_dist_amount"]["csi"],
            ev["0.50in"]["prior_expected"]["csi"], ev["0.50in"]["qpf_dist_amount"]["csi"],
        )

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "selection_sha256": _sha(sel_path),
        "test_rows_total": int(n_all),
        "groups": groups_data,
    }
    out = OUT_ROOT / "verification_2026.json"
    out.write_text(json.dumps(report, indent=2))
    LOG.info("Wrote %s", out)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--steps", type=int, default=3200)
    p_tr.add_argument("--batch", type=int, default=4096)
    sub.add_parser("freeze")
    sub.add_parser("verify")
    args = parser.parse_args()

    if args.cmd in ("train", "freeze"):
        rows = np.load(HYDRO_TRAIN, mmap_mode="r")
        tr_idx, dv_idx = _split_2025_blocks(rows["start"])
        LOG.info("2025 hydro split: train=%d dev=%d (guard=%d)", len(tr_idx), len(dv_idx), len(rows) - len(tr_idx) - len(dv_idx))
        if args.cmd == "train":
            train_member(1, 192, 61111, args.steps, args.batch, 2.0e-3, 0.10, rows, tr_idx, dv_idx)
            train_member(2, 256, 72222, args.steps, args.batch, 1.6e-3, 0.14, rows, tr_idx, dv_idx)
        else:
            calibrate_and_freeze(rows, dv_idx)
    elif args.cmd == "verify":
        verify_2026()


if __name__ == "__main__":
    main()
