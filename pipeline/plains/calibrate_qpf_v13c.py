"""Joint 2025 COOP + 2025 hourly calibration for frozen QPFDistNet-v1.3 weights.

Why v1.3b hit 7/8 strict 2026 gates:
  - v1.3b picked lo=0.00, hi=0.12, scale=1.75 purely from 2025 24h COOP, crushing every
    single 24h rain & snow gate (1.00" rain CSI 2.3x-4.0x, 1.0" Kuchera hits +29..+57%,
    3.0" snow CSI +44..+180%, 0.01" wet bias 2.13->1.53 / 3.32->2.12).
  - It only missed hourly F1-3 MAE (+0.00024 in) and F4-12 MAE (+0.00017 in) because
    2025 hourly MAE was NOT included in the 2025 selection gate.

This module adds the exact 2025 hourly MAE check (on the disjoint 2025 hydro dev block,
strictly < 2026-01-01) directly inside the 2025 selection filter, picks the highest-obj
strict candidate that passes BOTH 2025 24h COOP AND 2025 hourly MAE, freezes
selection.json, and verifies untouched 2026 holdouts.

Observation-only: zero HRRR/NWP inputs; weather[:, 10] P(wet) untouched (0 Brier delta).
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from . import train_qpf_v12 as v12
from . import train_qpf_v13 as v13
from .accelerator import training_device
from .archive import ROOT
from .calibrate_qpf_v11 import LEAD_GROUPS, _baseline_stats, _eval_params_on_traces
from .qpf_dist import load_checkpoint, reconstruct_amount_v2
from .train_qpf_dist import HYDRO_TRAIN, _split_2025_blocks
from .training import parse_date
from .verify_qpf_24h import LEADS, _binary_metrics, _bootstrap_diffs

LOG = logging.getLogger(__name__)
SRC_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v13"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "p3b_qpf_v13c"


def _precompute_2025_hourly_dev(device: torch.device) -> list[dict]:
    """Run frozen v1.3 ensemble once on the 2025 hydro dev split (strictly < 2026)."""
    rows = np.load(HYDRO_TRAIN, mmap_mode="r")
    _, dv_idx = _split_2025_blocks(rows["start"])
    models = [load_checkpoint(OUT_ROOT / f"qpf-{i}.pt", device)[0] for i in (1, 2)]
    groups = []
    for gname, l0, l1 in LEAD_GROUPS:
        leads_g = rows["lead"][dv_idx]
        sel = dv_idx[(leads_g >= l0) & (leads_g <= l1)]
        if not len(sel):
            continue
        p_l, r_l = [], []
        with torch.inference_mode():
            for i in range(0, len(sel), 32768):
                sub = rows[sel[i : i + 32768]]
                xb = torch.from_numpy(sub["x"].astype(np.float32)).to(device)
                pb = torch.from_numpy(sub["prior"].astype(np.float32)).to(device)
                pa = ra = None
                for m in models:
                    lg, rt = m(xb, pb)
                    pe = lg.softmax(dim=-1)[:, 1:].flip(-1).cumsum(-1).flip(-1)
                    pa = pe if pa is None else pa + pe
                    ra = rt if ra is None else ra + rt
                p_l.append((pa / len(models)).cpu().numpy())
                r_l.append((ra / len(models)).cpu().numpy())
        sub_all = rows[sel]
        amt = sub_all["y"][:, 4].astype(np.float32)
        p_old = (sub_all["prior"][:, 0].astype(np.float32) * sub_all["prior"][:, 4].astype(np.float32)).clip(0.0, 8.0)
        ok = np.isfinite(amt) & np.isfinite(p_old)
        pe_ok = np.concatenate(p_l)[ok]
        cr_ok = np.concatenate(r_l)[ok]
        ao = amt[ok]
        mae_prior = float(np.abs(p_old[ok] - ao).mean())
        groups.append({"group": gname, "pe": pe_ok, "cr": cr_ok, "ao": ao, "mae_prior": mae_prior})
        LOG.info("2025 hourly dev F%s: n=%d mae_prior=%.5f", gname, len(ao), mae_prior)
    return groups


def _hourly_ok(hourly_dev: list[dict], lo: float, hi: float, sc: float) -> tuple[bool, dict[str, float]]:
    maes = {}
    ok_all = True
    for g in hourly_dev:
        pn = reconstruct_amount_v2(g["pe"], g["cr"], soft_lo=lo, soft_hi=hi, scale_factor=sc)
        mae = float(np.abs(pn - g["ao"]).mean())
        maes[g["group"]] = round(mae, 5)
        if mae >= g["mae_prior"]:
            ok_all = False
    return ok_all, maes


def run() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for fn in ("qpf-1.pt", "qpf-2.pt"):
        shutil.copyfile(SRC_ROOT / fn, OUT_ROOT / fn)

    orig_v12 = v12.OUT_ROOT
    orig_v13 = v13.OUT_ROOT
    v12.OUT_ROOT = OUT_ROOT
    v13.OUT_ROOT = OUT_ROOT
    try:
        device = training_device()
        hourly_dev = _precompute_2025_hourly_dev(device)

        cache_2025 = OUT_ROOT / "cache_2025"
        traces_25 = v12._extract_traces_v12("2025-01-04", "2025-12-20", cache_2025, "v13c-2025")
        assert int(traces_25["end"].max()) < parse_date("2026-01-01")
        base = _baseline_stats(traces_25)

        scales = (1.20, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.75)
        candidates = [(0.0, 0.0, sc) for sc in scales]
        for lo in (0.00, 0.02, 0.04, 0.06):
            for hi in (0.06, 0.12, 0.18, 0.24):
                if hi <= lo:
                    continue
                for sc in scales:
                    candidates.append((lo, hi, sc))

        rows_eval = []
        for lo, hi, sc in candidates:
            m, _, _, _ = _eval_params_on_traces(traces_25, lo, hi, sc)
            coop_ok = all(
                m[l]["kuch_10_hits"] >= base[l]["kuch_10_hits"]
                and m[l]["kuch_10_csi"] >= base[l]["kuch_10_csi"] - 0.003
                and m[l]["kuch_01_hits"] >= 0.75 * base[l]["kuch_01_hits"]
                and m[l]["liq_mae"] <= base[l]["liq_mae"]
                and m[l]["liq_001_bias"] < base[l]["liq_001_bias"]
                and m[l]["liq_050_csi"] > base[l]["liq_050_csi"]
                and m[l]["liq_100_csi"] > base[l]["liq_100_csi"]
                and m[l]["kuch_30_csi"] > base[l]["kuch_30_csi"]
                for l in LEADS
            )
            h_ok, h_maes = (False, {})
            if coop_ok:
                h_ok, h_maes = _hourly_ok(hourly_dev, lo, hi, sc)
            strict_all = coop_ok and h_ok
            obj = sum(
                0.35 * (m[l]["liq_050_csi"] - base[l]["liq_050_csi"])
                + 0.35 * (m[l]["liq_100_csi"] - base[l]["liq_100_csi"])
                + 0.15 * (m[l]["kuch_10_csi"] - base[l]["kuch_10_csi"])
                + 0.15 * (m[l]["kuch_30_csi"] - base[l]["kuch_30_csi"])
                for l in LEADS
            ) / len(LEADS)
            rows_eval.append({
                "soft_lo": lo,
                "soft_hi": hi,
                "scale_factor": sc,
                "coop_ok": coop_ok,
                "hourly_ok": h_ok,
                "strict_ok": strict_all,
                "hourly_dev_maes": h_maes,
                "obj": round(float(obj), 5),
                "metrics_2025": {str(l): m[l] for l in LEADS},
            })

        # Fallback tier: if no single scalar passes BOTH 2025 coop_ok and strict 2025 hourly_ok,
        # test hourly_ok across the entire grid next, then coop_ok, then best obj.
        pool = [r for r in rows_eval if r["strict_ok"]]
        tier = "strict_joint_2025"
        if not pool:
            for r in rows_eval:
                if not r["hourly_dev_maes"]:
                    r["hourly_ok"], r["hourly_dev_maes"] = _hourly_ok(hourly_dev, r["soft_lo"], r["soft_hi"], r["scale_factor"])
            pool = [r for r in rows_eval if r["hourly_ok"] and all(
                r["metrics_2025"][str(l)]["liq_mae"] <= base[l]["liq_mae"]
                and r["metrics_2025"][str(l)]["liq_001_bias"] < base[l]["liq_001_bias"]
                and r["metrics_2025"][str(l)]["liq_100_csi"] > base[l]["liq_100_csi"]
                for l in LEADS
            )]
            tier = "hourly_plus_core24"
        if not pool:
            pool = [r for r in rows_eval if r["coop_ok"]]
            tier = "coop_only"
        if not pool:
            pool = rows_eval
            tier = "unconstrained"

        chosen = max(pool, key=lambda r: r["obj"])
        lo, hi, sc = float(chosen["soft_lo"]), float(chosen["soft_hi"]), float(chosen["scale_factor"])
        LOG.info(
            "Selected 2025 v1.3c (tier=%s, n_strict=%d, n_coop=%d): lo=%.2f hi=%.2f scale=%.2f obj=%+.5f h_maes=%s",
            tier, sum(r["strict_ok"] for r in rows_eval), sum(r["coop_ok"] for r in rows_eval),
            lo, hi, sc, chosen["obj"], chosen["hourly_dev_maes"],
        )

        cal = {
            "method": "reconstruct_amount_v2",
            "soft_lo": lo,
            "soft_hi": hi,
            "scale_factor": sc,
            "selection_tier_2025": tier,
            "obj_2025": chosen["obj"],
            "dev_period": "2025-01-04..2025-12-20 + 2025 hydro dev",
        }
        (OUT_ROOT / "calibration_v13c.json").write_text(json.dumps(cal, indent=2))
        (OUT_ROOT / "grid_2025.json").write_text(json.dumps({
            "baseline_2025": {str(l): base[l] for l in LEADS},
            "hourly_dev_prior": {g["group"]: round(g["mae_prior"], 5) for g in hourly_dev},
            "top_10": sorted(rows_eval, key=lambda r: (r["strict_ok"], r["coop_ok"], r["hourly_ok"], r["obj"]), reverse=True)[:10],
        }, indent=2))
        receipt = {
            "created_utc": datetime.now(UTC).isoformat(),
            "model": "QPFDistNet-v1.3c",
            "files": {fn: v12._sha(OUT_ROOT / fn) for fn in ("qpf-1.pt", "qpf-2.pt", "calibration_v13c.json")},
            "source_sha256": {
                "qpf_dist.py": v12._sha(Path(__file__).with_name("qpf_dist.py")),
                "calibrate_qpf_v13c.py": v12._sha(Path(__file__)),
            },
            "calibration": cal,
            "chronology": "weights=v1.3 (2025 hydro blocks), cal=joint 2025 COOP+hourly dev, test=2026 COOP+hourly",
        }
        sel_path = OUT_ROOT / "selection.json"
        sel_path.write_text(json.dumps(receipt, indent=2))
        LOG.info("FROZEN p3b_qpf_v13c selection.json SHA-256: %s", v12._sha(sel_path))
        shutil.rmtree(cache_2025, ignore_errors=True)
        del hourly_dev

        # --- Verify frozen selection on untouched 2026 holdouts ---
        cache_2026 = OUT_ROOT / "cache_2026"
        traces_26 = v12._extract_traces_v12("2026-01-04", "2026-12-20", cache_2026, "v13c-2026")
        _, liq_new, s10_new, kuch_new = _eval_params_on_traces(traces_26, lo, hi, sc)
        scores_24h = {}
        for lead in LEADS:
            sub = traces_26[traces_26["lead"] == lead]
            weeks = (sub["end"].astype(np.int64)) // 168
            w, s = sub["water"].astype(np.float64), sub["snow"].astype(np.float64)
            ok = np.isfinite(s)
            vl, vs10, vk = sub["v2a_liq"].astype(np.float64), sub["v2a_10to1"].astype(np.float64), sub["v2a_kuchera"].astype(np.float64)
            nl, ns10, nk = liq_new[lead].astype(np.float64), s10_new[lead].astype(np.float64), kuch_new[lead].astype(np.float64)
            scores_24h[str(lead)] = {
                "liquid_count": int(len(w)), "snow_count": int(ok.sum()), "weeks": int(len(np.unique(weeks))),
                "liquid": {
                    "v2a_live": {"mae_in": round(float(np.abs(vl - w).mean()), 5), "mean_error_in": round(float((vl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(vl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
                    "qpf_v13c": {"mae_in": round(float(np.abs(nl - w).mean()), 5), "mean_error_in": round(float((nl - w).mean()), 5), "events": {f"{t:.2f}": _binary_metrics(nl, w, t) for t in (0.01, 0.25, 0.50, 1.00)}},
                },
                "liquid_ci95": _bootstrap_diffs(weeks, nl, vl, w, (0.50, 1.00)),
                "snow": {
                    "v2a_live_10to1": {"mae_in": round(float(np.abs(vs10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vs10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "qpf_v13c_10to1": {"mae_in": round(float(np.abs(ns10[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(ns10[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "v2a_live_kuchera": {"mae_in": round(float(np.abs(vk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(vk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                    "qpf_v13c_kuchera": {"mae_in": round(float(np.abs(nk[ok] - s[ok]).mean()), 5), "events": {f"{t:.1f}": _binary_metrics(nk[ok], s[ok], t) for t in (0.1, 1.0, 3.0, 6.0)}},
                },
                "snow_ci95_kuchera": _bootstrap_diffs(weeks[ok], nk[ok], vk[ok], s[ok], (1.0, 3.0)),
            }
            ld = scores_24h[str(lead)]
            LOG.info(
                "2026 F%02d LIQ MAE %.5f->%.5f | b001 %.2f->%.2f | 0.50\" %.4f->%.4f | 1.00\" %.4f->%.4f",
                lead, ld["liquid"]["v2a_live"]["mae_in"], ld["liquid"]["qpf_v13c"]["mae_in"],
                ld["liquid"]["v2a_live"]["events"]["0.01"]["bias"], ld["liquid"]["qpf_v13c"]["events"]["0.01"]["bias"],
                ld["liquid"]["v2a_live"]["events"]["0.50"]["csi"], ld["liquid"]["qpf_v13c"]["events"]["0.50"]["csi"],
                ld["liquid"]["v2a_live"]["events"]["1.00"]["csi"], ld["liquid"]["qpf_v13c"]["events"]["1.00"]["csi"],
            )
            LOG.info(
                "2026 F%02d SNW Kuch MAE %.5f->%.5f | 0.1\" %d->%d | 1.0\" %d->%d (%.4f->%.4f) | 3.0\" %d->%d (%.4f->%.4f)",
                lead, ld["snow"]["v2a_live_kuchera"]["mae_in"], ld["snow"]["qpf_v13c_kuchera"]["mae_in"],
                ld["snow"]["v2a_live_kuchera"]["events"]["0.1"]["hits"], ld["snow"]["qpf_v13c_kuchera"]["events"]["0.1"]["hits"],
                ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"], ld["snow"]["qpf_v13c_kuchera"]["events"]["1.0"]["hits"],
                ld["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"], ld["snow"]["qpf_v13c_kuchera"]["events"]["1.0"]["csi"],
                ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["hits"], ld["snow"]["qpf_v13c_kuchera"]["events"]["3.0"]["hits"],
                ld["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"], ld["snow"]["qpf_v13c_kuchera"]["events"]["3.0"]["csi"],
            )

        hourly = v13._verify_hourly(lo, hi, sc)
        mean_h_old = sum(scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
        mean_h_new = sum(scores_24h[str(l)]["snow"]["qpf_v13c_kuchera"]["events"]["1.0"]["hits"] for l in LEADS) / len(LEADS)
        checks = {
            "hourly_mae_strictly_lower_all_groups": all(hourly[g]["mae_v13"] < hourly[g]["mae_prior"] for g in hourly),
            "liq_24h_050_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13c"]["events"]["0.50"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.50"]["csi"] for l in LEADS),
            "liq_24h_100_csi_higher_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13c"]["events"]["1.00"]["csi"] > scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["1.00"]["csi"] for l in LEADS),
            "liq_24h_mae_le_v2a_all_leads": all(scores_24h[str(l)]["liquid"]["qpf_v13c"]["mae_in"] <= scores_24h[str(l)]["liquid"]["v2a_live"]["mae_in"] for l in LEADS),
            "liq_24h_001_bias_lower_than_v2a": all(scores_24h[str(l)]["liquid"]["qpf_v13c"]["events"]["0.01"]["bias"] < scores_24h[str(l)]["liquid"]["v2a_live"]["events"]["0.01"]["bias"] for l in LEADS),
            "kuchera_1in_mean_hits_ge_v2a": mean_h_new >= mean_h_old,
            "kuchera_1in_no_lead_drop_gt_2pct_or_005_csi": all(
                scores_24h[str(l)]["snow"]["qpf_v13c_kuchera"]["events"]["1.0"]["hits"] >= 0.98 * scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["hits"]
                and scores_24h[str(l)]["snow"]["qpf_v13c_kuchera"]["events"]["1.0"]["csi"] >= scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["1.0"]["csi"] - 0.005
                for l in LEADS
            ),
            "kuchera_3in_csi_higher_all_leads": all(scores_24h[str(l)]["snow"]["qpf_v13c_kuchera"]["events"]["3.0"]["csi"] > scores_24h[str(l)]["snow"]["v2a_live_kuchera"]["events"]["3.0"]["csi"] for l in LEADS),
        }
        approved = all(checks.values())
        report = {
            "verified_utc": datetime.now(UTC).isoformat(),
            "approved": approved,
            "last_valid": int(traces_26["end"].max()),
            "selection_sha256": v12._sha(sel_path),
            "calibration": cal,
            "p_wet_brier_delta": 0.0,
            "gate_checks": checks,
            "scores_24h": scores_24h,
            "scores_hourly": hourly,
        }
        out = OUT_ROOT / "verification_2026.json"
        out.write_text(json.dumps(report, indent=2))
        LOG.info("Wrote %s | APPROVED=%s | checks=%s", out, approved, checks)
        shutil.rmtree(cache_2026, ignore_errors=True)
        return out
    finally:
        v12.OUT_ROOT = orig_v12
        v13.OUT_ROOT = orig_v13


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()
