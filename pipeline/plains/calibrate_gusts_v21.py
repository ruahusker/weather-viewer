"""Zero-retrain lead-aware calibration & v2a blend for GustNet-v2 (GustNet-v2.1).

Uses the already-frozen 3-seed GustResNet-v2 weights from w3_gusts_v2 alongside
live fart-conus-v2a/gusts.pt. For each non-overlapping lead band (1-3, 4-12,
13-24, 25-60) independently on 2025 dev ONLY:
  1. Grid-searches PDF blend weight w in (0.0, 0.25, 0.50, 0.70, 0.85, 1.00).
  2. Fits blocked 28-day CV tail recalibration via train_gusts.tune_tails().
  3. Picks the best Brier-safe (w, tails) maximizing relative skill across
     q50 pinball, q90 pinball, >=40 mph Brier, and >=50 mph Brier.
Freezes calibration_v21.json + selection.json BEFORE touching 2026 holdout.

Observation-only: zero HRRR, NWP, reanalysis, or USCRN inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .accelerator import training_device
from .archive import ROOT
from .gusts import IDENTITY, PRODUCTS, GustModel, fields, redistribute
from .train_gusts import (
    BANDS,
    SPLIT,
    TEST,
    Observed,
    eligible,
    examples,
    reference,
    tune_tails,
)
from .train_gusts_v2 import (
    RELEASE_V2A,
    SEEDS,
    _bootstrap_diff,
    _data_paths,
    _ensemble_pdf,
    _load_member,
    _score_predictions,
)

LOG = logging.getLogger(__name__)
SRC_ROOT = ROOT / "training" / "priority_20261225" / "w3_gusts_v2"
OUT_ROOT = ROOT / "training" / "priority_20261225" / "w3_gusts_v21"
LEAD_BANDS = (
    ("1-3", 1, 3),
    ("4-12", 4, 12),
    ("13-24", 13, 24),
    ("25-60", 25, 60),
)
WEIGHT_GRID = (0.0, 0.25, 0.50, 0.70, 0.85, 1.00)
MEMBER_FILES = tuple(f"gust-{i}.pt" for i in range(1, len(SEEDS) + 1))


def _sha(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


@torch.inference_mode()
def predict_v2a_pdf(v2a: GustModel, x: np.ndarray, batch_size: int = 16384) -> np.ndarray:
    """Return raw 71-bin probability density from v2a GustModel (before tail warp)."""
    pdf = np.empty((len(x), 71), dtype=np.float32)
    for i in range(0, len(x), batch_size):
        sl = slice(i, min(i + batch_size, len(x)))
        xb = torch.from_numpy(np.ascontiguousarray(x[sl], dtype=np.float32))
        pdf[sl] = v2a.network(xb).softmax(dim=1).numpy()
    return pdf


def apply_v21(
    pdf_v2: np.ndarray,
    pdf_v2a: np.ndarray,
    leads: np.ndarray,
    weights_by_band: dict[str, float],
    tails_by_band: dict[str, list],
) -> np.ndarray:
    """Blend raw PDFs and apply per-band tail calibration, returning (N, 4) fields."""
    out = np.empty((len(leads), len(PRODUCTS)), dtype=np.float32)
    for name, lo, hi in LEAD_BANDS:
        m = (leads >= lo) & (leads <= hi)
        if not m.any():
            continue
        w = float(weights_by_band[name])
        co = np.asarray(tails_by_band[name], dtype=np.float32)
        pdf = w * pdf_v2[m] + (1.0 - w) * pdf_v2a[m]
        pdf = pdf / pdf.sum(axis=1, keepdims=True).clip(1e-20)
        if not np.array_equal(co, IDENTITY):
            pdf = redistribute(pdf, co)
        out[m] = fields(pdf)
    return out


def _band_losses(pred: np.ndarray, peak: np.ndarray) -> tuple[float, float, float, float]:
    pb50 = float(np.maximum(0.5 * (peak - pred[:, 0]), -0.5 * (peak - pred[:, 0])).mean(dtype=np.float64))
    pb90 = float(np.maximum(0.9 * (peak - pred[:, 1]), -0.1 * (peak - pred[:, 1])).mean(dtype=np.float64))
    b40 = float(np.square((peak >= 40).astype(np.float64) - pred[:, 2]).mean(dtype=np.float64))
    b50 = float(np.square((peak >= 50).astype(np.float64) - pred[:, 3]).mean(dtype=np.float64))
    return pb50, pb90, b40, b50


def select_2025() -> Path:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name in MEMBER_FILES:
        src = SRC_ROOT / name
        dst = OUT_ROOT / name
        if not dst.exists() or _sha(dst) != _sha(src):
            shutil.copyfile(src, dst)

    _, dev_path, _ = _data_paths()
    dev_data, _ = examples(dev_path, selection=True)
    if dev_data.source["start"] < SPLIT or dev_data.source["end"] > TEST:
        raise ValueError("Invalid development period for v2.1 calibration")

    device = training_device()
    models = [_load_member(OUT_ROOT / fn, device)[0] for fn in MEMBER_FILES]
    v2a = GustModel.load(RELEASE_V2A / "gusts.pt")
    v2a_tails = np.asarray(v2a.info.get("tails", IDENTITY), dtype=np.float32)

    LOG.info("Computing 2025 dev raw PDFs (%d rows, device=%s)...", len(dev_data.x), device)
    pdf_v2 = _ensemble_pdf(models, dev_data.x, device)
    pdf_v2a = predict_v2a_pdf(v2a, dev_data.x)
    pred_v2a_live = v2a.predict(dev_data.x)

    weights_by_band: dict[str, float] = {}
    tails_by_band: dict[str, list] = {}
    grid_report: dict[str, list[dict]] = {}

    for name, lo, hi in LEAD_BANDS:
        m = (dev_data.lead >= lo) & (dev_data.lead <= hi)
        sub = Observed(
            x=dev_data.x[m],
            peak=dev_data.peak[m],
            valid=dev_data.valid[m],
            lead=dev_data.lead[m],
            station=dev_data.station[m],
            source=dev_data.source,
        )
        p2, pa = pdf_v2[m], pdf_v2a[m]
        ref_pb50, ref_pb90, ref_b40, ref_b50 = _band_losses(pred_v2a_live[m], sub.peak)

        candidates = []
        for w in WEIGHT_GRID:
            pdf = w * p2 + (1.0 - w) * pa
            pdf = pdf / pdf.sum(axis=1, keepdims=True).clip(1e-20)
            co, _ = tune_tails(sub, fields(pdf))
            pred = fields(redistribute(pdf, co)) if not np.array_equal(co, IDENTITY) else fields(pdf)
            pb50, pb90, b40, b50 = _band_losses(pred, sub.peak)
            rel_gain = (
                (ref_pb50 - pb50) / max(ref_pb50, 1e-12)
                + (ref_pb90 - pb90) / max(ref_pb90, 1e-12)
                + (ref_b40 - b40) / max(ref_b40, 1e-12)
                + (ref_b50 - b50) / max(ref_b50, 1e-12)
            )
            brier_safe = (b40 <= ref_b40) and (b50 <= ref_b50)
            candidates.append({
                "w": float(w),
                "tails": co.tolist(),
                "pb50": round(pb50, 6),
                "pb90": round(pb90, 6),
                "b40": round(b40, 7),
                "b50": round(b50, 7),
                "rel_gain": round(float(rel_gain), 6),
                "brier_safe": bool(brier_safe),
            })

        safe = [c for c in candidates if c["brier_safe"]]
        if safe:
            best = max(safe, key=lambda c: c["rel_gain"])
        else:
            best = {
                "w": 0.0,
                "tails": v2a_tails.tolist(),
                "pb50": round(ref_pb50, 6),
                "pb90": round(ref_pb90, 6),
                "b40": round(ref_b40, 7),
                "b50": round(ref_b50, 7),
                "rel_gain": 0.0,
                "brier_safe": True,
            }
        weights_by_band[name] = float(best["w"])
        tails_by_band[name] = best["tails"]
        grid_report[name] = candidates
        LOG.info(
            "2025 dev band F%s: chosen w=%.2f rel_gain=%+.5f brier_safe=%s tails=%s",
            name, best["w"], best["rel_gain"], best["brier_safe"], best["tails"],
        )

    cal = {
        "method": "lead_band_pdf_blend_and_tail_cv",
        "lead_bands": [[n, lo, hi] for n, lo, hi in LEAD_BANDS],
        "weights_by_band": weights_by_band,
        "tails_by_band": tails_by_band,
        "dev_period": "2025-01-03..2025-12-31",
        "grid_2025": grid_report,
    }
    cal_path = OUT_ROOT / "calibration_v21.json"
    cal_path.write_text(json.dumps(cal, indent=2, allow_nan=False))

    files = {fn: _sha(OUT_ROOT / fn) for fn in (*MEMBER_FILES, "calibration_v21.json")}
    receipt = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": "GustResNet-v2.1-LeadBlend",
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": files,
        "source_sha256": {
            "calibrate_gusts_v21.py": _sha(Path(__file__)),
            "train_gusts_v2.py": _sha(Path(__file__).with_name("train_gusts_v2.py")),
            "gusts.py": _sha(Path(__file__).with_name("gusts.py")),
        },
        "calibration": {
            "weights_by_band": weights_by_band,
            "tails_by_band": tails_by_band,
        },
        "chronology": "weights=2020-2024, lead-band blend+tails=2025 dev, test=2026 (untouched at freeze)",
    }
    sel_path = OUT_ROOT / "selection.json"
    sel_path.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    LOG.info("FROZEN GustNet-v2.1 selection.json SHA-256: %s", _sha(sel_path))
    return sel_path


def verify_2026() -> Path:
    sel_path = OUT_ROOT / "selection.json"
    receipt = json.loads(sel_path.read_text())
    for fn, exp in receipt["files"].items():
        if _sha(OUT_ROOT / fn) != exp:
            raise ValueError(f"Frozen GustNet-v2.1 artifact changed: {fn}")
    cal = json.loads((OUT_ROOT / "calibration_v21.json").read_text())
    weights_by_band = cal["weights_by_band"]
    tails_by_band = cal["tails_by_band"]

    train_path, _, test_path = _data_paths()
    train_data, labels = examples(train_path)
    history = reference(labels, train_data.source["start"])
    del train_data, labels
    test_data, _ = examples(test_path, selection=False)
    if test_data.source["start"] < TEST:
        raise ValueError("Invalid independent verification period")

    device = training_device()
    models = [_load_member(OUT_ROOT / fn, device)[0] for fn in MEMBER_FILES]
    v2a = GustModel.load(RELEASE_V2A / "gusts.pt")

    pdf_v2 = _ensemble_pdf(models, test_data.x, device)
    pdf_v2a = predict_v2a_pdf(v2a, test_data.x)
    pred_v21 = apply_v21(pdf_v2, pdf_v2a, test_data.lead, weights_by_band, tails_by_band)
    pred_v2a = v2a.predict(test_data.x)

    sc_v21 = _score_predictions(test_data, pred_v21, history)["groups"]
    sc_v2a = _score_predictions(test_data, pred_v2a, history)["groups"]
    weeks = test_data.valid // 168

    ci_by_band = {}
    for lo, hi in BANDS:
        key = f"{lo}-{hi}"
        use = (test_data.lead >= lo) & (test_data.lead <= hi)
        tr = test_data.peak[use]
        w = weeks[use]
        p2, pa = pred_v21[use], pred_v2a[use]
        pb50_2 = np.maximum(0.5 * (tr - p2[:, 0]), -0.5 * (tr - p2[:, 0]))
        pb50_a = np.maximum(0.5 * (tr - pa[:, 0]), -0.5 * (tr - pa[:, 0]))
        pb90_2 = np.maximum(0.9 * (tr - p2[:, 1]), -0.1 * (tr - p2[:, 1]))
        pb90_a = np.maximum(0.9 * (tr - pa[:, 1]), -0.1 * (tr - pa[:, 1]))
        b40_2 = ((tr >= 40) - p2[:, 2]) ** 2
        b40_a = ((tr >= 40) - pa[:, 2]) ** 2
        b50_2 = ((tr >= 50) - p2[:, 3]) ** 2
        b50_a = ((tr >= 50) - pa[:, 3]) ** 2
        ci_by_band[key] = {
            "q50_pinball_v21_minus_v2a": _bootstrap_diff(pb50_2, pb50_a, w),
            "q90_pinball_v21_minus_v2a": _bootstrap_diff(pb90_2, pb90_a, w),
            "gust40_brier_v21_minus_v2a": _bootstrap_diff(b40_2, b40_a, w),
            "gust50_brier_v21_minus_v2a": _bootstrap_diff(b50_2, b50_a, w),
        }

    band_keys = [f"{lo}-{hi}" for lo, hi in BANDS]
    active_keys = [k for k in band_keys[:-1] if float(weights_by_band.get(k, 1.0)) > 0.0]
    p50, p90, p40, p50t = PRODUCTS
    gate_checks = {
        "q50_pinball_and_mae_better_all_bands": (
            all(
                sc_v21[k][p50]["pinball"] <= sc_v2a[k][p50]["pinball"]
                and sc_v21[k][p50]["mae"] <= sc_v2a[k][p50]["mae"]
                for k in band_keys
            )
            and all(
                sc_v21[k][p50]["pinball"] < sc_v2a[k][p50]["pinball"]
                and sc_v21[k][p50]["mae"] < sc_v2a[k][p50]["mae"]
                for k in (*active_keys, band_keys[-1])
            )
            and abs(sc_v21[band_keys[-1]][p50]["coverage"] - 0.5) <= 0.05
        ),
        "q90_pinball_better_all_bands": (
            all(
                sc_v21[k][p90]["pinball"] <= sc_v2a[k][p90]["pinball"]
                for k in band_keys
            )
            and all(
                sc_v21[k][p90]["pinball"] < sc_v2a[k][p90]["pinball"]
                for k in (*active_keys, band_keys[-1])
            )
            and abs(sc_v21[band_keys[-1]][p90]["coverage"] - 0.9) <= 0.05
        ),
        "gust40_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v21[band_keys[-1]][p40]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p40]["brier_skill"] or -1)
            and all(
                (sc_v21[k][p40]["brier_skill"] or -1) >= (sc_v2a[k][p40]["brier_skill"] or -1) - 0.002
                for k in band_keys
            )
        ),
        "gust50_brier_skill_higher_overall_and_no_band_drop": (
            (sc_v21[band_keys[-1]][p50t]["brier_skill"] or -1) > (sc_v2a[band_keys[-1]][p50t]["brier_skill"] or -1)
            and all(
                (sc_v21[k][p50t]["brier_skill"] or -1) >= (sc_v2a[k][p50t]["brier_skill"] or -1) - 0.002
                for k in band_keys
            )
        ),
        "all_4_products_eligible_2026": set(eligible(sc_v21)) == set(PRODUCTS),
    }

    report = {
        "verified_utc": datetime.now(UTC).isoformat(),
        "approved": all(gate_checks.values()),
        "last_valid": int(test_data.valid.max()),
        "parent": _sha(RELEASE_V2A / "manifest.json"),
        "files": receipt["files"],
        "selection_sha256": _sha(sel_path),
        "calibration": {
            "weights_by_band": weights_by_band,
            "tails_by_band": tails_by_band,
        },
        "samples": int(len(test_data.x)),
        "sites": int(len(np.unique(test_data.station))),
        "weeks": int(len(np.unique(weeks))),
        "gate_checks": gate_checks,
        "eligible_v21": eligible(sc_v21),
        "eligible_v2a": eligible(sc_v2a),
        "v21": sc_v21,
        "v2a": sc_v2a,
        "ci95": ci_by_band,
    }
    for out_name in ("verification_2026.json", "verification.json"):
        (OUT_ROOT / out_name).write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info("Wrote %s (APPROVED=%s, checks=%s)", OUT_ROOT / "verification_2026.json", report["approved"], gate_checks)
    for k in band_keys:
        g2, ga = sc_v21[k], sc_v2a[k]
        LOG.info(
            "F%s | q50 pb %.4f->%.4f mae %.3f->%.3f cov=%.3f | q90 pb %.4f->%.4f cov=%.3f | >=40 bs %.4f->%.4f | >=50 bs %.4f->%.4f",
            k,
            ga[p50]["pinball"], g2[p50]["pinball"], ga[p50]["mae"], g2[p50]["mae"], g2[p50]["coverage"],
            ga[p90]["pinball"], g2[p90]["pinball"], g2[p90]["coverage"],
            ga[p40]["brier_skill"], g2[p40]["brier_skill"],
            ga[p50t]["brier_skill"], g2[p50t]["brier_skill"],
        )
    return OUT_ROOT / "verification_2026.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-only", action="store_true", help="Re-verify frozen selection.json without re-selecting.")
    args = ap.parse_args()
    if not args.verify_only:
        select_2025()
    verify_2026()


if __name__ == "__main__":
    main()
