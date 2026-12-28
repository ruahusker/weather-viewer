"""Can launch-time probabilities distinguish wet weather when both maps are blank?

Use the complete forecast footprint for selection. Use fixed central squares
for predictors, including at the edge of radar coverage. Use measured cells
only for outcomes and ranks. AUC among sites at the same forecast hour shares
the same launch, lead, valid time and synoptic episode. Bootstrap by launch.
No outcome information enters any predictor or probability threshold.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, region_preds, scene_audit

LOG = logging.getLogger(__name__)
SCENES = {
    "extra": "3ace8b0619d66d4d878d516095eb95bd76e4d8b8994937f92a17dc514dc8c7f5",
    "fit": "9b4d01fa0cc0064bfb75fc39c2cfc256440b075297b73e55913ea86bce999624",
}
PINS = {
    "extra": "d747d90b535422c6c8200fe49000f547e1c21f8c65cb8c4ebfe3ab3835cf2b2f",
    "fit": "6fde3ba9e94cc7fda9519c8bb9edd99c07881d1624e344cc2dd6d0bea4102c71",
}
ARMS = ("raw", "baseline", "scale", "wide", "both", "rotated")
SCORES = ("region_mean", "point_mean", "point_peak")
QUANTILES = (0.5, 0.8, 0.9, 0.95)
FROZEN = ("candidate", "reference", "blank20", "blank5", "all")
DRAWS = 4000
RNG = 246971


def counts(wet: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pairwise ranking counts. A tie is half a win."""
    if (
        wet.ndim != 1
        or wet.dtype != bool
        or len(wet) != len(pred)
        or not np.isfinite(pred).all()
    ):
        raise ValueError("Invalid rank data")
    m = int(wet.sum())
    n = m * (len(wet) - m)
    if not n:
        return np.zeros((2, *pred.shape[1:]), float)
    hits = rankdata(pred, axis=0)[wet].sum(0) - m * (m + 1) / 2
    return np.stack((hits, np.full_like(hits, n)), 0)


def inputs(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    if (
        p.shape != (len(ARMS), 32, 32)
        or q.shape != (len(ARMS), 4, 4)
        or any(not np.all((b >= 0) & (b <= 1)) for b in (p, q))
    ):
        raise ValueError("Wrong probabilities")
    v = p[:, 8:24, 8:24]
    return np.stack(
        [
            q[:, 1:3, 1:3].mean((1, 2), dtype=float),
            v.mean((1, 2), dtype=float),
            v.max((1, 2)),
        ],
        axis=-1,
    )


def census(y: np.ndarray) -> dict:
    if y.shape != (128, 128) or not np.isfinite(y).any():
        raise ValueError("No measured radar")
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        (y >= 30).astype("u1"), connectivity=8
    )
    size = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0))
    return {
        "core": size,
        "observed": int((y >= 20).sum()),
        "cells": int(np.isfinite(y).sum()),
        "strong": int((y >= 35).sum()),
    }


def cohort(root: Path, g: str) -> list:
    if g not in SCENES:
        raise ValueError("Development only")
    path = root / "unified"
    data = archive.read(path / "scenes" / f"{g}.json", SCENES[g])
    labels = arrays.receipt(root, g, "outcomes", arrays.OUTCOMES[g])
    folder = region_preds.home(root, g)
    rec = archive.read(folder / "receipt.json", PINS[g])
    if set(labels["files"]) != set(rec["files"]) or archive.read(
        folder / "method.json", rec["method"]
    ) != region_preds.policy(g):
        raise ValueError("Incompatible regional predictors")
    rows = {
        (s["issue"], s["site"], s["lead"]): s
        for s in data["rows"]
        if 36 <= s["lead"] <= 60
    }
    use = [region_preds.NAMES.index(k) for k in ARMS]
    result = []
    for key in sorted(rec["files"]):
        t = int(key)
        ids, y = arrays.read_file(path / g / "outcomes", labels, t, "y")
        _, p = arrays.read_file(folder, rec, t, "p", ids)
        _, q = arrays.read_file(folder, rec, t, "q", ids)
        for i, (s, h) in enumerate(zip(*ids, strict=True)):
            if not 36 <= h <= 60 or not np.isfinite(y[i]).any():
                continue
            r = rows.pop((t, str(s), int(h)))
            pred = inputs(p[i, use], q[i, use])
            obs = census(y[i])
            if any(r[k] != obs[k] for k in ("observed", "cells")):
                raise ValueError("Scoring support changed")
            a, b = r["entire"][-1]
            result.append(
                {
                    **obs,
                    "issue": t,
                    "lead": int(h),
                    "site": str(s),
                    "prediction": pred.tolist(),
                    "candidate": b == 0,
                    "reference": a == 0,
                    "blank20": max(a, b) == 0,
                    "blank5": max(r["entire"][0]) == 0,
                    "all": True,
                }
            )
    if rows:
        raise ValueError("Missing scenes")
    return result


def bootstrap(per: np.ndarray) -> dict:
    totals = per.sum(0)
    if not (totals[1] > 0).all():
        raise ValueError("Need paired data")
    ids = np.random.default_rng(RNG).integers(len(per), size=(DRAWS, len(per)))
    draws = per[ids].sum(1)
    draws = draws[draws[:, 1, 0, 0] > 0]
    auc = draws[:, 0] / draws[:, 1]
    diff = auc - auc[:, 0:1]
    return {
        "issue_hours_pairs": int(totals[1, 0, 0]),
        "paired": (totals[0] / totals[1]).tolist(),
        "bounds": np.quantile(auc, [0.025, 0.975], axis=0).tolist(),
        "vs_raw": np.quantile(diff, [0.025, 0.975], axis=0).tolist(),
        "usable": len(auc),
    }


def describe(rows: list, definition: str, limits: np.ndarray) -> dict:
    t = np.array([r["issue"] for r in rows])
    p = np.array([r["prediction"] for r in rows])
    n = np.array([r["observed"] for r in rows])
    wet = (
        n >= scene_audit.MINIMUM
        if definition == "substantial"
        else np.array([r["core"] >= 9 for r in rows])
    )
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[(r["issue"], r["lead"])].append(i)
    out = defaultdict(list)
    for (issue, _), ids in groups.items():
        out[issue].append(counts(wet[ids], p[ids]))
    terms = np.stack([np.sum(out[k], axis=0) for k in sorted(out)])
    wins, pairs = counts(wet, p)
    bins = []
    for lim in limits:
        take = p >= lim
        bins.append(
            {
                "selected": take.sum(0).tolist(),
                "hits": take[wet].sum(0).tolist(),
                "wet_cells": (take * n[:, None, None]).sum(0).tolist(),
            }
        )
    return {
        "cases": len(rows),
        "launches": len(np.unique(t)),
        "positives": int(wet.sum()),
        "observed": int(n.sum()),
        "strong": sum(r["strong"] for r in rows),
        "above": bins,
        "auc": (wins / pairs).tolist(),
        **bootstrap(terms),
    }


def run(root: Path) -> str:
    cv2.setNumThreads(1)
    folder = root / "unified/scenes"
    method = freeze(
        folder / "silent-plan.json",
        {
            "scenes": SCENES,
            "predictors": PINS,
            "arms": list(ARMS),
            "truth": {k: arrays.OUTCOMES[k] for k in SCENES},
            "scores": list(SCORES),
            "code": digest(Path(__file__)),
            "draws": DRAWS,
            "seed": RNG,
            "quantiles": list(QUANTILES),
            "training": "extra",
        },
    )
    limits = {}
    reports = {}
    for g in ("extra", "fit"):
        full = cohort(root, g)
        study = {
            "rows": freeze(
                folder / ("silent-" + g + ".json"),
                {"method": method, "group": g, "rows": full},
            )
        }
        for name in FROZEN:
            sample = [r for r in full if r[name]]
            if g == "extra":
                limits[name] = np.quantile(
                    [r["prediction"] for r in sample], QUANTILES, axis=0
                )
            study[name] = {
                d: describe(sample, d, limits[name]) for d in ("substantial", "core")
            }
            z = study[name]["substantial"]
            LOG.info(
                "%s %s cases %s positive %s paired %s",
                g,
                name,
                z["cases"],
                z["positives"],
                np.round(np.array(z["paired"])[:3, 0], 4),
            )
        reports[g] = study
    return freeze(
        folder / "silent-report.json",
        {
            "method": method,
            "quantiles": {k: v.tolist() for k, v in limits.items()},
            "reports": reports,
        },
    )


if __name__ == "__main__":
    cfg = argparse.ArgumentParser(description=__doc__)
    cfg.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("Dry scenes %s", run(cfg.parse_args().root))
