"""Descriptive placement and timing checks for the three original 18Z forecasts.

The primary score remains the locked 33 km neighborhood score. There is one
issue and no independent sample of weather regimes. No adjustment to a
forecast may be selected using this analysis.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from scripts.fart_agent import continental, edge_issue
from scripts.fart_agent import evaluate as e
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as ne
from scripts.fart_agent import national_packet as n

LOG = logging.getLogger(__name__)
LEVELS = (20, 35)
RADIUS = 33
MIN_AREA = 9
RULES = {
    "scope": "Composite reflectivity at 20 and 35 dBZ from the original r29a, physics and agent. The national F04 primary score remains unchanged.",
    "objects": "8-connected groups of at least 9 measured grid cells. Exclude groups touching an unmeasured neighbor or the grid edge in the interior check. Match group centers one-to-one up to 33 km on the projected grid. Keep the largest k forecast groups for an additional check, k equal to the fewest in any arm. Never trim observation groups.",
    "timing": "At locations measured at 18Z and all four valid hours, find first threshold crossing from the 18Z state. Report misses separately, compare timing on shared hits, count incorrect crossings and check returns after clearing. These are Eulerian changes, not Lagrangian tracks.",
    "evidence": "Retain all four hours and the actual count comparison even when the matched count is zero. One trial cannot establish stable skill. No selection.",
}


def register(home: Path, reference: str) -> str:
    now = n.clock()
    s = edge_issue.original(home)
    b = f.check(home / "reference.json", reference)
    if (
        b["seal"] != edge_issue.ORIGINAL
        or not datetime.fromisoformat(s["time"])
        < datetime.fromisoformat(b["capture"])
        < now
    ):
        raise ValueError("Missing reference")
    root = home / "storm_check"
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Cannot overwrite plan")
    return f.record(
        root / "plan.json",
        {
            "seal": edge_issue.ORIGINAL,
            "reference": reference,
            "time": now.isoformat(),
            "program": f.hash_file(Path(__file__)),
            "rules": RULES,
        },
    )


def components(
    field: np.ndarray, valid: np.ndarray, level: int
) -> tuple[np.ndarray, np.ndarray]:
    """Rank by visible area, breaking exact ties north to south, then west to east."""
    if (
        level not in LEVELS
        or field.ndim != 2
        or valid.shape != field.shape
        or valid.dtype != bool
        or not np.isfinite(field[valid]).all()
    ):
        raise ValueError("Unaligned objects")
    wet = ((field >= level) & valid).astype("u1")
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        wet, connectivity=8
    )
    area = stats[:, cv2.CC_STAT_AREA]
    selected = 1 + np.flatnonzero(area[1:] >= MIN_AREA)
    interior = cv2.erode(
        valid.astype("u1"),
        np.ones((3, 3), "u1"),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    clipped = np.zeros(count, bool)
    clipped[labels[(interior == 0) & (wet == 1)]] = True
    selected = selected[
        np.lexsort((centers[selected, 0], centers[selected, 1], -area[selected]))
    ]
    return centers[selected], centers[selected[~clipped[selected]]]


def assign(actual: np.ndarray, forecast: np.ndarray) -> dict:
    """First maximize matches. Within that constraint minimize separation."""
    if any(
        z.ndim != 2 or z.shape[1] != 2 or not np.isfinite(z).all()
        for z in (actual, forecast)
    ):
        raise ValueError("Expected finite projected coordinates")
    distances = cdist(actual, forecast) * f.RES
    penalty = (min(distances.shape) + 1) * (RADIUS + 1)
    i, j = linear_sum_assignment(np.where(distances <= RADIUS, distances, penalty))
    found = distances[i, j]
    found = found[found <= RADIUS]
    m = len(found)
    return {
        "observed": len(actual),
        "forecast": len(forecast),
        "matches": m,
        "misses": len(actual) - m,
        "false": len(forecast) - m,
        "csi": e.divide(m, len(actual) + len(forecast) - m),
        "mean_km": float(found.mean()) if m else None,
        "median_km": float(np.median(found)) if m else None,
    }


def objects(truth: np.ndarray, predictions: dict, level: int) -> dict:
    if set(predictions) != set(e.NAMES) or np.isinf(truth).any():
        raise ValueError("Wrong object comparison")
    valid = np.isfinite(truth)
    observed = components(truth, valid, level)
    positions = {k: components(x, valid, level) for k, x in predictions.items()}
    result = {}
    for i, subset in enumerate(("all", "interior")):
        n = min(len(x[i]) for x in positions.values())
        result[subset] = {
            "actual": {k: assign(observed[i], x[i]) for k, x in positions.items()},
            "equal_count": {
                k: assign(observed[i], x[i][:n]) for k, x in positions.items()
            },
        }
    return result


def crossing(values: np.ndarray) -> np.ndarray:
    """Return the first one-based crossing, or zero if absent by F04."""
    if values.ndim != 2 or len(values) != 4 or values.dtype != bool:
        raise ValueError("Need four measured binary hours")
    return np.where(values.any(axis=0), 1 + np.argmax(values, axis=0), 0)


def events(y: np.ndarray, pred: dict) -> dict:
    """Compare threshold crossings on identical initial cells, including non-events."""
    if set(pred) != set(e.NAMES) or any(v.shape != y.shape for v in pred.values()):
        raise ValueError("Unpaired threshold sequences")
    obs = crossing(y)
    transitions = {k: crossing(z) for k, z in pred.items()}
    common = (obs > 0) & np.logical_and.reduce([v > 0 for v in transitions.values()])
    # A crossing followed by a return to the initial state.
    reverse = (y[:-1] & ~y[1:]).any(axis=0)
    out = {}
    for k, x in transitions.items():
        both = (obs > 0) & (x > 0)
        dt = x[common] - obs[common]
        changed = obs > 0
        predicted = (pred[k][:-1] & ~pred[k][1:]).any(axis=0)
        total = int(both.sum())
        out[k] = {
            "cells": len(obs),
            "observed_change": int(changed.sum()),
            "forecast_change": int((x > 0).sum()),
            "hits": total,
            "missed_change": int((changed & (x == 0)).sum()),
            "false_change": int(((obs == 0) & (x > 0)).sum()),
            "same_hour": int((both & (x == obs)).sum()),
            "first_crossing_table": np.bincount(obs * 5 + x, minlength=25)
            .reshape(5, 5)
            .tolist(),
            "observed_reversal": int(reverse.sum()),
            "forecast_reversal": int(predicted.sum()),
            "reversal_hits": int((reverse & predicted).sum()),
            "shared_changes": int(common.sum()),
            "shared_mae": float(np.abs(dt).mean()) if dt.size else None,
            "shared_bias": float(dt.mean()) if dt.size else None,
            "shared_on_time": int((dt == 0).sum()),
        }
    return out


def timing(
    initial: np.ndarray, truth: np.ndarray, predictions: dict, level: int
) -> dict:
    if (
        level not in LEVELS
        or truth.shape != (4, *initial.shape)
        or np.isinf(initial).any()
        or np.isinf(truth).any()
        or any(
            x.shape != truth.shape or not np.isfinite(x).all()
            for x in predictions.values()
        )
    ):
        raise ValueError("Incomplete timing comparison")
    mask = np.isfinite(initial) & np.isfinite(truth).all(axis=0)
    result = {}
    for dry, kind in ((True, "arrival"), (False, "clearing")):
        use = mask & ((initial < level) == dry)
        observed = (truth[:, use] >= level) == dry
        forecast = {k: (x[:, use] >= level) == dry for k, x in predictions.items()}
        result[kind] = events(observed, forecast)
    return result


def evaluate(home: Path, plan: str, report: str, hours: int, final: bool) -> str:
    if hours not in f.HOURS or (final and hours != 4):
        raise ValueError("Bad lead")
    root = home / "storm_check"
    p = f.check(root / "plan.json", plan)
    if (
        p["seal"] != edge_issue.ORIGINAL
        or p["rules"] != RULES
        or p["program"] != f.hash_file(Path(__file__))
        or not n.START <= datetime.fromisoformat(p["time"]) < n.END
    ):
        raise ValueError("Unregistered analysis")
    folder = "final" if final else f"through-{hours}"
    r = f.check(home / folder / "report.json", report)
    path = home / folder / "observed.npz"
    if (
        r["seal"] != p["seal"]
        or r["reference"] != p["reference"]
        or r["hours"] != hours
        or r["revised"] != final
        or r["valid"] != [t.isoformat() for t in n.VALID[:hours]]
        or r["verification"] != f.hash_file(path)
    ):
        raise ValueError("Different national evidence")
    cv2.setNumThreads(1)
    active, fields, seal = ne.forecasts(home, p["seal"], p["reference"])
    z = n.read(home, seal["packet"])
    initial = z["radar"][-1, 0][continental.CORE][active]
    with np.load(path, allow_pickle=False) as data:
        truth = data["reflectivity"]
    predictions = {k: arm["reflectivity"] for k, arm in fields.items()}
    results = {}
    for level in LEVELS:
        counts = {}
        for i, y in enumerate(truth):
            counts[str(i + 1)] = objects(
                ne.expand(active, y),
                {k: ne.expand(active, x[i], -32.0) for k, x in predictions.items()},
                level,
            )
        results[str(level)] = {
            "objects": counts,
            "timing": timing(initial, truth, predictions, level)
            if hours == 4
            else None,
        }
    dst = root / folder
    dst.mkdir(exist_ok=True)
    return f.record(
        dst / "report.json",
        {
            "plan": plan,
            "report": report,
            "hours": hours,
            "revised": final,
            "results": results,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    cmd = parser.add_subparsers(dest="cmd", required=True)
    cmd.add_parser("register").add_argument("reference")
    score = cmd.add_parser("evaluate")
    score.add_argument("plan")
    score.add_argument("report")
    score.add_argument("hours", type=int)
    score.add_argument("--final", action="store_true")
    args = vars(parser.parse_args())
    fn = register if args.pop("cmd") == "register" else evaluate
    LOG.info("Receipt %s", fn(**args))
