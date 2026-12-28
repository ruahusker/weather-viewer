"""Test clearing versus retention at r29a's count of two-hour remainders.

This is verification only. The common-hit population depends on radar and
the fixed r29a and gentle forecasts. Neither the exposure nor its coverage
budget is available to issued forecasts. Relative score summaries compare
the same scenes and use paired week-block uncertainty.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import surface_scores
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    daily,
    satellite,
    timing_paths,
    timing_stability,
    window_maps,
)

LOG = logging.getLogger(__name__)
STRATA = ("common", "gap", "continuous", "near")
BASE = ("r29a", "centered")
DRAWS = 8000
COLUMNS = ("cells", "wet", "count", "hits", "informative", "auc", "brier", "expected")


def rank(z: np.ndarray, wet: np.ndarray, count: int) -> tuple[float, float]:
    """Expected hits with random tie breaks. Equal credit for ties in AUC."""
    if (
        z.ndim != 1
        or z.shape != wet.shape
        or wet.dtype != bool
        or not np.isfinite(z).all()
        or not 0 <= count <= len(wet)
    ):
        raise ValueError("Bad within-scene comparison")
    yes = int(wet.sum())
    no = len(wet) - yes
    if not yes or not no:
        return (float(count if yes else 0), 0.0)
    _, inv, n = np.unique(z, return_counts=True, return_inverse=True)
    hits = np.bincount(inv[wet], minlength=len(n))
    misses = n - hits
    before = np.cumsum(misses) - 0.5 * misses
    auc = float(hits @ before / (yes * no))
    use = np.minimum(n, np.maximum(0, count - (len(wet) - np.cumsum(n))))
    attained = float((use / n) @ hits)
    return attained, auc


def measure(
    y: np.ndarray, b: np.ndarray, c: np.ndarray, h: int, p: np.ndarray | None = None
) -> np.ndarray:
    if (
        not 15 <= h <= 60
        or y.shape != (3, 128, 128)
        or b.shape != y.shape
        or c.shape != y.shape
        or np.isinf(y).any()
    ):
        raise ValueError("Need three ordered forecast and radar frames")
    if p is None:
        p = np.empty((0, 128, 128), "f")
    if p.ndim != 3 or p.shape[1:] != (128, 128) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Missing or invalid terminal probabilities")
    valid = np.isfinite(y[0]) & np.isfinite(y[2])
    if not np.isfinite(b[:, valid]).all() or not np.isfinite(c[:, valid]).all():
        raise ValueError("Missing forecast on measured support")
    core = valid & (y[0] >= 20) & (b[0] >= 20) & (c[0] >= 20)
    pop = (
        core,
        core & (c[1] < 20),
        core & (c[1] >= 20),
        core & (np.abs(c[2] - 20) <= 2.5) & (h > 15),
    )
    result = np.zeros((len(pop), len(p) + len(BASE), len(COLUMNS)), "d")
    fields = np.concatenate((b[2:3], c[2:3], p))
    for i, mask in enumerate(pop):
        if not mask.any():
            continue
        actual = y[2, mask] >= 20
        count = int((b[2, mask] >= 20).sum())
        info = int(actual.any() and not actual.all())
        for k, z in enumerate(fields[:, mask]):
            hits, auc = rank(z, actual, count)
            is_prob = k >= len(BASE)
            bs = float(np.sum((z.astype("d") - actual) ** 2)) if is_prob else 0
            total = float(z.sum(dtype="d")) if is_prob else 0
            result[i, k] = [len(z), actual.sum(), count, hits, info, auc, bs, total]
        ref = np.count_nonzero(actual & (b[2, mask] >= 20))
        if abs(result[i, 0, 3] - ref) > 1e-6:
            raise ValueError("r29a coverage changed")
    if not np.array_equal(result[0, 0, :4], result[1, 0, :4] + result[2, 0, :4]):
        raise ValueError("Forecast paths do not partition matched hits")
    return result


def bounds(x: np.ndarray) -> list | None:
    """Withhold an interval if a resample lacks an informative scene."""
    return surface_scores.bounds(x)


def describe(values: np.ndarray, ticks: np.ndarray, names: tuple) -> dict:
    if values.shape != (len(ticks), len(names), len(COLUMNS)) or names[:2] != BASE:
        raise ValueError("Incorrect forecast columns")
    if np.any(values[:, :, :3] != values[:, :1, :3]) or np.any(
        values[:, :, 4] != values[:, :1, 4]
    ):
        raise ValueError("Changing eligibility")
    group, draws = surface_scores.records(ticks, draws=DRAWS)
    weeks = np.zeros((draws.shape[1], len(names), len(COLUMNS)), "d")
    np.add.at(weeks, group, values)
    totals = weeks.sum(0)
    n, wet, budget, ref, informative = totals[0, :5]
    out = {
        "weeks": len(weeks),
        "scenes": int((values[:, 0, 0] > 0).sum()),
        "cells": int(n),
        "wet": int(wet),
        "clear": int(n - wet),
        "budget": int(budget),
        "informative": int(informative),
        "methods": {},
    }
    if not n:
        return out
    draws_by = (draws @ weeks.reshape(len(weeks), -1)).reshape(DRAWS, len(names), -1)
    for i, k in enumerate(names):
        hits = totals[i, 3]
        v = draws_by[:, i, 3] - draws_by[:, 0, 3]
        entry = {
            "hits": float(hits),
            "more_hits": float(hits - ref),
            "interval": bounds(v),
            "retention": float(hits / wet) if wet else None,
            "stale": float((budget - hits) / (n - wet)) if n > wet else None,
        }
        if informative:
            entry["auc"] = float(totals[i, 5] / informative)
            entry["delta_auc"] = float((totals[i, 5] - totals[0, 5]) / informative)
            if (draws_by[:, i, 4] > 0).all():
                entry["auc_interval"] = bounds(
                    (draws_by[:, i, 5] - draws_by[:, 0, 5]) / draws_by[:, i, 4]
                )
        if i >= len(BASE):
            entry["brier"] = float(totals[i, 6] / n)
            entry["mean"] = float(totals[i, 7] / n)
            if (draws_by[:, i, 0] > 0).all():
                entry["brier_vs_initial"] = bounds(
                    (draws_by[:, i, 6] - draws_by[:, 2, 6]) / draws_by[:, i, 0]
                )
        out["methods"][k] = entry
    return out


def read(root: Path, group: str) -> tuple:
    if group not in timing_paths.CENTER:
        raise ValueError("Private development only")
    home = window_maps.folder(root, group, "centered")
    rec = archive.read(home / "receipt.json", timing_paths.CENTER[group])
    work = home / "timing" if group == "triplets" else home
    card = archive.read(work / "report.json", timing_stability.BASELINE[group])
    if set(card["files"]) != set(rec["files"]):
        raise ValueError("No matching reference report")
    iterator = (
        timing_paths.daily_rows(root, rec, home)
        if group == "triplets"
        else timing_paths.national(root, group, rec, home)
    )
    return iterator, card


def report(root: Path, group: str, probe=None) -> dict:
    rows, card = read(root, group)
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    names = BASE if probe is None else BASE + tuple(probe.names)
    if len(names) != len(set(names)) or (len(names) > 2 and names[2] != "initial"):
        raise ValueError("Unexpected comparison arms")
    values = []
    clocks = []
    for t, h, y, b, c in rows:
        if len(h) % 3 or not np.all(np.diff(h.reshape(-1, 3), axis=1) == 1):
            raise ValueError("Broken time sequence")
        far = daily.distant(t + h, ref).reshape(-1, 3).all(1)
        p = None if probe is None else probe.get(t, h, b)
        if p is not None and p.shape != (len(h) // 3, len(names) - 2, 128, 128):
            raise ValueError("Incorrect forecast batch")
        for j, i in enumerate(range(0, len(h), 3)):
            r = slice(i, i + 3)
            end = int(h[i + 2])
            clocks.append((t, end, int(far[j])))
            values.append(measure(y[r], b[r], c[r], end, None if p is None else p[j]))
    if probe is not None:
        probe.finish()
    issue, lead, far = np.array(clocks).T
    data = np.stack(values)
    result = {
        "group": group,
        "maps": timing_paths.CENTER[group],
        "reference": timing_stability.BASELINE[group],
        "columns": list(COLUMNS),
        "probe": None if probe is None else probe.pin,
        "code": digest(Path(__file__)),
        "reader": digest(Path(timing_paths.__file__)),
    }
    ticks = issue + lead if group == "triplets" else issue
    for key in ("all", "separated") if group == "triplets" else ("all",):
        view = card["separate"] if key == "separated" else card
        active = far.astype(bool) if key == "separated" else np.ones(len(lead), bool)
        target = result[key] = {}
        for label, sel in (("earlier", lead < 36), ("late", lead >= 36)):
            idx = active & sel
            rows = {
                k: describe(data[idx, j], ticks[idx], names)
                for j, k in enumerate(STRATA)
            }
            signed = view[label]["two_hour20"]
            for field, kind in [("wet", "retained"), ("clear", "stale")]:
                if rows["common"][field] != signed[kind]["eligible"]:
                    raise ValueError("Confirmed cells disagree with the primary score")
            target[label] = rows
    return result


def save(root: Path, result: dict) -> None:
    folder = root / "unified" / "timing-skill" / result["group"]
    folder.mkdir(exist_ok=True, parents=True)
    tag = result["probe"] or "centered"
    LOG.info(
        "Two-hour ranking %s %s",
        result["group"],
        freeze(folder / f"{tag}.json", result),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=timing_paths.CENTER)
    a = ap.parse_args()
    save(a.root, report(a.root, a.group))
