"""Adjudicate persistence on identical prior hits in the sealed echo study.

Only diagnostic. Reopening the same hours with a more restrictive mask helps
explain why forecasts gained or lost hits. It cannot validate a new method.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import samples
from scripts.fart_moisture import sequence_report as report
from scripts.fart_moisture import sequence_run as run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SCORES = "863f3b370cb9333f752d2e9663f06636db70def6d019a8e299c506d3474693f1"
POINTS = ("r27e", "soundings", "P170", "field", "candidate")
TARGETS = (5, 20, 35)
LABELS = ("cleared", "retained", "onset", "dry")


def observations(root: Path):
    """Stream only the saved forecasts passing the seal, and match by hour."""
    rows, paths = run.roster(root)
    issued = root / "issued"
    path = issued / "complete.json"
    if sha(path) != report.ISSUED:
        raise ValueError("Unknown set of forecasts")
    roster = json.loads(path.read_bytes())
    if roster["lock"] != report.SEAL:
        raise ValueError("Outcome file and plan do not match")
    number = 0
    for start in range(0, len(rows), run.GROUP):
        file = issued / f"b{start:04d}.npz"
        if sha(file) != roster["files"][file.name]:
            raise ValueError("Corrupt forecast")
        with np.load(file, allow_pickle=False) as a:
            maps, at, valid, initial, site, lead = (
                a[k] for k in ("maps", "at", "valid", "issues", "sites", "leads")
            )
        expected = [x for group in rows[start : start + run.GROUP] for x in group]
        if len(maps) != len(expected):
            raise ValueError("Missing forecasts")
        for i, (name, j) in enumerate(expected):
            key = (name, j["issue"], j["lead"])
            if (site[i], initial[i], lead[i]) != key or valid[i] != j["valid"]:
                raise ValueError("Mismatched timing")
            station = paths[key].copy()
            station["path"] = str(
                (root / "observed" / name / f"{j['valid']}.npz").resolve()
            )
            reference = samples.observed(j, station, at[i])
            yield number, name, j, maps[i], reference
            number += 1
    if number != run.SIZE:
        raise ValueError("Missing forecasts")


def compare(
    prior: np.ndarray,
    later: np.ndarray,
    before: np.ndarray,
    after: np.ndarray,
    level: float,
) -> np.ndarray:
    """Counts across same-support cells where both forecasts were correct at t-1.

    Axes are comparison, transition and [denominator, reference wet, selected wet].
    Correct dry predictions are used to measure first onset and false initiation.
    """
    if (
        prior.shape != later.shape
        or before.shape != after.shape
        or prior.ndim != 3
        or prior.shape[1:] != before.shape
        or len(prior) < 2
    ):
        raise ValueError("Mismatched grids")
    both = np.isfinite(before) & np.isfinite(after)
    if not np.isfinite(prior[:, both]).all() or not np.isfinite(later[:, both]).all():
        raise ValueError("Missing predictions on overlap")
    common = (prior >= level) == (before >= level)
    ok = both & common[:-1] & common[-1]
    active = later >= level
    counts = np.empty((len(prior) - 1, len(LABELS), 3), "i4")
    transition = np.where(
        before >= level, np.where(after >= level, 1, 0), np.where(after >= level, 2, 3)
    )
    for i in range(len(LABELS)):
        cells = ok & (transition == i)
        for j, a in enumerate([cells, cells & active[:-1], cells & active[-1]]):
            counts[:, i, j] = a.sum((-2, -1))
    return counts


def summarize(counts: np.ndarray, when: np.ndarray) -> dict:
    pooled = report.resample(counts, when)
    output = {}
    for i, name in enumerate(POINTS[:-1]):
        d = {}
        for j, value in enumerate(TARGETS):
            changes = {}
            for k, event in enumerate(LABELS):
                den, a, b = pooled[:, i, j, k].T
                p = report.m.ratio(a, den)
                q = report.m.ratio(b, den)
                changes[event] = {
                    "cells": int(den[0]),
                    "baseline_wet": report.rounded(p[0]),
                    "candidate_wet": report.rounded(q[0]),
                    "delta_wet": report.score(q - p),
                }
            d[str(value)] = changes
        output[name] = d
    return output


def run_test(root: Path) -> None:
    if sha(root / "scores.npz") != SCORES:
        raise ValueError("Unrecognized scores")
    with np.load(root / "scores.npz", allow_pickle=False) as data:
        row, valid, leads, offset = (
            data[v] for v in ("row", "valid", "leads", "offset")
        )
    test = [run.METHODS.index(k) for k in POINTS]
    history = None
    totals = []
    for ix, name, j, maps, obs in observations(root):
        current = maps[test]
        key = (name, j["issue"], j["lead"])
        if valid[ix] != j["valid"] or leads[ix] != key[2]:
            raise ValueError("Incompatible matched sequence")
        if (
            history is not None
            and history[0] == (name, key[1], key[2] - 1)
            and j["offset"] > 0
        ):
            if row[len(totals)] != ix:
                raise ValueError("Wrong hour pair")
            totals.append(
                np.stack(
                    [compare(history[1], current, history[2], obs, h) for h in TARGETS],
                    axis=1,
                )
            )
        history = (key, current.copy(), obs)
        if (ix + 1) % 1000 == 0:
            LOG.info("Matched %s/%s", ix + 1, run.SIZE)
    if len(totals) != len(row):
        raise ValueError("Incomplete transition sample")
    counts = np.stack(totals)
    out = {"score": SCORES, "pairs": len(counts)}
    for label, keep in [("late", leads[row] >= 36), ("short", leads[row] < 36)]:
        out[label] = summarize(counts[keep], (valid - offset)[row][keep])
    run.write(root / "common.json", out)
    LOG.info("Paired common-hit check %s", out["late"]["r27e"]["20"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run_test(p.parse_args().root)
