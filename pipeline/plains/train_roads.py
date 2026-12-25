"""Test the information in roadside air readings by withholding airport sites.

A target is the small-scale departure from the nearby reports at valid time.
For h>0 these later observations appear *only* in the target. This experiment
measures spatial information. Independent forecast tests score the complete
adjusted prediction separately at thermometers outside the airport network.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import hads, rwis
from .archive import catalog
from .observations import instant
from .records import surface_history, target_ids
from .road_adjustment import (
    AIRPORTS,
    CAP,
    INPUTS,
    LEADS,
    MAX_LEAD,
    RURAL,
    SITES,
    Adjustment,
    Background,
    Influence,
    anomalies,
    background,
    clock,
)
from .training import TrainingBudget, parse_date

LOG = logging.getLogger(__name__)
START = parse_date("2020-04-01")
SPLIT = parse_date("2025-01-01")
END = parse_date("2026-01-01")
FOLDS = 6


def chunks(
    first: int, end: int, stride: int, rural: bool = False
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]:
    """Batch by time to keep training independent of the archive size."""
    roads = (hads if rural else rwis).history(first, end)
    available = np.isfinite(roads[..., 0]).sum(1) >= 12
    if rural:
        available[0] = False
    available[-MAX_LEAD:] = False
    budget = TrainingBudget()
    for i in range(0, len(roads), 24 * 56):
        take = i + np.flatnonzero(available[i : i + 24 * 56])[::stride]
        if not len(take):
            continue
        budget.yield_capacity()
        origin = max(0, i - int(rural))
        data = surface_history(first + origin, first + int(take[-1]) + MAX_LEAD)[..., :4]
        for offset in range(0, len(take), 384):
            indices = take[offset : offset + 384]
            stamps = indices[:, None] - origin + LEADS
            prior = data[indices - origin - 1, :, :2].astype(np.float32) if rural else None
            yield indices + first, roads[indices], data[stamps].astype(np.float32), prior


def instruments(first: int, end: int, rural: bool = False) -> tuple[Adjustment, int]:
    """Estimate site and time-of-day offsets using only earlier observations."""
    sites = RURAL if rural else SITES
    projected = Background(AIRPORTS, sites)
    residual, times = [], []
    for t, data, s, previous in chunks(first, end, 5, rural):
        times.append(t)
        residual.append(anomalies(data, background(projected, s[:, 0], data, previous), rural))
    if not times:
        raise ValueError("No RWIS training records")
    dates = np.concatenate(times)
    x = clock(dates)
    y = np.concatenate(residual)
    coef = np.empty((len(sites), x.shape[1], 2), np.float32)
    trust = np.zeros((len(sites), 2), np.float32)
    for j in range(2):
        known = np.isfinite(y[..., j])
        count = known.sum(0)
        rhs = (np.nan_to_num(y[..., j]).clip(-6, 6)).T @ x
        gram = np.einsum("nt,ti,tj->nij", known.T.astype(np.float32), x, x, optimize=True)
        ridge = (80 + 0.03 * count)[:, None, None] * np.eye(x.shape[1])
        coef[..., j] = np.linalg.solve(gram + ridge, rhs[..., None])[..., 0]
        errors = np.nansum(abs(y[..., j] - x @ coef[..., j].T), axis=0) / count.clip(1)
        trust[:, j] = np.where(count >= 100, (count / (count + 150)) * np.clip((5.2 - errors) / 3, 0, 1), 0)
    model = Adjustment(
        coef,
        trust,
        np.zeros((MAX_LEAD + 1, INPUTS, 2), np.float32),
        np.zeros((MAX_LEAD + 1, 2), np.float32),
        {},
        rural,
    )
    return model, len(dates)


def examples(
    first: int, end: int, model: Adjustment, stride: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At each time omit one spread-out group, including it nowhere in the predictor."""
    local = target_ids(catalog()["surface"], in_state=True)
    split = np.array_split(np.random.default_rng(7281).permutation(local), FOLDS)
    folds = []
    for indices in split:
        keep = np.setdiff1d(np.arange(len(AIRPORTS)), indices)
        rest = AIRPORTS[keep]
        targets = AIRPORTS[indices]
        back = Background(rest, targets)
        folds.append(
            (
                indices,
                keep,
                back,
                Background(rest, model.sites),
                Influence(targets, back.distance, model.sites),
            )
        )
    all_x, all_y, all_t = [], [], []
    rng = np.random.default_rng(621)
    for t, data, s, previous in chunks(first, end, stride, model.rural):
        assigned = rng.integers(0, FOLDS, len(t))
        for i, (indices, keep, back, road, projection) in enumerate(folds):
            matched = assigned == i
            if not matched.any():
                continue
            when = t[matched]
            block = s[matched]
            initial = block[:, 0][:, keep]
            past = previous[matched][:, keep] if previous is not None else None
            reference = background(road, initial, data[matched], past)
            diff = model.departures(data[matched], reference, when)
            wind = back.estimate(initial)[..., 2:4]
            x = projection.features(diff, model.trust, wind, when)
            # The future, including the surrounding stations, is a label only.
            future = block[:, :, keep, :2].reshape(-1, len(keep), 2)
            compare = back.estimate(future).reshape(len(when), len(LEADS), len(indices), 2)
            truth = block[:, :, indices, :2] - compare
            available = (np.abs(x).max(-1) > 0.02) & (back.distance[None, :] > 6)
            all_x.append(x[available])
            all_y.append(truth.transpose(0, 2, 1, 3)[available])
            all_t.append(np.broadcast_to(when[:, None], available.shape)[available])
    if not all_x or not sum(map(len, all_x)):
        raise ValueError("No RWIS matches for this period")
    return np.concatenate(all_x), np.concatenate(all_y), np.concatenate(all_t)


def estimate(model: Adjustment, x: np.ndarray, y: np.ndarray) -> None:
    for i, h in enumerate(LEADS):
        for j in range(2):
            truth = y[:, i, j]
            ok = np.isfinite(truth)
            design = x[ok]
            ridge = 0.015 * len(design) + 50
            model.coef[h, :, j] = np.linalg.solve(
                design.T @ design + ridge * np.eye(INPUTS), design.T @ truth[ok].clip(-9, 9)
            )


def choose(truth: np.ndarray, adjustment: np.ndarray, time: np.ndarray) -> float:
    """Require repeated improvements across dates before enabling a component."""
    if len(truth) < 10000:
        return 0.0
    blocks = time // (28 * 24)
    ids, locations = np.unique(blocks, return_inverse=True)
    count = np.bincount(locations)
    if len(ids) < 8:
        return 0.0
    raw = abs(truth)
    best, weight = 0.0, 0.0
    for w in (0.25, 0.5, 0.75, 1.0):
        gain = raw - abs(truth - w * adjustment)
        monthly = np.bincount(locations, weights=gain)[count >= 250]
        if len(monthly) < 8 or np.mean(monthly > 0) < 0.67:
            continue
        skill = float(gain.mean() / max(0.01, raw.mean()))
        if skill > max(0.003, best):
            best, weight = skill, w
    return weight


def score(model: Adjustment, first: int, end: int, select: bool = False) -> dict:
    x, y, t = examples(first, end, model, 1)
    report = {}
    for i, h in enumerate(LEADS):
        output = {}
        pred = np.clip(x @ model.coef[h], -CAP, CAP)
        for j, label in enumerate(("temperature", "dewpoint")):
            ok = np.isfinite(y[:, i, j])
            truth = y[ok, i, j]
            if select:
                candidate = choose(truth, pred[ok, j], t[ok])
                model.gain[h, j] = min(candidate, model.gain[LEADS[i - 1], j]) if i else candidate
            base, adjusted = abs(truth), abs(truth - model.gain[h, j] * pred[ok, j])
            output[label] = {
                "n": int(ok.sum()),
                "base": float(base.mean()),
                "adjusted": float(adjusted.mean()),
                "gain": float(model.gain[h, j]),
            }
        report[str(h)] = output
        LOG.info("Gap check F%02d %s", h, output)
    return {
        "first": instant(first).isoformat(),
        "end": instant(end).isoformat(),
        "selection": select,
        "times": len(np.unique(t)),
        "by_hour": report,
    }


def train(path: Path, rural: bool = False) -> None:
    model, periods = instruments(START, SPLIT, rural)
    x, y, t = examples(START, SPLIT, model, 3)
    estimate(model, x, y)
    LOG.info(
        "Fit %d examples at %d hours using %d calibrated instruments",
        len(x),
        len(np.unique(t)),
        (model.trust[:, 0] > 0).sum(),
    )
    selection = score(model, SPLIT, END, True)
    for i in range(3, MAX_LEAD + 1):
        w = (i - 3) / 3
        model.coef[i] = (1 - w) * model.coef[3] + w * model.coef[6]
        model.gain[i] = (1 - w) * model.gain[3] + w * model.gain[6]
    model.info = {
        "training_start": START,
        "training_end": SPLIT,
        "selection_end": END,
        "training_hours": periods,
        "sample_count": len(x),
        "selection": selection,
    }
    model.save(path)
    path.with_suffix(".json").write_text(json.dumps(model.info, allow_nan=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--rural", action="store_true")
    ap.add_argument("--start", type=parse_date, default="2026-01-01")
    ap.add_argument("--end", type=parse_date, default="2026-12-20")
    args = ap.parse_args()
    if args.test:
        model = Adjustment.load(args.path)
        if model.info["selection_end"] > args.start:
            raise ValueError("Overlapping verification")
        result = score(model, args.start, args.end)
        args.test.write_text(json.dumps(result, allow_nan=False, indent=2))
    else:
        train(args.path, args.rural)
