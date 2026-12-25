"""Walk forward through the hourly Plains forecast archive with a moving cutoff.

At each selected issue, all earlier hourly forecasts are eligible. Mask
unverified outcomes before fitting. Only after issuing adjusted fields compare
them with later measurements. Use base fields before imaging adjustments here.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import feedback, immediate
from .archive import catalog
from .coverage import HORIZON
from .feedback import CAP, DAYS, FIELDS, GROUPS, LABELS, LEADS, Cases, learn, truth
from .local_bias import Layout, locations
from .observations import instant
from .records import coordinates, surface_history
from .reforecast import HOURS, Replay
from .release import digest
from .training import TrainingBudget
from .verification import station_pixels

LOG = logging.getLogger(__name__)


def recent_blocks(
    cache: Replay, model: immediate.Immediate, selection: bool = False
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Apply the frozen short-term correction once using earlier issues only."""
    from .train_immediate import cases

    dev = model.info["selection"]
    keys = ("inventory", "members", "terrain", "softness", "projection", "calibration", "ids")
    if (not selection and dev["end"] > cache.start) or any(dev[k] != cache.meta[k] for k in keys):
        raise ValueError("Different or overlapping response in the online replay")
    support = Layout.make(locations()[1]).weights
    times = np.arange(cache.start, cache.end)
    blocks = iter(cache.blocks())
    first, last, raw = next(blocks)
    cursor = cache.start
    for rows, x, _ in cases(cache, times, targets=False):
        stamps = times[rows]
        if cursor == last:
            first, last, raw = next(blocks)
        if not (
            first <= cursor
            and stamps[-1] < last
            and np.array_equal(stamps, np.arange(cursor, cursor + len(rows)))
        ):
            raise ValueError("Irregular short-term response replay")
        part = raw[stamps - first].astype(np.float32)
        changes = immediate.expand(model.predict(x), LEADS)
        part[:, 1:] = immediate.apply(part[:, 1:], immediate.project(changes, support))
        yield cursor, cursor + len(rows), part
        cursor += len(rows)
    if cursor != cache.end:
        raise ValueError("Truncated short-term response replay")


def replay(path: Path, stride: int = 23, selection: bool = False, recent: Path | None = None) -> dict:
    cache = Replay(path, independent=not selection)
    if not np.array_equal(LEADS, HOURS[1:]) or stride <= 0:
        raise ValueError("Unexpected replay leads or step")
    sites = catalog()["surface"]
    coords = coordinates(sites)[cache.ids]
    geometry = station_pixels(sites, cache.ids)
    projection = feedback.projection(geometry)
    # Use the true grid cells for checking as well as issuing the adjustments.
    blocks = list(cache.blocks())
    start, end = cache.start, cache.end
    total = end - start
    measurements = surface_history(start, end - 1)[:, cache.ids].astype(np.float32)
    y = truth(measurements)
    del measurements
    shape = (total, len(LEADS), len(cache.ids), len(FIELDS))
    past = np.empty(shape, np.float16)
    stamps = np.arange(start + 24 * 7, end - HORIZON, stride)
    forecast = {}
    model = immediate.Immediate.load(recent) if recent is not None else None
    updating = model is not None and model.gain.any()
    if updating:
        request = set(stamps)
        for first, last, block in recent_blocks(cache, model, selection):
            revised = block[:, 1:]
            past[first - start : last - start] = revised[..., FIELDS]
            for index, issue in enumerate(range(first, last)):
                if issue in request:
                    forecast[issue] = revised[index].copy()
    else:
        for a, b, raw in blocks:
            past[a - start : b - start] = raw[:, 1:, :, FIELDS]
    errors = np.zeros((len(LEADS), len(FIELDS), 3), dtype=np.float64)
    approved = np.zeros((len(GROUPS), len(LABELS)), dtype=int)
    budget = TrainingBudget()
    for j, now in enumerate(stamps):
        budget.yield_capacity()
        t = np.arange(max(start, now - 24 * DAYS), now)
        valid = t[:, None] + LEADS
        observed = y[valid.clip(max=now) - start]
        observed[valid > now] = np.nan
        examples = Cases(t, past[t[0] - start : now - start].astype(np.float32), observed)
        correction = learn(now, examples, coords, projection)
        for row in correction.info["evaluations"]:
            i = GROUPS.index(tuple(row["leads"]))
            for label in row["accepted"]:
                approved[i, LABELS.index(label)] += 1
        # The current forecast and future targets are never passed to learn().
        base = (
            forecast[now]
            if updating
            else next(data[now - a, 1:].astype(np.float32) for a, b, data in blocks if a <= now < b)
        )
        adjusted = np.stack([correction.apply(f, int(h), projection) for f, h in zip(base, LEADS)])
        actual = y[now + LEADS - start]
        known = np.isfinite(actual)
        errors[..., 0] += known.sum(1)
        for index, fields in enumerate((base, adjusted), start=1):
            error = np.abs(fields[..., FIELDS] - actual)
            error[..., len(CAP) :] **= 2
            errors[..., index] += np.nansum(error, axis=1, dtype=np.float64)
        if (j + 1) % 36 == 0:
            LOG.info("Checked %d/%d issues through %s", j + 1, len(stamps), instant(now).date())

    def report(low: int, high: int) -> dict:
        rows = errors[(LEADS >= low) & (LEADS <= high)].sum(0)
        output = {}
        for name, (n, before, after) in zip(LABELS, rows):
            if n and before > 0:
                output[name] = {
                    "n": int(n),
                    "fixed": round(float(before / n), 6),
                    "updated": round(float(after / n), 6),
                    "gain_pct": round(float(100 * (1 - after / before)), 3),
                }
        return output

    return {
        "selection": bool(cache.meta["selection"]),
        "immediate": digest(recent) if updating else None,
        "starts": len(stamps),
        "stride": stride,
        "first": instant(stamps[0]).isoformat(),
        "last": instant(stamps[-1]).isoformat(),
        "method": "Hourly preceding core forecasts and observations available by the issue hour. "
        "Mean absolute error for continuous fields and Brier score for events.",
        "overall": report(1, HORIZON),
        "groups": [
            {
                "first": lo,
                "last": hi,
                "metrics": report(lo, hi),
                "accepted": dict(zip(LABELS, counts.tolist())),
            }
            for (lo, hi), counts in zip(GROUPS, approved)
        ],
        "by_hour": {str(h): report(h, h) for h in LEADS},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--stride", type=int, default=23)
    ap.add_argument("--selection", action="store_true")
    ap.add_argument("--recent", type=Path)
    args = ap.parse_args()
    result = replay(args.path, args.stride, args.selection, args.recent)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    LOG.info("Online skill %s", result["overall"])
