"""Issue the same five local allocations on the registered development samples."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    arrays,
    choices,
    history_maps,
    lagged,
    timing_paths,
    transport,
    wind_archive,
    window_maps,
)
from scripts.fart_unified import nearby_flow as flow

LOG = logging.getLogger(__name__)
EDGE = 32
PREFIX = "nearby-"
TOTALS = ("eligible", "wet", "swaps", "length", "squared_length")
BOUNDARIES = ("eligible", "regional", "local")


def regional(x: np.ndarray, ok: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Whole-cutout rank at the same score and protected cells. Diagnostic only."""
    allowed = ok & (x >= 5) & (x < 35)
    ids = np.flatnonzero(allowed)
    score = (rate + (x - 5.0) / 30.0).ravel()[ids]
    values = x.ravel()[ids]
    order = np.lexsort((values, score))
    result = x >= 20
    result.flat[ids[order]] = np.sort(values) >= 20
    return result


def border(
    x: np.ndarray, ok: np.ndarray, rate: np.ndarray, out: np.ndarray
) -> np.ndarray:
    """Remove the westernmost 96 km after steering, testing allocation only."""
    full = regional(x, ok, rate)
    crop = np.s_[:, EDGE:]
    cut = x[crop], ok[crop], rate[crop]
    change = regional(*cut) != full[crop]
    local = (flow.exchange(*cut)[0] >= 20) != (out[crop] >= 20)
    eligible = ok[crop] & (x[crop] >= 5) & (x[crop] < 35)
    if np.any((change | local) & ~eligible) or np.any(local[:, flow.HALO :]):
        raise ValueError("Allocation beyond its neighborhood")
    cols = np.stack((eligible, change, local), -1)
    return np.stack(
        [z.sum((0, 1)) for z in np.split(cols, [flow.RADIUS, flow.HALO], axis=1)]
    )


def allocate(row: choices.Pair, previous: np.ndarray, motion: tuple) -> tuple:
    row.validate(row.m)
    ix, uv, known = motion
    if (
        not np.array_equal(ix, np.flatnonzero(row.h >= flow.START))
        or uv.shape != (len(ix), 32, 32, 2)
        or known.shape != uv.shape[:-1]
        or previous.shape != (len(row.h), 2, 128, 128)
        or previous.dtype != np.uint8
        or np.any((previous[ix] != lagged.UNKNOWN) != row.mask[ix, None])
    ):
        raise ValueError("Inconsistent issue or hours")
    budget = np.stack(
        [
            flow.limit(b, m, w, int(h))
            for b, m, w, h in zip(row.b, row.m, row.mask, row.h, strict=True)
        ]
    )
    maps = {k: (row.m if k == "rank" else budget).copy() for k in flow.KEYS}
    selected = (*flow.RANKERS, "rank")
    exposure = np.zeros((len(selected), len(TOTALS)), "d")
    crop = np.zeros((3, len(BOUNDARIES)), "i8")
    for t, winds, mask in zip(ix, uv, known, strict=True):
        if not np.any(
            row.mask[t] & (previous[t, 0] >= 80) & (row.m[t] >= 5) & (row.m[t] < 35)
        ):
            continue
        ok, score = flow.history(previous[t], row.mask[t], winds, mask)
        if not ok.any():
            continue
        for j, key in enumerate(selected):
            before = row.m[t] if key == "rank" else budget[t]
            rate = score["wind" if key == "rank" else key]
            out, stats = flow.exchange(before, ok, rate)
            maps[key][t] = out
            exposure[j] += stats
            if key == "rank":
                crop += border(before, ok, rate, out)
    for key, m in maps.items():
        parent = row.m if key == "rank" else budget
        row.validate(m)
        if (
            not np.array_equal(m >= 5, row.m >= 5)
            or not np.array_equal((m >= 20).sum((1, 2)), (parent >= 20).sum((1, 2)))
            or np.any((m != parent) & (row.h[:, None, None] < flow.START))
        ):
            raise ValueError("Lost an intensity or protected lead")
    return maps, exposure, crop


def issue(root: Path, g: str, pin: str) -> None:
    if flow.START != wind_archive.START or g not in history_maps.PRIOR:
        raise ValueError("Private calendars only")
    cv2.setNumThreads(1)
    reader = history_maps.Forecasts(root, g)
    wind = wind_archive.Source(root, g, pin, reader.issues)
    policy = {
        "code": digest(Path(__file__)),
        "pressure": pin,
        "previous": history_maps.PRIOR[g],
        "parent": timing_paths.CENTER[g],
        "area_width": flow.COUNT_WIDTH,
        "history_width": flow.HISTORY_WIDTH,
        "distance": flow.RADIUS,
        "iterations": flow.PASSES,
        "start": flow.START,
        "sensitivity": [flow.GAIN, flow.FREE, flow.LIMIT, flow.SOFT],
        "versions": {
            m.__name__: digest(Path(m.__file__))
            for m in (history_maps, flow, wind_archive, lagged, transport, window_maps)
        },
    }
    writers = {
        k: window_maps.Writer(
            root, g, PREFIX + k, {**policy, "method": k}, reader.issues
        )
        for k in flow.KEYS
    }
    totals = np.zeros((len(flow.RANKERS) + 1, len(TOTALS)), "d")
    edges = np.zeros((3, len(BOUNDARIES)), "i8")
    for j, t in enumerate(reader.issues, 1):
        row, previous = reader.get(t)
        if row.t != t or arrays.training_split(t, row.h) != (
            2024 if g == "extra" else 2025
        ):
            raise ValueError("Different historical weather")
        maps, stats, edge = allocate(row, previous, wind.get(row))
        totals += stats
        edges += edge
        for k, m in writers.items():
            m.save(row, maps[k])
        if j == 1 or j % 12 == 0:
            LOG.info(
                "%s allocating %d/%d swaps %d", g, j, len(reader.issues), totals[2, 2]
            )
    result = {
        "method": policy,
        "totals": {
            k: dict(zip(TOTALS, v.tolist(), strict=True))
            for k, v in zip((*flow.RANKERS, "rank"), totals, strict=True)
        },
        "boundary_columns": list(BOUNDARIES),
        "distances_grid": [0, flow.RADIUS, flow.HALO, 128 - EDGE],
        "changes": edges.tolist(),
        "maps": {k: m.finish() for k, m in writers.items()},
    }
    dest = root / "unified" / "steering" / g
    dest.mkdir(parents=True, exist_ok=True)
    LOG.info("Allocation %s %s", g, freeze(dest / "nearby.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=history_maps.PRIOR)
    parser.add_argument("wind")
    a = parser.parse_args()
    issue(a.root, a.group, a.wind)
