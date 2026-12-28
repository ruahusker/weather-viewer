"""Measure apparent echo-pattern movement within the archived hourly triplets.

Register the same two radar masks for all fields. Movement of the footprint
can include growth, decay and splitting, so this is not an estimate of winds.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.metrics import box
from scripts.fart_storm import cases, clock_replay, placement_run
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
PAD = 32
NAMES = ("radar", "r29a", "active_raw", "possible", "network")
FIELDS = (
    "first",
    "last",
    "east",
    "north",
    "km",
    "stationary_fss",
    "peak_fss",
    "edge",
    "motion_gain",
)
FLOW = (
    "observed_in",
    "predicted_in",
    "entry_hit",
    "observed_out",
    "predicted_out",
    "exit_hit",
    "stayed_wet",
    "kept_wet",
    "became_clear",
    "lingered",
    "became_wet",
    "started",
    "stayed_clear",
    "invented",
)
ROW, COL = np.mgrid[-PAD : PAD + 1, -PAD : PAD + 1]


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "motion"


def correlate(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sum a(r,c) times b(r+dy,c+dx) over valid non-wrapped index pairs."""
    src = np.pad(b.astype("f"), PAD)
    return cv2.matchTemplate(src, a.astype("f"), cv2.TM_CCORR).astype("d")


def transition(
    a: np.ndarray, b: np.ndarray, p: np.ndarray, q: np.ndarray, ok: np.ndarray
) -> np.ndarray:
    """Entry and exit plus per-state evolution on correctly forecast first cells."""
    inside, outside = ok & ~a & b, ok & a & ~b
    forecast_in, forecast_out = ok & ~p & q, ok & p & ~q
    values = [
        inside.sum(),
        forecast_in.sum(),
        (inside & forecast_in).sum(),
        outside.sum(),
        forecast_out.sum(),
        (outside & forecast_out).sum(),
    ]
    for state in (a & b, a & ~b, ~a & b, ~a & ~b):
        use = ok & (p == a) & state
        values.extend([use.sum(), (use & q).sum()])
    return np.array(values, "i4")


def motion(
    a: np.ndarray, b: np.ndarray, valid: np.ndarray, matrix: np.ndarray
) -> np.ndarray:
    """Estimate the translation maximizing 33 km agreement, up to 90 km/h.

    Mask overlap must retain 60% of both squared echo signals and at least
    half the window centers. Do not estimate a direction without 24 wet
    pixels at both times. Zero is eligible, so we do not force movement.
    """
    a = a & valid
    b = b & valid
    out = np.array([a.sum(), b.sum()] + [np.nan] * (len(FIELDS) - 2))
    if min(out[:2]) < 24:
        return out
    n = box(valid, 11)
    keep = valid & (n >= 109)
    if not keep.any():
        return out
    scale = keep / np.maximum(n, 1)
    u, v = [box(z, 11) * scale for z in (a, b)]
    x, y = u * u, v * v
    ex, ey = x.sum(), y.sum()
    if min(ex, ey) < 1.0e-3:
        return out
    dx, dy = (np.stack([COL, ROW], axis=-1) @ np.linalg.inv(matrix).T).transpose(
        2, 0, 1
    )
    km = np.hypot(dx, dy)
    sx, sy = correlate(x, keep), correlate(keep, y)
    eligible = (
        (km <= 90)
        & (sx >= 0.6 * ex)
        & (sy >= 0.6 * ey)
        & (np.rint(correlate(keep, keep)) >= 0.5 * keep.sum())
    )
    fss = np.where(
        eligible, 2 * correlate(u, v) / np.maximum(sx + sy, 1.0e-6), -1.0
    ).clip(-1, 1)
    # Suppress numerical ties from template matching, preferring smaller shifts.
    peak = fss.max()
    if peak < 0:
        return out
    j = np.unravel_index(
        np.argmin(np.where(fss >= peak - 1.0e-6, km, np.inf)), km.shape
    )
    zero = fss[PAD, PAD]
    out[2:] = [dx[j], dy[j], km[j], zero, fss[j], km[j] >= 86, fss[j] - zero]
    return out


def analyze(data: dict) -> dict:
    records = defaultdict(list)
    for i, y in enumerate(data["y"]):
        matrix = d.projection(tuple(map(int, data["at"][i])))
        fields = [
            y >= 20,
            data["base"][i] >= 20,
            data["raw"][i] >= 20,
            (data["zone"][i] >= 2) & data["mask"][i],
        ]
        if "maps" in data:
            fields.append(data["maps"][i] >= 20)
        for a, b in [(0, 1), (1, 2), (0, 2)]:
            ok = np.isfinite(y[a]) & np.isfinite(y[b])
            if not ok.any():
                continue
            records["site"].append(data["site"][i])
            records["lead"].append(int(data["lead"][i]) + b)
            records["row"].append(i)
            records["gap"].append(b - a)
            records["k"].append(b)
            records["motion"].append(
                np.stack(
                    [
                        motion(x[a], x[b], ok, matrix)
                        if b - a == 1
                        else np.full(len(FIELDS), np.nan)
                        for x in fields
                    ]
                )
            )
            records["events"].append(
                np.stack(
                    [
                        transition(fields[0][a], fields[0][b], x[a], x[b], ok)
                        for x in fields[1:]
                    ]
                )
            )
            records["overlap"].append(
                np.stack(
                    [
                        [d.counts(fields[0][s], x[s], ok) for s in (a, b)]
                        for x in fields[1:]
                    ]
                )
            )
    return {k: np.stack(v) for k, v in records.items()}


def process(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method = job
    dest = folder(root) / f"{t}.npz"
    if not dest.exists():
        data = placement_run.read(info, files, arm, t)
        tmp = dest.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, issue=t, method=method, **analyze(data))
        tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as a:
        if str(a["method"]) != method or int(a["issue"]) != t:
            raise ValueError("Unmatched motion assessment")
    return str(t), digest(dest)


def run(root: Path, workers: int) -> None:
    info, files, arm = placement_run.inputs(root)
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "pilot": placement_run.PILOT,
            "labels": placement_run.LABELS,
            "trace": placement_run.TRACE,
            "code": digest(Path(__file__)),
            "sources": {
                k.__name__: digest(Path(k.__file__)) for k in (d, placement_run)
            },
            "fields": FIELDS,
            "names": NAMES,
            "flow": FLOW,
        },
    )
    jobs = [(root, t, info, files, arm, method) for t in cases.launches(info)]
    docs = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for j, (t, pin) in enumerate(pool.map(process, jobs), 1):
            docs[t] = pin
            LOG.info("Motion %d/24 t=%s", j, t)
    LOG.info(
        "Motion complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": docs}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    run(args.root, args.workers)
