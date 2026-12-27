"""Audit stored FART daily precipitation chances against the other displayed grids.

A 24-hour window ending at F24 contains F01–24 and all 19 six-hour
intervals ending at F06–24. The same endpoints move forward every hour.
Compare packed values after storage. No inferred amounts or gauge outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from collections import deque
from pathlib import Path

import numpy as np

from pipeline.plains import grids
from pipeline.plains.products import WET_DAY
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
PRODUCTS = ("pop_1h", "pop_6h", WET_DAY, "liquid_ge05", "liquid_ge1")


def verify(
    day: np.ndarray, prior: deque, six: deque, half: np.ndarray, inch: np.ndarray
) -> dict:
    if len(prior) != 24 or len(six) != 19:
        raise ValueError("Missing comparison hours")
    if any(
        a.shape != day.shape or a.dtype.kind != "i" or a.min() < 0 or a.max() > 10000
        for a in [day, half, inch, *prior, *six]
    ):
        raise ValueError("Invalid packed probability")
    peak = half.copy()
    for row in [*prior, *six]:
        np.maximum(peak, row, out=peak)
    if np.any(inch > half) or np.any(day < peak):
        raise ValueError("Inconsistent probability across periods or thresholds")
    return {
        "values": len(day),
        "sha": hashlib.sha256(day.tobytes()).hexdigest(),
        "min": int(day.min()),
        "max": int(day.max()),
        "equal": int(np.count_nonzero(day == peak)),
        "strict": int(np.count_nonzero(day > peak)),
    }


def audit(root: Path, stamp: str, need: int = 60) -> dict:
    rd = grids.Reader(root, stamp)
    end = min(60, rd.ready)
    if (
        not rd.storage
        or not 24 <= need <= 60
        or end < need
        or rd.hours.get(WET_DAY) != list(range(24, end + 1))
        or any(grids.precision(k) != (100, 0) for k in PRODUCTS)
    ):
        raise ValueError("Missing expected stored daily forecast")

    def row(name: str, h: int) -> np.ndarray:
        if h not in rd.hours[name]:
            raise ValueError("Missing published hour")
        a = rd.storage.read(name, h)
        if a.shape != (rd.cells,):
            raise ValueError("Wrong forecast grid size")
        return a

    hourly, six = deque(maxlen=24), deque(maxlen=19)
    results = {}
    for h in range(1, end + 1):
        hourly.append(row("pop_1h", h))
        if h >= 6:
            six.append(row("pop_6h", h))
        if h >= 24:
            results[str(h)] = verify(
                row(WET_DAY, h),
                hourly,
                six,
                row("liquid_ge05", h),
                row("liquid_ge1", h),
            )
    return {
        "run": stamp,
        "ready": rd.ready,
        "cells": rd.cells,
        "total": sum(v["values"] for v in results.values()),
        "hundredths_pct": results,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("stamp")
    a.add_argument("output", type=Path)
    a.add_argument("--through", type=int, default=60)
    args = a.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = audit(args.root, args.stamp, args.through)
    write(args.output, data)
    LOG.info("F%02d %s verified %s values", data["ready"], args.stamp, data["total"])
