"""Measure headroom for 48 more national echo evaluations on one launch.

Test a possible scheduling change in isolation. Include the regular product
history, all pressure levels, ceilings and uncertainty ranges. Do not touch
public forecast directories, the system service or its resource allocation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.conditions import CeilingFastCompanion, RangesFastCompanion
from pipeline.plains.products import Derive, Hour
from scripts.fart_lifetime import runtime, weather
from scripts.fart_moisture import environment
from scripts.fart_moisture.forecasts import BASE, sha

LOG = logging.getLogger(__name__)
CEIL = "ec65595045e684d0e71b1b596a228c8e63a195a5c049d83a6693f801772aa270"
RANGES = "9ee310b6704d402279e59e41ee75426bcd7d39f5f6fdf75d8be3e204429380bc"


def weights(key: str, pin: str) -> Path:
    p = BASE.parent / f"fart-{key}-fast-v1"
    if sha(p / "manifest.json") != pin:
        raise ValueError("Unrecognized companion")
    for name, digest in json.loads((p / "manifest.json").read_bytes())["files"].items():
        if sha(p / name) != digest:
            raise ValueError("Companion changed")
    return p


def digest(hour: Hour, engine: Derive) -> dict:
    fields = dict(hour.fields)
    for k, a in hour.directions.items():
        fields["direction_" + k] = a
    for k in ("temperature", "pressure", "prob", "total"):
        fields["latest_" + k] = getattr(engine, k)[-1]
    return {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in fields.items()}


def run(folder: Path, dest: Path, rows: int, cols: int, repeats: int) -> None:
    if dest.exists() or not (
        1 <= repeats <= 8 and 48 <= rows <= 500 and 48 <= cols <= 800
    ):
        raise ValueError("Invalid private timing request")
    runtime.verify(folder)
    ceiling = CeilingFastCompanion(weights("ceiling", CEIL), {}, {})
    ranges = RangesFastCompanion(weights("ranges", RANGES), {}, {})
    grid = environment.Grid.strip(
        environment.Weights(), slice(320, 320 + rows), slice(740, 740 + cols)
    )
    elev = grid.patch.elev
    points = grid.patch.layout.points
    results = {}
    for key in ("473545-13", "473674-36", "473605-60"):
        start, lead = map(int, key.split("-"))
        _, now, times, surf, air, _ = environment.station_launch(
            folder, {"issue": start, "lead": lead, "key": key}
        )
        h = int(times[-1])
        core = grid.core(surf[-1], h, now + h)
        upper = grid.profile(air[-1])
        raw = core.copy()
        early = core[:, :9].copy()
        rate = raw[:, 10] * raw[:, 11]
        for x in (core, upper, raw, early, rate, elev, points):
            x.setflags(write=False)
        # Prior values are identical for both paths. Repetition is only
        # to populate the real 6- and 24-hour window lengths for timing.
        old = Derive(elev)
        for t in range(h):
            old.surface(t, raw, precip_rate=rate)
        records = []
        expected = None
        altitude = partial(ceiling.forecast, now + h, h, core, elev)
        for i in range(2 + 2 * repeats):
            mode = (i // 2 + i % 2) % 2
            engine = copy.copy(old)
            for label in ("temperature", "pressure", "prob", "total"):
                setattr(engine, label, list(getattr(old, label)))
            cpu = time.process_time()
            tick = time.perf_counter()
            if mode:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    job = pool.submit(altitude)
                    frame = engine.hour(h, raw, upper, precip_rate=rate)
                    frame.fields["ceil"] = job.result()
            else:
                frame = engine.hour(h, raw, upper, precip_rate=rate)
                frame.fields["ceil"] = altitude()
            first = time.perf_counter()
            frame.fields.update(ranges.fields(now + h, h, points, early, core, raw))
            wall = time.perf_counter() - tick
            spent = time.process_time() - cpu
            actual = digest(frame, engine)
            del frame
            if expected is None:
                expected = actual
            if actual != expected or engine.next_hour != h + 1:
                raise ValueError("Different products or chronology")
            if i >= 2:
                records.append(
                    {
                        "async": bool(mode),
                        "wall": wall,
                        "cpu": spent,
                        "without_ranges": first - tick,
                    }
                )
        results[key] = {"records": records, "digests": expected}
        LOG.info(
            "F%02d %d fields, %.3f and %.3f s",
            h,
            len(expected),
            *[
                np.median([r["wall"] for r in records if r["async"] == m])
                for m in (False, True)
            ],
        )
    weather.keyfile(
        dest,
        {
            "cells": len(elev),
            "code": sha(Path(__file__)),
            "results": results,
            "inputs": runtime.PINS["input.sha256"],
        },
    )
    LOG.info("Sealed private product timings %s", sha(dest))


if __name__ == "__main__":
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--rows", type=int, default=320)
    cli.add_argument("--cols", type=int, default=400)
    cli.add_argument("--repeats", type=int, default=3)
    a = cli.parse_args()
    run(a.folder, a.dest, a.rows, a.cols, a.repeats)
