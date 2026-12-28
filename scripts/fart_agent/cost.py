"""Time the same 3 km, four-hour numerical calculation across the national extent.

A diagnostic benchmark only. No stitching, interpolation across seams, changes
to weather decisions, release, or comparison with future observations.
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import platform
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import environment, footprint, issue, motion, water
from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)
SOURCE: dict | None = None
PRODUCTS = ("reflectivity", "total_mm", "coverage")


def usage() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (
        2**20 if platform.system() == "Darwin" else 1024
    )


def setup(home: Path, pin: str) -> None:
    global SOURCE
    cv2.setNumThreads(1)
    _, SOURCE = footprint.read(home, pin)


def compute(z: dict) -> tuple:
    """Run both diagnostics and the four-hour physical forecast from scratch."""
    if not np.isfinite(z["radar"][:, 0]).any(axis=(1, 2)).all():
        raise ValueError("No radar anywhere in at least one full input window")
    start = time.monotonic()
    air = environment.analyze(z)
    echo = motion.analyze(z["radar"], air)
    finish = time.monotonic()
    fields, stats = water.drive(z, air, echo, [])
    issue.validate(fields, stats)
    timing = [finish - start, time.monotonic() - finish]
    return fields, stats, timing


def solve(index: tuple[int, int]) -> tuple:
    y, x = index
    if SOURCE is None:
        raise RuntimeError("Missing data")
    z = footprint.shift(SOURCE, y, x)
    result = {"row": int(y), "col": int(x)}
    tick = time.process_time()
    try:
        forecast, stats, elapsed = compute(z)
    except ValueError as exc:
        result.update(rejected=str(exc), cpu=time.process_time() - tick, peak=usage())
        return result, None
    result.update(
        cpu=time.process_time() - tick,
        peak=usage(),
        setup=elapsed[0],
        solve=elapsed[1],
        gauges=stats["gauge_count"],
        scale=stats["rain_scale"],
        residual=max(h["residual_per_cell_mm"] for h in stats["hours"]),
        low_density=sum(h["low_density"] for h in stats["hours"]),
    )
    return result, np.stack([forecast[k] for k in PRODUCTS])


def repeated(active: np.ndarray, windows: list, hour: int) -> dict:
    """Use the min and max across ALL estimates, counting an overlapped cell once."""
    if hour not in f.HOURS or active.ndim != 2 or active.dtype != bool:
        raise ValueError("Invalid overlap domain")
    offered = np.zeros(active.shape, "u1")
    count = offered.copy()
    low = np.full((len(PRODUCTS), *active.shape), np.inf, "f")
    high = -low
    visited = set()
    for position, outputs in windows:
        y, x = position["row"], position["col"]
        if (
            (y, x) in visited
            or min(y, x) < 0
            or y + f.N > active.shape[0]
            or x + f.N > active.shape[1]
        ):
            raise ValueError("Invalid or repeated tile")
        visited.add((y, x))
        s = np.s_[y : y + f.N, x : x + f.N]
        offered[s] += 1
        if outputs is None:
            continue
        if outputs.shape != (len(PRODUCTS), len(f.HOURS), f.N, f.N):
            raise ValueError("Wrong forecast dimensions")
        a = outputs[:, hour - 1]
        if not np.isfinite(a).all():
            raise ValueError("Incomplete trial window")
        count[s] += 1
        box = (slice(None), *s)
        np.minimum(a, low[box], out=low[box])
        np.maximum(a, high[box], out=high[box])
    if (offered[active] == 0).any():
        raise ValueError("Incomplete test schedule")
    ok = active & (count > 0)
    overlap = ok & (count >= 2)
    supported = overlap & (low[2] >= 0.50)
    stats = {
        "hour": hour,
        "active": int(active.sum()),
        "produced": int(ok.sum()),
        "initial_support_in_all": int((ok & (low[2] >= 0.50)).sum()),
        "planned_overlap": int((active & (offered >= 2)).sum()),
    }
    for name, mask in (("common", overlap), ("both_supported", supported)):
        qpf = high[1][mask] - low[1][mask]
        row = {
            "count": int(mask.sum()),
            "at_least_1mm_apart": int((qpf >= 1.0).sum()),
            "max_mm_apart": float(qpf.max(initial=0)),
        }
        for minimum in (5, 20, 35):
            wet = mask & (high[0] >= minimum)
            row[str(minimum)] = {
                "one_or_more": int(wet.sum()),
                "different": int((wet & (low[0] < minimum)).sum()),
            }
        stats[name] = row
    return stats


def confirm(home: Path, data: dict) -> list:
    """Prove the expanded observation packet reproduces the original control."""
    t = footprint.TIME
    seal = f.check(home / f"sealed-{t}.json", footprint.SEAL)
    issue.plan(home, t, seal["plan"])
    rec = f.check(home / t / "issued.json", seal["forecast"])
    path = home / t / "physics.npz"
    if f.hash_file(path) != rec["arms"]["physics"]["fields"]:
        raise ValueError("Wrong control")
    z = footprint.shift(data, footprint.Y0, footprint.X0)
    control, _, timing = compute(z)
    with np.load(path, allow_pickle=False) as saved:
        if set(saved) != set(control) or any(
            not np.array_equal(saved[k], v) for k, v in control.items()
        ):
            raise ValueError("Numerical replay changed")
    return timing


def run(home: Path, pin: str, workers: int) -> str:
    if workers < 1 or workers > 8:
        raise ValueError("Unexpected worker budget")
    cv2.setNumThreads(1)
    p, z = footprint.read(home, pin)
    sanity = confirm(home, z)
    jobs = [
        (y, x)
        for y in p["rows"]
        for x in p["cols"]
        if z["active"][y : y + f.N, x : x + f.N].any()
    ]
    if len(jobs) != p["windows"]:
        raise ValueError("Different number of active regions")
    LOG.info("Checked 13 fields against the sealed four-hour control")
    t = time.monotonic()
    records = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=setup,
        initargs=(home, pin),
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        for k, record in enumerate(pool.map(solve, jobs), 1):
            records.append(record)
            if k % 10 == 0:
                LOG.info(
                    "%d / %d measured in %.2f s", k, len(jobs), time.monotonic() - t
                )
    elapsed = time.monotonic() - t
    overlaps = [repeated(z["active"], records, h) for h in f.HOURS]
    good = sum(fields is not None for _, fields in records)
    LOG.info(
        "%d / %d full four-hour solves, %.2f wall seconds", good, len(jobs), elapsed
    )
    return f.record(
        home / "national-cost" / f"timing-{workers}.json",
        {
            "packet": pin,
            "program": f.hash_file(Path(__file__)),
            "pilot_control": sanity,
            "windows": [r for r, _ in records],
            "success": good,
            "hourly": overlaps,
            "cpu": sum(r["cpu"] for r, _ in records),
            "wall": elapsed,
            "workers": workers,
            "parent_peak_mib": usage(),
            "worker_peak_mib": max(r["peak"] for r, _ in records),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("pin")
    parser.add_argument("workers", type=int)
    LOG.info("Cost check %s", run(**vars(parser.parse_args())))
