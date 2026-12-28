"""Repeat a sealed storm trial on a second host without issuing a new forecast.

Measure setup, solve and peak process memory. Keep only the differences from
the forecast and the timings. These replays never edit maps or supply scores.
"""

from __future__ import annotations

import argparse
import logging
import platform
import resource
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import choices, environment, issue, motion, water
from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)


def delta(reference: dict, other: dict) -> dict:
    if not reference or set(reference) != set(other):
        raise ValueError("Different field list")
    report = {}
    for name, field in reference.items():
        x = other[name]
        if (
            field.shape != x.shape
            or field.dtype != x.dtype
            or not (np.isfinite(field).all() and np.isfinite(x).all())
        ):
            raise ValueError("Incompatible numerical fields")
        d = np.abs(field.astype("d") - x)
        row = {
            "changed": int(np.count_nonzero(d)),
            "max_abs": float(d.max()),
            "mean_abs": float(d.mean()),
        }
        if name in ("reflectivity", "refl_1km"):
            row["threshold_flips"] = {
                str(z): int(np.count_nonzero((x >= z) != (field >= z)))
                for z in (5, 20, 35)
            }
        report[name] = row
    return report


def repeat(home: Path, stamp: str, pin: str, name: str, count: int) -> str:
    if name not in ("m1", "m5", "vibe") or not 1 <= count <= 5:
        raise ValueError("Unknown replay host or repeat count")
    dest = home / stamp / f"repeat-{name}-{count}.json"
    if dest.exists() or dest.is_symlink():
        raise ValueError("Replay already recorded")
    r = f.check(home / f"sealed-{stamp}.json", pin)
    if r["issue"] != stamp:
        raise ValueError("Wrong issue")
    branches = issue.verify(
        home, stamp, r["forecast"], r["plan"], r["sensors"], r["choices"]
    )
    inputs = f.packet(home, stamp, r["sensors"])
    corrections = choices.validate(
        issue.load_decisions(home / f"bands-{stamp}.json"),
        stamp,
        r["sensors"],
        inputs["radar"][-1, 0],
    )
    cv2.setNumThreads(1)
    timing = []
    diffs = None
    for i in range(count):
        start = time.monotonic()
        air = environment.analyze(inputs)
        echo = motion.analyze(inputs["radar"], air)
        durations = {"setup": time.monotonic() - start}
        current = {}
        for arm in issue.ARMS[:: 1 if i % 2 == 0 else -1]:
            begin = time.monotonic()
            fields, stats = water.drive(
                inputs, air, echo, corrections if arm == "agent" else []
            )
            issue.validate(fields, stats)
            durations[arm] = time.monotonic() - begin
            current[arm] = delta(branches[arm], fields)
        if diffs is not None and diffs != current:
            raise ValueError("Differences varied across identical trials")
        diffs = current
        timing.append(durations)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return f.record(
        dest,
        {
            "name": name,
            "seal": pin,
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "architecture": platform.machine(),
            "system": platform.system(),
            "peak_mib": peak / (1024**2 if platform.system() == "Darwin" else 1024),
            "seconds": timing,
            "deltas": diffs,
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("stamp", choices=[f.DRESS, f.ISSUE])
    p.add_argument("pin")
    p.add_argument("name")
    p.add_argument("--count", type=int, default=3)
    LOG.info("Replay %s", repeat(**vars(p.parse_args())))
