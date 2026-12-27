"""Measure available overlap for FART's hourly precursor without changing live work.

Use Vibe's five completed r29a cycles and a retrospective M1 timeline. This is a
timing envelope, not a forecast replay. Only production timing metadata is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.moist_delivery import LAUNCH, TAGS

LOG = logging.getLogger(__name__)
STAMPS = tuple("20261227" + str(h) for h in range(17, 22))
HOURS = tuple(range(13, 61))
SLOTS = 2


def windows(seconds: np.ndarray, slots: int = SLOTS) -> tuple:
    """Bound the time of the call to the generator, relative to AirEnsemble."""
    if (
        seconds.shape != (61,)
        or not np.isfinite(seconds).all()
        or seconds.min() < 0
        or not 1 <= slots < 13
    ):
        raise ValueError("Invalid delivery timeline")
    # At the start of step h the previous h hours have been submitted.
    # At most two are still being rendered. Every completed hour already
    # wrote its corresponding reflectivity file before that step began.
    lower = np.array([np.sort(seconds[:h])[h - slots - 1] for h in HOURS])
    upper = seconds[list(HOURS)]
    if np.any(upper < lower):
        raise ValueError("Unexpected work ordering")
    return lower, upper


def capture(rendered: Path, dest: Path) -> None:
    flags = subprocess.check_output(
        ["systemctl", "show", "weather-plains", "-p", "Environment", "--value"],
        text=True,
    ).split()
    if f"WX_PLAINS_WORKERS={SLOTS}" not in flags:
        raise ValueError("Changed render capacity")
    lines = subprocess.check_output(
        [
            "journalctl",
            "-qu",
            "weather-plains",
            "--utc",
            "-o",
            "short-unix",
            "--since",
            "2026-12-27 17:15 UTC",
            "--until",
            "2026-12-27 22:12 UTC",
        ],
        text=True,
    )
    events = {}
    stamp = None
    for line in lines.splitlines():
        m = re.search(r"Starting (20261227[12][0-9]), opportunity", line)
        if m:
            stamp = m[1]
            events[stamp] = {"start": float(line.split()[0]), "ends": {}}
        if stamp not in STAMPS:
            continue
        row = events[stamp]
        t = float(line.split()[0])
        if "Loaded AirEnsemble companion" in line:
            row["profiles"] = t
        done = re.search(r"Rendered F([0-9]{2}) with ", line)
        if done:
            row["ends"][int(done[1])] = t
        if f"Published {stamp} through F84" in line:
            row["published"] = t
    rows = {}
    for t in STAMPS:
        a = events[t]
        root = rendered / t / "reflectivity"
        stamp = np.array([(root / f"f{h:02}.webp").stat().st_mtime for h in range(61)])
        if any(
            stamp[h] > a["ends"][h] + 0.5 or a["ends"][h] - stamp[h] > 180
            for h in range(0, 61, 6)
        ):
            raise ValueError("Output timestamps disagree with the original render log")
        values = stamp - a["profiles"]
        windows(values)
        rows[t] = {
            "air_after_start": round(a["profiles"] - a["start"], 3),
            "publication_after_start": round(a["published"] - a["start"], 3),
            "reflectivity_after_air": np.round(values, 3).tolist(),
        }
    LOG.info(
        "Captured %s",
        freeze(dest, {"seconds": rows, "slots": SLOTS, "code": digest(Path(__file__))}),
    )


def compare(
    baseline: dict,
    elapsed: np.ndarray,
    initial: float,
    dispatch: float,
    slowdown: float,
) -> dict:
    if (
        elapsed.shape != (60,)
        or not np.isfinite(elapsed).all()
        or np.any(np.diff(elapsed) <= 0)
        or min(initial, dispatch, slowdown) < 0
    ):
        raise ValueError("Inconsistent elapsed times")
    arrival = initial + elapsed[np.array(HOURS) - 1] * (1 + slowdown) + dispatch
    result = {}
    for t, v in baseline.items():
        lo, hi = windows(np.asarray(v["reflectivity_after_air"]))
        margin = lo - arrival
        after = arrival - hi
        result[t] = {
            "ready_by_lower_bound": int(np.count_nonzero(margin >= 0)),
            "later_than_upper_bound": int(np.count_nonzero(after > 0)),
            "tightest_lower_margin": round(float(margin.min()), 2),
            "largest_overrun": round(max(0.0, float(after.max())), 2),
            "bounds_minus_arrival": {
                str(h): [
                    round(float(margin[h - 13]), 2),
                    round(float(-after[h - 13]), 2),
                ]
                for h in (13, 24, 36, 48, 60)
            },
        }
    return result


def run(root: Path, tag: str) -> None:
    d = root / "moist"
    path = d / "cycles.json"
    record = json.loads(path.read_bytes())
    if (
        record["slots"] != SLOTS
        or tuple(record["seconds"]) != STAMPS
        or record["code"] != digest(Path(__file__))
    ):
        raise ValueError("Changed timing checks")
    recipe = d / tag / "recipe.json"
    f = d / tag / "summary.json"
    m = json.loads(recipe.read_bytes())
    r = json.loads(f.read_bytes())
    if (
        (m["km"], m["levels"]) != TAGS[tag]
        or m["issue"] != LAUNCH
        or digest(recipe) != r["recipe"]
        or [v["lead"] for v in r["hours"]] != list(range(1, 61))
    ):
        raise ValueError("Timing receipt mismatch")
    elapsed = np.array([v["total_s"] for v in r["hours"]])
    results = {}
    for name, start, packet, slow in (
        ("local_only", 0.0, 0.0, 0.0),
        ("stream", 15.0, 1.0, 0.0),
        ("slower", 30.0, 2.0, 0.10),
    ):
        test = compare(record["seconds"], elapsed, start, packet, slow)
        LOG.info(
            "%s ready %d after %d margin %.2fs",
            name,
            sum(v["ready_by_lower_bound"] for v in test.values()),
            sum(v["later_than_upper_bound"] for v in test.values()),
            min(v["tightest_lower_margin"] for v in test.values()),
        )
        results[name] = {
            "initial_seconds": start,
            "dispatch_seconds": packet,
            "added_fraction": slow,
            "sample": test,
        }
    LOG.info(
        "Result %s",
        freeze(
            d / tag / "timing.json",
            {"source": digest(f), "cycles": digest(path), "test": results},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--capture", type=Path)
    args.add_argument("--tag", choices=tuple(TAGS))
    cfg = parser.parse_args()
    if cfg.capture:
        capture(cfg.capture, cfg.root / "moist/cycles.json")
    else:
        run(cfg.root, cfg.tag)
