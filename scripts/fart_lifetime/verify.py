"""Register one forecast pair, then compare it to the sealed primary radar.

Register and score are separate commands. Registration is possible before
the observed directory is present. The score command requires the external
SHA-256 of the registered method and never imports a new forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_lifetime import collect, issue, roster, scoring, weather
from scripts.fart_moisture import following_verify, late_decision, metrics, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
CODE = {
    "scripts/fart_lifetime": ("verify", "scoring", "collect"),
    "scripts/fart_moisture": (
        "metrics",
        "placement",
        "late_decision",
        "surface_scores",
        "sequence_common",
        "samples",
        "following_verify",
        "storm_holdout",
        "following_inputs",
    ),
    "pipeline/plains": ("extended_grid", "storm_spatial", "moisture_echo"),
}
_state = None


def checked(path: Path, digest: str) -> dict:
    if path.is_symlink() or sha(path) != digest:
        raise ValueError(f"Unrecognized file {path.name}")
    return json.loads(path.read_bytes())


def forecast(root: Path, receipt: str) -> tuple[dict, dict]:
    records = checked(root / "issued/receipt.json", receipt)
    protocol = checked(root / "issued/protocol.json", records["protocol"])
    recipe = issue.recipe(
        protocol["mode"], protocol["history"], protocol["seal"], protocol["weather"]
    )
    files = records["files"]
    expected = {weather.filename(i) for i in range(0, roster.N, weather.BATCH)}
    if (
        protocol != recipe
        or protocol["source"]["pipeline/plains/refl_gen.py"] != weather.GENERATOR
        or set(files) != expected
    ):
        raise ValueError("Forecast or protocol changed")
    return protocol, files


def registration(receipt: str, protocol: dict) -> dict:
    if (
        late_decision.DRAWS != 8000
        or tuple(metrics.LEVELS) != (5, 20, 35, 45)
        or scoring.SPANS != ((0, 1), (1, 2), (0, 2))
    ):
        raise ValueError("Measurement design changed")
    return {
        "issued": receipt,
        "protocol": protocol,
        "evaluation_code": issue.signatures(CODE),
        "late_primary_leads": [[36, 38], [48, 50], [58, 60]],
        "earlier_primary_leads": [[13, 15], [24, 26]],
        "extra_windows": "interleaved, report separately",
        "paired_weekly_draws": 8000,
        "primary": "20 dBZ fractions skill score in 33 km squares, change at least 0.010 with 95% lower bound above zero",
        "require": [
            "improve equal-area placement, detection and critical success",
            "at most 3 extra false echoes per 1000 measured below 20 dBZ, no higher share of false alarms",
            "preserve 5 dBZ fractions skill and all 35 dBZ and stronger cells and intensities",
            "no more than 0.01 extra lingering or 0.01 lost retention each at one and two hours",
            "positive average change in retention minus lingering and at least one better onset or exit score",
            "preserve pooled earlier 20 dBZ fractions skill and critical success, unchanged F13 to F15",
        ],
        "decision": "One comparison. Passing qualifies for a national replay and performance review only.",
    }


def register(root: Path, receipt: str, out: Path) -> None:
    if (
        (root / "responses.json").exists()
        or (root / "observed").exists()
        or out.exists()
    ):
        raise ValueError("Register before making outcomes available")
    roster.order(root)
    protocol, files = forecast(root, receipt)
    sources, _ = weather.verify(root / "weather", protocol["weather"])
    for name, sig in files.items():
        if (
            sha(root / "issued" / name) != sig
            or sha(root / "weather" / name) != sources[name]
        ):
            raise ValueError("Batch changed before registration")
    weather.keyfile(out, registration(receipt, protocol))
    LOG.info("Frozen registration %s", sha(out))


def availability(root: Path) -> dict:
    data = checked(root / "responses.json", issue.SCAN)
    keys = {f"{site}-{valid}" for site, valid in collect.tasks(root)}
    missing = set(data["missing"])
    found = set(data["files"])
    if (
        data["plan"] != roster.LOCK
        or len(found) != 5564
        or len(found) != data["count"]
        or len(missing) != 196
        or len(data["missing"]) != len(missing)
        or found & missing
        or found | missing != keys
    ):
        raise ValueError("Different observed calendar")
    return data["files"]


def setup(root: Path, code: str, found: dict) -> None:
    global _state
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    _state = (root, code, found)


def sequence(root: Path, window: list[dict], found: dict) -> tuple[list, list, dict]:
    scans = {}
    truth = {}
    singles = []
    for i, row in enumerate(window):
        name = str(row["name"])
        valid = int(row["valid"])
        key = f"{name}-{valid}"
        result = following_verify.observed(
            root, name, valid, tuple(row["at"].tolist()), 13 + i
        )
        if result is None:
            if key in found:
                raise ValueError("Missing measured radar file")
            continue
        scan, digest, y = result
        if key not in found or found[key] != digest:
            raise ValueError("Unexpected or changed radar file")
        scans[key] = scan
        truth[i] = y
        singles.append(scoring.single(row, y))
    pairs = [
        scoring.pair(window[i], window[j], truth[i], truth[j])
        for i, j in scoring.SPANS
        if i in truth and j in truth
    ]
    return singles, pairs, scans


def batch(item: tuple) -> tuple[list, list, dict]:
    root, code, found = _state
    name, plan, signature = item
    singles = []
    steps = []
    scans = {}
    for rows in issue.read(root / "issued" / name, plan, code, signature):
        a, b, c = sequence(root, rows, found)
        singles.extend(a)
        steps.extend(b)
        for key, value in c.items():
            if scans.setdefault(key, value) != value:
                raise ValueError("Ambiguous scan")
    return singles, steps, scans


def audit(plan: list, found: dict, scans: dict, singles: list, pairs: list) -> None:
    if set(scans) != set(found) or len(set(scans.values())) != len(found):
        raise ValueError("Incomplete or repeated physical scan")

    # Independently enumerate the eligibility of every interval, including
    # the two-hour endpoint pair in the absence of the middle measurement.
    def identity(row: dict) -> tuple:
        return tuple(row[k] for k in scoring.FIELDS)

    def expected(name, job, i):
        return (name, job["valid"] - 2, job["base"], i, job["primary"])

    a, b = Counter(), Counter()
    for name, job, _ in plan:
        use = [i for i in range(3) if f"{name}-{job['valid'] - 2 + i}" in found]
        for i in use:
            a[expected(name, job, i)] += 1
        for i, j in scoring.SPANS:
            if i in use and j in use:
                b[expected(name, job, j) + (j - i,)] += 1
    if (
        Counter(map(identity, singles)) != a
        or Counter(identity(r) + (r["span"],) for r in pairs) != b
        or len(singles) != len(found) * roster.PER_DATE
        or any(v != 1 for v in (*a.values(), *b.values()))
    ):
        raise ValueError("Mismatched score or transition counts")


def evaluate(root: Path, lock: Path, digest: str, out: Path, workers: int) -> None:
    if not 1 <= workers <= 8 or out.exists():
        raise ValueError("Invalid worker count or already evaluated")
    frozen = checked(lock, digest)
    protocol, files = forecast(root, frozen["issued"])
    if registration(frozen["issued"], protocol) != frozen:
        raise ValueError("Changed forecast or scoring rules")
    plan = roster.order(root)
    found = availability(root)
    tasks = [
        (weather.filename(i), plan[i : i + weather.BATCH], files[weather.filename(i)])
        for i in range(0, roster.N, weather.BATCH)
    ]
    scans = {}
    singles = []
    steps = []
    start = time.monotonic()
    params = (root, sequence_run.digest(protocol), found)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=setup,
        initargs=params,
    ) as pool:
        for n, (a, b, c) in enumerate(pool.map(batch, tasks), 1):
            singles.extend(a)
            steps.extend(b)
            for key, s in c.items():
                if scans.setdefault(key, s) != s:
                    raise ValueError("Inconsistent scan identity")
            if n % 200 == 0 or n == len(tasks):
                LOG.info(
                    "%d batches, %d comparisons in %.1fs",
                    n,
                    len(singles),
                    time.monotonic() - start,
                )
    audit(plan, found, scans, singles, steps)
    arrays = scoring.pack(singles) | scoring.pack(steps, "pair_")
    report = {
        "lock": digest,
        "scans": len(found),
        "missing": roster.OBS - len(found),
        "forecasts": roster.FRAMES,
        "compared": len(singles),
        "transitions": len(steps),
        "primary": scoring.card(arrays, independent=True),
        "transfer": scoring.card(arrays, primary=False, independent=True),
        "by_window": scoring.detail(arrays),
    }
    if registration(frozen["issued"], protocol) != frozen or sha(lock) != digest:
        raise ValueError("Scoring rules changed during test")
    out.mkdir()
    stats = out / "pairs.npz"
    with stats.open("xb") as fd:
        np.savez_compressed(fd, lock=digest, **arrays)
    report["scores"] = sha(stats)
    sequence_run.write(out / "decision.json", report)
    LOG.info(
        "Decision %s. Score receipt %s",
        report["primary"]["summary"],
        sha(out / "decision.json"),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("lock", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--register", metavar="ISSUED_SHA")
    mode.add_argument("--evaluate", metavar="LOCK_SHA")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.register:
        register(args.root, args.register, args.lock)
    elif args.out is not None:
        evaluate(args.root, args.lock, args.evaluate, args.out, args.workers)
    else:
        parser.error("Supply a new output folder for held-out scores.")
