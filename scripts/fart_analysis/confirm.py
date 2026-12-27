"""One radar comparison against a registered forecast pair and immutable scans.

The scorer reads only the previously issued forecasts. It cannot calculate
replacements, optimize parameters, or use observations for missing frames.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis import locked, radar_archive
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_lifetime import scoring
from scripts.fart_moisture import (
    following_verify,
    late_decision,
    metrics,
    storm_holdout,
)

LOG = logging.getLogger(__name__)
STATE = None


def verify(root: Path, lock: str) -> dict:
    output = root / "final"
    path = output / "registration.json"
    if digest(path) != lock:
        raise ValueError("Registration changed")
    registry = data.read(path)
    if (
        digest(output / "protocol.json") != registry["manifest"]
        or data.read(output / "protocol.json") != registry["protocol"]
        or registry["protocol"] != locked.protocol(root)
        or digest(output / "receipt.json") != registry["receipt"]
    ):
        raise ValueError("Forecast or verification method changed")
    rec = data.read(output / "receipt.json")
    if (
        rec["manifest"] != registry["manifest"]
        or rec["count"] != locked.COUNT
        or set(rec["files"]) != set(locked.plan(root))
    ):
        raise ValueError("Missing forecast")
    return rec


def inventory(root: Path, pin: str) -> dict:
    src = root / "responses.json"
    if digest(src) != pin:
        raise ValueError("Unregistered observations")
    x = data.read(src)
    expected = {f"{s}-{v}" for s, v in radar_archive.tasks(root)}
    files = x["files"]
    missing = set(x["missing"])
    if (
        x["plan"] != radar_archive.PLAN
        or len(missing) != len(x["missing"])
        or x["count"] != len(files)
        or x["count"] < 0.90 * len(expected)
        or set(files) & missing
        or set(files) | missing != expected
    ):
        raise ValueError("Radar inventory mismatch")
    return files


def init(root: Path, rec: dict, files: dict) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    STATE = root, rec, files


def observe(root: Path, files: dict, a: dict, j: int) -> tuple | None:
    s = str(a["name"][j])
    v = int(a["valid"][j])
    target = storm_holdout.target(root, s, v)
    name = f"{s}-{v}"
    if name not in files:
        if target.exists() or target.is_symlink():
            raise ValueError("Unexpected radar volume")
        return None
    result = following_verify.observed(root, s, v, tuple(a["at"][j]), int(a["lead"][j]))
    if result is None or result[1] != files[name]:
        raise ValueError("Mismatched verification scan")
    return name, result[0], result[2]


def counts(y: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """A second direct count of the matched 20 dBZ contingency table."""
    good = np.isfinite(y)
    rain = (y >= 20) & good
    return np.array(
        [
            [good.sum(), rain.sum(), ((x >= 20) & good).sum(), ((x >= 20) & rain).sum()]
            for x in maps
        ]
    )


def evaluate(work: tuple) -> tuple:
    root, rec, files = STATE
    key, jobs = work
    a = data.load(root / "final/issued", key, rec)
    locked.validate(a, jobs)
    singles = []
    pairs = []
    visits = []
    for i in range(0, len(a["lead"]), 3):
        match = {}
        for b in range(3):
            j = i + b
            z = observe(root, files, a, j)
            if z is None:
                continue
            name, raw, y = z
            visits.append((name, raw))
            row = {k: v[j] for k, v in a.items()}
            row["primary"] = True
            single = scoring.single(row, y)
            if not np.array_equal(single["scores"][:, 1, :4], counts(y, row["maps"])):
                raise ValueError("Direct event recount failed")
            singles.append(single)
            match[b] = (row, y)
        for m, n in scoring.SPANS:
            if m in match and n in match:
                old, x = match[m]
                new, y = match[n]
                pairs.append(scoring.pair(old, new, x, y))
    return (scoring.pack(singles) if singles else {}) | (
        scoring.pack(pairs, "pair_") if pairs else {}
    ), visits


def clusters(ts: np.ndarray) -> np.ndarray:
    """Group complete launch days and merge dates whose valid windows overlap."""
    roster = issues(2026)
    if not np.isin(ts, roster).all():
        raise ValueError("Unexpected launch")
    days = np.unique(roster // 24)
    group = np.cumsum(np.r_[False, np.diff(days) >= 4])
    return group[np.searchsorted(days, ts // 24)]


def paired(data_set: dict, mask: np.ndarray) -> dict:
    ids = clusters((data_set["start"] - data_set["base"])[mask])
    _, index = np.unique(ids, return_inverse=True)
    n = int(index.max()) + 1
    draws = np.random.default_rng(91283).multinomial(n, np.full(n, 1 / n), size=8000)
    totals = late_decision.combine(data_set["scores"][mask, :, 1], index, draws)
    return {
        "frames": int(mask.sum()),
        "clusters": n,
        "metrics": late_decision.measures(totals),
    }


def assess(a: dict) -> dict:
    card = scoring.card(a, independent=True, draws=8000)
    h = a["base"] + a["offset"]
    later = h >= 36
    checks = card["summary"]["checks"]
    checks["all_hours"] = set(h) == set(range(13, 61))
    checks["coverage"] = all(
        int(m.sum()) >= 0.9 * locked.COUNT / 2 for m in (later, ~later)
    )
    checks["earlier_false_coverage"] = (
        card["earlier"]["thresholds"]["20"]["false_per_1000"]["change"] <= 3.0
    )
    groups = {
        f"F{i:02d}-{j:02d}": paired(a, (h >= i) & (h <= j))
        for i, j in (
            (13, 15),
            (16, 24),
            (25, 35),
            (36, 47),
            (48, 60),
            (36, 60),
            (13, 60),
        )
        if ((h >= i) & (h <= j)).any()
    }
    late = groups["F36-60"]["metrics"]["fss33"]
    if abs(late["change"] - card["late"]["thresholds"]["20"]["fss33"]["change"]) > 1e-9:
        raise ValueError("Point estimate changed with grouping")
    lower = late["interval"][0]
    checks["launch_cluster_gain"] = lower is not None and lower > 0.0
    failed = [k for k, v in checks.items() if not v]
    card["summary"]["failed"] = failed
    if failed:
        card["summary"]["decision"] = "hold"
    return {"card": card, "by_hour": groups}


def run(root: Path, lock: str, pin: str, workers: int) -> None:
    rec = verify(root, lock)
    files = inventory(root, pin)
    todo = locked.plan(root)
    output = root / "final/review"
    output.mkdir(exist_ok=True)
    freeze(output / "inputs.json", {"registration": lock, "observations": pin})
    start = time.monotonic()
    rows = []
    unique = {}
    seen = {}
    frames = 0
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, rec, files)
    ) as pool:
        for i, (v, matches) in enumerate(pool.map(evaluate, todo.items()), 1):
            if v:
                rows.append(v)
            frames += len(matches)
            for name, raw in matches:
                if (
                    unique.setdefault(name, raw) != raw
                    or seen.setdefault(raw, name) != name
                ):
                    raise ValueError("Inconsistent or duplicated radar identity")
            if i == 1 or i % 80 == 0 or i == len(todo):
                LOG.info(
                    "%d/%d %d matches %.1fs",
                    i,
                    len(todo),
                    frames,
                    time.monotonic() - start,
                )
    a = {
        k: np.concatenate([q[k] for q in rows if k in q])
        for k in sorted(set().union(*rows))
    }
    if len(a["site"]) != frames or set(unique) != set(files):
        raise ValueError("Incomplete radar comparison")
    values = output / "scores.npz"
    if not values.exists():
        with values.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **a)
        values.with_suffix(".part").replace(values)
    with np.load(values, allow_pickle=False) as z:
        if set(z) != set(a) or any(not np.array_equal(z[k], v) for k, v in a.items()):
            raise ValueError("Scores differ on replay")
    report = {
        "lock": lock,
        "observations": pin,
        "matched": frames,
        "different_scans": len(seen),
        "missed": locked.COUNT - frames,
        "forecast_receipt": digest(root / "final/receipt.json"),
        "evidence": digest(values),
        "levels": metrics.LEVELS.tolist(),
        **assess(a),
    }
    if verify(root, lock) != rec or inventory(root, pin) != files:
        raise ValueError("Inputs changed")
    LOG.info("Registered result %s", freeze(output / "decision.json", report))
    LOG.info("%s", report["card"]["summary"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--registration", required=True)
    p.add_argument("--observations", required=True)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.root, a.registration, a.observations, a.workers)
