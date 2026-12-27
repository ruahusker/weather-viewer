"""Build independent labels from real Level II volumes, separate from forecast inputs.

Training and verification are distinct commands and inventory files. Never use
missing pixels as clear weather, resample a site for its weather or send outcomes
to the predictor. The reserve reader requires the precommitted forecast digest.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout as radar
from scripts.fart_storm import cases

LOG = logging.getLogger(__name__)
CACHED = "0955f61a4b316c46ac23835512a726a65513597b47a4156a8b436e717faf309a"


def locations(root: Path, group: str, schedule: dict) -> dict:
    cached = {}
    archive = root / "extended-dev"
    if group == "fit":
        path = archive / "responses.json"
        if digest(path) != CACHED:
            raise ValueError("Invalid 2025 radar cache inventory")
        cached = json.loads(path.read_bytes())["files"]
    work = {}
    for t in cases.launches(schedule):
        for s, h in cases.pairs(schedule, t):
            for j in range(3):
                tick = t + h + j
                key = f"{s}-{tick}"
                if key in cached:
                    if digest(radar.target(archive, s, tick)) != cached[key]:
                        raise ValueError("Changed primary observation")
                    parent = archive
                else:
                    parent = root / "storm" / group / "truth"
                if (s, tick) in work:
                    raise ValueError("Overlapping scans")
                work[s, tick] = parent
    return work


def gather(root: Path, group: str, pin: str, workers: int, limit: int = 0) -> None:
    info = cases.load(root, group, pin)
    folder = root / "storm" / group / "truth"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = locations(root, group, info)
    if (folder / "receipt.json").exists():
        raise FileExistsError("Radar receipt already issued")
    method = freeze(
        folder / "plan.json",
        {
            "plan": pin,
            "group": group,
            "fetch": digest(Path(radar.__file__)),
            "archive": digest(Path(radar.storm_archive.__file__)),
            "code": digest(Path(__file__)),
            "frames": info["frames"],
        },
    )
    keys = [
        k
        for k, d in tasks.items()
        if d == folder and not radar.target(folder, *k).exists()
    ]
    if limit:
        keys = keys[:limit]
    started = time.monotonic()
    LOG.info("%s need %d of %d observations", group, len(keys), len(tasks))
    for attempt in range(3):
        if not keys:
            break
        retry = []
        counts = Counter()
        with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
            for j, (s, h, msg) in enumerate(
                pool.map(partial(radar.collect_one, root=folder), keys), 1
            ):
                if (s, h) != keys[j - 1]:
                    raise ValueError("Unexpected site or time")
                counts[msg.split()[0]] += 1
                if msg.startswith("transport"):
                    retry.append((s, h))
                if j in (1, 12) or j % 100 == 0 or j == len(keys):
                    LOG.info(
                        "Pass %d, %d/%d %s %.1fs",
                        attempt + 1,
                        j,
                        len(keys),
                        dict(counts),
                        time.monotonic() - started,
                    )
        keys = retry
    if keys:
        raise OSError(f"{len(keys)} network failures")
    if limit:
        return
    found = {}
    for (s, h), d in tasks.items():
        f = radar.target(d, s, h)
        if f.is_symlink():
            raise ValueError("Unexpected link")
        if f.is_file():
            found[f"{s}-{h}"] = digest(f)
    if len(found) < 0.9 * len(tasks):
        raise ValueError("Not enough measured frames")
    LOG.info(
        "Receipt %d/%d %s",
        len(found),
        len(tasks),
        freeze(
            folder / "receipt.json",
            {"method": method, "files": found, "plan": pin, "count": len(found)},
        ),
    )


def labels(
    root: Path, group: str, pin: str, receipt: str, forecast: str | None
) -> None:
    from scripts.fart_moisture.following_verify import observed

    info = cases.load(root, group, pin)
    folder = root / "storm" / group
    if group in ("reserve", "audit"):
        lock = folder / "locked" / "receipt.json"
        if (
            not forecast
            or digest(lock) != forecast
            or json.loads(lock.read_bytes())["plan"] != pin
        ):
            raise ValueError("First seal the forecasts on the independent dates")
    path = folder / "truth" / "receipt.json"
    rec = json.loads(path.read_bytes())
    if (
        digest(path) != receipt
        or rec["plan"] != pin
        or rec["method"] != digest(path.parent / "plan.json")
    ):
        raise ValueError("Unrecognized radar inventory")
    work = locations(root, group, info)
    dest = folder / "labels"
    dest.mkdir(exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": pin,
            "radar": receipt,
            "code": digest(Path(__file__)),
            "forecast": forecast,
        },
    )
    files = {}
    scans = set()
    for t in cases.launches(info):
        ordered = cases.pairs(info, t)
        y = np.full((len(ordered), 3, 128, 128), np.nan, "f")
        for i, (s, h) in enumerate(ordered):
            for j in range(3):
                tick = t + h + j
                key = f"{s}-{tick}"
                if key not in rec["files"]:
                    continue
                item = observed(
                    work[s, tick], s, tick, tuple(info["centers"][s]), h + j
                )
                if item is None or item[1] != rec["files"][key] or item[0] in scans:
                    raise ValueError("Wrong radar scan")
                scans.add(item[0])
                y[i, j] = item[2]
        f = dest / f"{t}.npz"
        if not f.exists():
            with f.with_suffix(".part").open("wb") as buf:
                np.savez_compressed(
                    buf,
                    y=y,
                    site=[s for s, h in ordered],
                    lead=[h for s, h in ordered],
                    issue=t,
                    method=method,
                )
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as z:
            if (
                str(z["method"]) != method
                or int(z["issue"]) != t
                or not np.array_equal(z["y"], y, equal_nan=True)
            ):
                raise ValueError("Different truth")
        files[str(t)] = digest(f)
    if len(scans) != rec["count"]:
        raise ValueError("Incomplete observations")
    LOG.info(
        "Labels %d %s",
        len(scans),
        freeze(
            dest / "receipt.json",
            {"method": method, "files": files, "scans": len(scans)},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=tuple(cases.FAMILIES))
    p.add_argument("--plan", required=True)
    p.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--labels")
    p.add_argument("--forecast")
    a = p.parse_args()
    if a.labels:
        labels(a.root, a.group, a.plan, a.labels, a.forecast)
    else:
        gather(a.root, a.group, a.plan, a.workers, a.limit)
