"""A development-only sample of 2020–24 raw scans for training on many storms.

Each observation at the end of a comparison already exists on both Macs.
Request the preceding hour from the same antenna using exactly the normal
NEXRAD eligibility checks. No 2025 or 2026 weather is read here.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.fart_moisture import storm_holdout as radar

LOG = logging.getLogger(__name__)
PLAN = "78d0788b3f63b77a9a94054dd14e1aa64db594b62ad456fa04713404563d7bad"
N = 9253
HOURS = 1630
YEARS = range(2020, 2025)
LEADS = (13, 18, 24, 30, 36, 42, 48, 54, 60)


def plan(folder: Path) -> list[tuple[str, int]]:
    path = folder / "main.json"
    if radar.sha(path) != PLAN:
        raise ValueError("Unrecognized prior archive")
    tasks = []
    for job in json.loads(path.read_bytes())["cases"]:
        if job["year"] not in YEARS:
            continue
        t = job["valid"]
        if (
            radar.stamp(t).year != job["year"]
            or job["lead"] not in LEADS
            or job["issue"] + job["lead"] != t
            or radar.stamp(t - 1).year != job["year"]
        ):
            raise ValueError("Wrong training dates")
        tasks.extend((s["site"], t - 1) for s in job["sites"])
    if (
        len(tasks) != N
        or len(set(tasks)) != N
        or len({t for s, t in tasks}) != HOURS
        or set(radar.SITES) != {s for s, t in tasks}
    ):
        raise ValueError("Wrong counts in training archive")
    return tasks


def collect(folder: Path, tasks: list, first: int, stop: int, workers: int) -> None:
    if not 0 <= first < stop <= len(tasks) or not 1 <= workers <= 3:
        raise ValueError("Invalid collection interval")
    if (folder / "receipt.json").exists():
        raise FileExistsError("Sealed training archive")
    folder.mkdir(exist_ok=True, parents=True)
    total = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (s, t, status) in enumerate(
            pool.map(partial(radar.collect_one, root=folder), tasks[first:stop]),
            start=first,
        ):
            if tasks[i] != (s, t):
                raise ValueError("Unexpected prior image")
            total[status.split()[0]] += 1
            if status.startswith("transport"):
                LOG.warning("%s %d %s", s, t, status)
            if i == first or (i + 1) % 100 == 0 or i + 1 == stop:
                LOG.info("%d/%d %s", i + 1, stop, dict(total))


def seal(folder: Path, tasks: list) -> None:
    files = {}
    missing = []
    for s, t in tasks:
        f = radar.target(folder, s, t)
        if f.is_symlink():
            raise ValueError("Unexpected observation link")
        key = f"{s}-{t}"
        if not f.is_file():
            missing.append(key)
            continue
        files[key] = radar.sha(f)
    if len(files) < N * 0.90:
        raise ValueError("Insufficient training coverage")
    value = json.dumps(
        {"plan": PLAN, "files": files, "missing": missing}, sort_keys=True
    )
    path = folder / "receipt.json"
    if not path.exists():
        with path.open("x") as stream:
            stream.write(value)
    if path.read_text() != value:
        raise ValueError("Changed training data")
    LOG.info("Sealed %d of %d training scans %s", len(files), N, radar.sha(path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=N)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    items = plan(a.archive)
    if a.seal:
        seal(a.folder, items)
    else:
        collect(a.folder, items, a.first, a.stop, a.workers)
