"""Sequester the study radar observations on a host separate from inference."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.fart_analysis import radar_plan
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout as radar

LOG = logging.getLogger(__name__)
PLAN = "84ee02a963b0f4cc0e4e3f505c7addd75c15a38f5f9cebde6331a541087efa1c"


def read(file: Path) -> list[dict]:
    if digest(file) != PLAN:
        raise ValueError("Radar sample changed")
    rows = json.loads(file.read_bytes())["jobs"]
    radar_plan.validate(rows)
    return rows


def tasks(root: Path) -> list[tuple[str, int]]:
    jobs = radar_plan.scans(read(root / "radar-plan.json"))
    if len(jobs) != 12280:
        raise ValueError("Radar count")
    return jobs


def collect(root: Path, workers: int, lo: int, hi: int) -> None:
    if (root / "responses.json").exists():
        raise FileExistsError("Measurements locked")
    work = tasks(root)
    if not 0 <= lo < hi <= len(work) or not 1 <= workers <= 3:
        raise ValueError("Range or concurrency limit")
    stats = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (s, h, msg) in enumerate(
            pool.map(partial(radar.collect_one, root=root), work[lo:hi]), 1
        ):
            if (s, h) != work[lo + n - 1]:
                raise ValueError("Observation order")
            stats[msg.split()[0]] += 1
            if n == 1 or n % 60 == 0 or n == hi - lo:
                LOG.info("%d/%d %s", lo + n, hi, dict(stats))
    if stats["transport"]:
        raise SystemExit(2)


def seal(root: Path) -> str:
    found = {}
    missing = []
    todo = tasks(root)
    for s, t in todo:
        file = radar.target(root, s, t)
        if file.is_symlink():
            raise ValueError("Unexpected link")
        if file.is_file():
            found[f"{s}-{t}"] = digest(file)
        else:
            missing.append(f"{s}-{t}")
    if len(found) < 0.9 * len(todo):
        raise ValueError("Too few observations")
    return freeze(
        root / "responses.json",
        {"plan": PLAN, "files": found, "count": len(found), "missing": missing},
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=12280)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.seal:
        LOG.info("Inventory %s", seal(a.root))
    else:
        collect(a.root, a.workers, a.first, a.stop)


if __name__ == "__main__":
    main()
