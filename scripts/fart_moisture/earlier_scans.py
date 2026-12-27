"""Obtain the preceding hour for each 2025 development radar footprint.

This new case set measures growth, clearing and timing errors. Its scans
are strictly for verification at F23, F35, F47 and F59. No radar after
the issue may be used as an input for either forecast in a pair.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.fart_moisture import storm_holdout as radar

LOCK = "78d0788b3f63b77a9a94054dd14e1aa64db594b62ad456fa04713404563d7bad"
LOG = logging.getLogger(__name__)


def roster(path: Path) -> list[tuple[str, int]]:
    if radar.sha(path) != LOCK:
        raise ValueError("Wrong development roster")
    jobs = json.loads(path.read_bytes())["cases"]
    cases = sorted(
        {
            (s["site"], j["valid"] - 1)
            for j in jobs
            if j["year"] == 2025 and j["lead"] == 24
            for s in j["sites"]
        },
        key=lambda x: (x[1], x[0]),
    )
    if len(cases) != 1646 or any(radar.stamp(h).year != 2025 for _, h in cases):
        raise ValueError("Incomplete development roster")
    return cases


def collect(archive: Path, folder: Path, workers: int) -> None:
    if not 1 <= workers <= 3:
        raise ValueError("Excessive parallelism")
    folder.mkdir(exist_ok=True, parents=True)
    cases = roster(archive / "main.json")
    start = time.monotonic()
    count = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (site, h, state) in enumerate(
            pool.map(partial(radar.collect_one, root=folder), cases), 1
        ):
            if state in ("saved", "cached"):
                count += 1
            else:
                LOG.warning("%s %s %s", site, radar.stamp(h), state)
            if i <= 2 or i % 30 == 0 or i == len(cases):
                LOG.info(
                    "%d/%d with %d usable in %.1fs",
                    i,
                    len(cases),
                    count,
                    time.monotonic() - start,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    a = p.parse_args()
    collect(a.archive, a.out, a.workers)
