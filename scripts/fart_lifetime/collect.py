"""Collect the locked NEXRAD responses, separately from the launch weather.

Only transfer the results for scoring after the issuance files have been
sealed. Days and antennas with missing data are never substituted.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.fart_lifetime import roster
from scripts.fart_moisture import storm_holdout as radar
from scripts.fart_moisture.storm_holdout import sha

LOG = logging.getLogger(__name__)


def tasks(root: Path) -> list[tuple[str, int]]:
    rows = [
        (s, w["valid"] + k)
        for w in roster.days(root)
        for s in w["sites"]
        for k in range(3)
    ]
    if len(set(rows)) != roster.OBS:
        raise ValueError("Repeated site-hour")
    return rows


def harvest(root: Path, first: int, stop: int, workers: int) -> None:
    work = tasks(root)
    if not 0 <= first < stop <= len(work) or not 1 <= workers <= 3:
        raise ValueError("Invalid collection interval")
    if (root / "responses.json").exists():
        raise FileExistsError("Verification set already sealed")
    counts = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (s, h, state) in enumerate(
            pool.map(partial(radar.collect_one, root=root), work[first:stop]), start=1
        ):
            if (s, h) != work[first + i - 1]:
                raise ValueError("Incorrect response")
            counts[state.split()[0]] += 1
            if state.startswith("transport"):
                LOG.warning("%s %s %s", s, h, state)
            if i == 1 or i % 40 == 0 or i == stop - first:
                LOG.info(
                    "%d/%d through %d %s", i, stop - first, first + i, dict(counts)
                )


def seal(root: Path) -> None:
    found = {}
    missing = []
    for site, t in tasks(root):
        p = radar.target(root, site, t)
        if p.is_symlink():
            raise ValueError("Unexpected observation link")
        key = f"{site}-{t}"
        if p.is_file():
            found[key] = sha(p)
        else:
            missing.append(key)
    if len(found) < 0.9 * roster.OBS:
        raise ValueError("Coverage too incomplete to seal")
    data = json.dumps(
        {"plan": roster.LOCK, "count": len(found), "files": found, "missing": missing},
        sort_keys=True,
    )
    dest = root / "responses.json"
    if not dest.exists():
        with dest.open("x") as f:
            f.write(data)
    if dest.read_text() != data:
        raise ValueError("Changed archive")
    LOG.info("Sealed %d scans, %d gaps, %s", len(found), len(missing), sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=roster.OBS)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if a.seal:
        seal(a.root)
    else:
        harvest(a.root, a.first, a.stop, a.workers)
