"""Observation labels for a short-lead Pacific cloud-motion experiment.

Keep all later GOES data in an isolated target directory. No model inputs
or scores are produced by this utility. Do not access the reserved year.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import requests

from pipeline.plains import pacific_imagery as geo

LOG = logging.getLogger(__name__)
LEADS = tuple(range(3, 19, 3))
# 2880 x 1728 km, centered on the full Pacific corridor, 3 km native labels.
AREA = np.s_[160:1120, 256:832]


def pack(stamp: str, dest: Path, pool: ThreadPoolExecutor) -> int:
    file = dest / f"{stamp}.npz"
    if file.exists():
        with np.load(file) as f:
            return int((f["ends"][:, 0] > 0).sum())
    start = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    if start.year > 2025 or (start + timedelta(hours=18)).year != start.year:
        raise ValueError("Invalid experiment launch")
    codes = np.zeros((len(LEADS), 2, 960, 576), np.uint8)
    ends = np.zeros((len(LEADS), 2))
    produced = np.zeros_like(ends)
    keys = np.full((len(LEADS), 2), "", "U150")
    for i, h in enumerate(LEADS):
        when = start + timedelta(hours=h)
        try:
            a = geo.channels(when, (13, 10), (0, 0), pool)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            OSError,
            ElementTree.ParseError,
        ) as exc:
            LOG.warning("%s +%d %s", stamp, h, str(exc)[:120])
            continue
        codes[i] = a["data"][(slice(None), *AREA)]
        ends[i], produced[i] = a["clocks"].T
        keys[i] = a["keys"]
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=int(start.timestamp() / 3600),
        data=codes,
        leads=LEADS,
        ends=ends,
        produced=produced,
        keys=keys,
    )
    tmp.replace(file)
    return int((ends[:, 0] > 0).sum())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--years",
        type=int,
        nargs="+",
        choices=tuple(range(2021, 2026)),
        default=tuple(range(2021, 2026)),
    )
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    dest = opt.root / "targets/infrared"
    dest.mkdir(parents=True, exist_ok=True)
    jobs = []
    for year in opt.years:
        for row in json.loads((opt.root / "obs" / f"origins-{year}.json").read_text()):
            name = row["stamp"]
            if all(
                (opt.root / k / f"{name}.npz").is_file()
                for k in ("archive/goes", "atmos")
            ):
                jobs.append(name)
    random.Random(3801).shuffle(jobs)
    count = 0
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for i, stamp in enumerate(jobs[: opt.limit or None], 1):
            count += pack(stamp, dest, pool)
            if i == 1 or i % 10 == 0:
                LOG.info(
                    "%s %d/%d launches %d scans %.1fs",
                    stamp,
                    i,
                    len(jobs),
                    count,
                    time.monotonic() - start,
                )
    LOG.info("Complete %d pairs in %.1fs", count, time.monotonic() - start)


if __name__ == "__main__":
    main()
