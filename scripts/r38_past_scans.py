"""Completed GOES-West IR and water-vapor scans for slower, frontal motion.

Older scans are useful to separate the motion of an entire cloud band from
the faster motion of individual cloud tops. Restrict to 3 and 6 hours *before*
launch, including the radar-independent upstream extension.
"""

from __future__ import annotations

import argparse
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

LAGS = (3, 6)
LOG = logging.getLogger(__name__)


def pack(stamp: str, dest: Path, pool: ThreadPoolExecutor) -> int:
    file = dest / f"{stamp}.npz"
    if file.exists():
        with np.load(file) as f:
            return int((f["ends"][:, 0] > 0).sum())
    start = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    if start > datetime.now(UTC):
        raise ValueError("Future initialization")
    data = np.zeros((len(LAGS), 2, geo.HEIGHT // 2, geo.WIDTH // 2), np.uint8)
    ends = np.zeros((len(LAGS), 2))
    keys = np.full((len(LAGS), 2), "", "U150")
    for i, lag in enumerate(LAGS):
        when = start - timedelta(hours=lag)
        try:
            a = geo.channels(when, (13, 10), (0, 0), pool)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            OSError,
            ElementTree.ParseError,
        ) as exc:
            LOG.warning("%s -%d %s", stamp, lag, str(exc)[:100])
            continue
        for j, x in enumerate(a["data"]):
            coverage = cv2.resize(
                (x > 0).astype("f"), data.shape[-1:-3:-1], interpolation=cv2.INTER_AREA
            )
            mean = cv2.resize(
                x.astype("f"), data.shape[-1:-3:-1], interpolation=cv2.INTER_AREA
            )
            data[i, j] = np.where(
                coverage >= 0.75, np.rint(mean / coverage.clip(0.1)), 0
            ).astype(np.uint8)
        ends[i] = a["clocks"][:, 0]
        keys[i] = a["keys"]
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=int(start.timestamp() / 3600),
        data=data,
        lags=LAGS,
        ends=ends,
        keys=keys,
    )
    tmp.replace(file)
    return int((ends[:, 0] > 0).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stamps", nargs="+")
    parser.add_argument("--years", nargs="+", type=int)
    opt = parser.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = opt.root / "archive/history"
    dest.mkdir(parents=True, exist_ok=True)
    dates = []
    for y in opt.years or []:
        dates.extend(
            path.stem
            for path in sorted((opt.root / "archive/goes").glob(f"{y}??????.npz"))
            if (opt.root / "atmos" / path.name).exists()
        )
    random.Random(3801).shuffle(dates)
    dates = list(opt.stamps or []) + dates
    start = time.monotonic()
    count = 0
    with ThreadPoolExecutor(2) as pool:
        for i, s in enumerate(dates, 1):
            count += pack(s, dest, pool)
            if i == 1 or i % 20 == 0:
                LOG.info(
                    "%s %d/%d places %d scans %.1fs",
                    s,
                    i,
                    len(dates),
                    count,
                    time.monotonic() - start,
                )
    LOG.info("Complete %d past pairs in %.1fs", count, time.monotonic() - start)


if __name__ == "__main__":
    main()
