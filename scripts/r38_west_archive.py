"""Fetch only past GOES thermal observations for predefined Pacific experiments."""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import cv2
import requests

from pipeline.plains import pacific_imagery

LOG = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--years", type=int, nargs="+")
    parser.add_argument("--stamps", nargs="+")
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    jobs = []
    for y in args.years or ():
        jobs += [
            a["stamp"]
            for a in json.loads((args.root / "obs" / f"origins-{y}.json").read_text())
        ]
    random.Random(3801).shuffle(jobs)
    jobs = list(args.stamps or []) + jobs
    t0 = time.monotonic()
    ok = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for i, s in enumerate(jobs, 1):
            dt = datetime.strptime(s, "%Y%m%d%H").replace(tzinfo=UTC)
            if dt > datetime.now(UTC):
                raise ValueError("Future issue")
            try:
                dest = pacific_imagery.archive(args.root / "archive" / "goes", dt, pool)
            except (requests.RequestException, ValueError, KeyError, OSError) as exc:
                LOG.warning("%s: %s", s, exc)
                if i >= 8 and not ok:
                    raise
                continue
            ok += 1
            if i <= 4 or i % 10 == 0:
                LOG.info(
                    "%s %d/%d launches, %d usable, %d bytes, %.1f s",
                    s,
                    i,
                    len(jobs),
                    ok,
                    dest.stat().st_size,
                    time.monotonic() - t0,
                )


if __name__ == "__main__":
    main()
