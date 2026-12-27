"""Compact direct JPSS microwave records with source timing and hashes."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import requests

from pipeline.atms import BANDS, MONIKER, observe
from scripts.fart_analysis.calendar import H, days, digest
from scripts.fart_moisture.orbits import Daily, verify

LOG = logging.getLogger(__name__)
DELAY = 20
HISTORY = 8


def filename(sat: str, day: datetime) -> str:
    if sat not in MONIKER or day not in days(day.year):
        raise ValueError("Invalid satellite or date")
    return f"{sat}-{day - HISTORY * H:%Y%m%d%H}-{day + 23 * H:%Y%m%d%H}.npz"


def read(src: Path, sat: str, day: datetime, delay: int = DELAY) -> Daily:
    if src.name != filename(sat, day) or delay < DELAY or delay > 180:
        raise ValueError("Check JPSS calendar and delay")
    verify(src)
    with np.load(src, allow_pickle=False) as f:
        p = f["points"]
        m = json.loads(str(f["meta"]))
    start, end = day - HISTORY * H, day + 23 * H
    if not (
        m["satellite"] == sat
        and tuple(m["channels"]) == BANDS
        and datetime.fromisoformat(m["start"]) == start
        and datetime.fromisoformat(m["end"]) == end
        and p.ndim == 2
        and p.shape[1] == 11
        and np.isfinite(p).all()
        and (p[:, 5] >= 0).all()
        and (p[:, 5] <= 55).all()
        and (p[:, 6:] > 65).all()
        and (p[:, 6:] < 330).all()
    ):
        raise ValueError("Invalid orbit or sensor record")
    times, release, n = [], [], []
    for item in m["files"]:
        a, b, c = [
            datetime.fromisoformat(item[k]) for k in ("begin", "end", "received")
        ]
        if not (start <= a < end and a < b <= c and (b - a) < H / 60):
            raise ValueError("Invalid ATMS clock")
        times.append((a - day) / H)
        release.append((c - day) / H + delay / 60)
        n.append(item["points"])
    if not np.array_equal(np.repeat(np.arange(len(n)), n), p[:, 0]) or np.any(
        np.diff(times) < 0
    ):
        raise ValueError("Invalid granule assignment")
    return Daily(day, p, np.asarray(times), np.asarray(release))


def collect(root: Path, workers: int, limit: int) -> int:
    root.mkdir(exist_ok=True, parents=True)
    count, miss = 0, 0
    for day in days(2026):
        for sat in MONIKER:
            dest = root / filename(sat, day)
            if dest.exists():
                read(dest, sat, day)
                continue
            if shutil.disk_usage(root).free < 15 * 1024**3:
                raise RuntimeError("Insufficient scratch space")
            with tempfile.TemporaryDirectory(dir=root, prefix="atms-") as scratch:
                try:
                    observe(
                        Path(scratch), sat, day - HISTORY * H, day + 23 * H, workers
                    )
                except (requests.RequestException, OSError, KeyError, ValueError) as ex:
                    LOG.warning("%s missing %s", dest.name, ex)
                    miss += 1
                    if miss >= 4:
                        raise RuntimeError("Review JPSS access") from ex
                    continue
                src = Path(scratch) / dest.name
                src.with_suffix(".sha256").write_text(digest(src) + "\n")
                data = read(src, sat, day)
                src.with_suffix(".sha256").replace(dest.with_suffix(".sha256"))
                src.replace(dest)
                count += 1
                LOG.info(
                    "%s confirmed %d points from %d granules, %.1f MiB",
                    dest.name,
                    len(data.p),
                    len(data.time),
                    dest.stat().st_size / 2**20,
                )
                if count == limit:
                    return miss
    return miss


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if collect(args.root, args.workers, args.limit):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
