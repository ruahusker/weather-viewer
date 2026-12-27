"""Assemble a bounded independent JPSS sample for all FART launch hours.

Per-satellite raw granules and S3 listings are temporary. Only the filtered
observations, timestamps, file identities and hashes survive a completed day.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from pipeline.atms import BANDS, MONIKER, observe
from scripts.fart_moisture.microwave import YEARS

LOG = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
HISTORY = 8


def days(year: int) -> list[datetime]:
    if year not in YEARS:
        raise ValueError("Outside the JPSS experiment")
    return [
        datetime(year, month, day, tzinfo=UTC)
        for month in range(5 if year == 2023 else 1, 13)
        for day in (3, 17 if month < 12 else 11)
    ]


def path_for(root: Path, satellite: str, date: datetime) -> Path:
    if satellite not in MONIKER or date not in days(date.year):
        raise ValueError("Unexpected satellite or sample date")
    return (
        root
        / f"{satellite}-{date - HISTORY * HOUR:%Y%m%d%H}-{date + 23 * HOUR:%Y%m%d%H}.npz"
    )


def verify(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"JPSS archive changed {path.name}")
    return digest


@dataclass
class Daily:
    day: datetime
    p: np.ndarray
    time: np.ndarray
    available: np.ndarray

    @classmethod
    def load(cls, src: Path, sat: str, day: datetime) -> Daily:
        if src != path_for(src.parent, sat, day):
            raise ValueError("Wrong JPSS clock or instrument")
        with np.load(src, allow_pickle=False) as z:
            info, p = json.loads(str(z["meta"])), z["points"]
        if not (
            info["satellite"] == sat
            and tuple(info["channels"]) == BANDS
            and datetime.fromisoformat(info["start"]) == day - HISTORY * HOUR
            and datetime.fromisoformat(info["end"]) == day + 23 * HOUR
            and p.ndim == 2
            and p.shape[1] == 11
            and np.isfinite(p).all()
        ):
            raise ValueError("Unexpected JPSS calendar archive")
        times, ready, counts = [], [], []
        for g in info["files"]:
            start, end, receipt = (
                datetime.fromisoformat(g[k]) for k in ("begin", "end", "received")
            )
            if (
                not day - HISTORY * HOUR <= start < end <= receipt
                or start >= day + 23 * HOUR
            ):
                raise ValueError("Invalid sensor times")
            times.append((start - day) / HOUR)
            ready.append((receipt - day) / HOUR)
            counts.append(g["points"])
        if not np.array_equal(p[:, 0], np.repeat(np.arange(len(counts)), counts)):
            raise ValueError("Mismatched granule ordering")
        # Use the source metadata at full time precision for eligibility.
        return cls(day, p, np.asarray(times), np.asarray(ready))

    def at(self, issue: datetime) -> tuple[np.ndarray, np.ndarray]:
        h = (issue - self.day) / HOUR
        if not 0 <= h < 24 or h % 1:
            raise ValueError("Invalid forecast clock")
        series = (self.time >= h - HISTORY) & (self.time < h) & (self.available <= h)
        index = self.p[:, 0].astype(int)
        mask = series[index]
        return self.p[mask], (h - self.time[index[mask]]).astype("f")


def acquire(root: Path, year: int, workers: int, months: list[int]) -> int:
    root.mkdir(parents=True, exist_ok=True)
    missing = 0
    for day in days(year):
        if day.month not in months:
            continue
        if day + 24 * HOUR > datetime.now(UTC):
            raise ValueError("Incomplete weather date")
        for sat in MONIKER:
            path = path_for(root, sat, day)
            if path.exists():
                verify(path)
                continue
            if shutil.disk_usage(root).free < 12 * 1024**3:
                raise RuntimeError("Insufficient scratch space")
            with tempfile.TemporaryDirectory(dir=root, prefix="archive-") as temp:
                try:
                    observe(
                        Path(temp), sat, day - HISTORY * HOUR, day + 23 * HOUR, workers
                    )
                except (
                    requests.RequestException,
                    OSError,
                    ValueError,
                    KeyError,
                ) as err:
                    LOG.warning("Missing %s %s", path.name, err)
                    missing += 1
                    if missing >= 4:
                        raise RuntimeError("Review satellite source failures") from err
                    continue
                result = Path(temp) / path.name
                Daily.load(result, sat, day)
                digest = hashlib.sha256(result.read_bytes()).hexdigest()
                path.with_suffix(".sha256").write_text(digest + "\n")
                result.replace(path)
                LOG.info("Saved %s %.2f MiB", path.name, path.stat().st_size / 2**20)
    return missing


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--years", nargs="+", type=int, choices=YEARS, required=True)
    parser.add_argument(
        "--months",
        nargs="+",
        type=int,
        choices=range(1, 13),
        default=list(range(1, 13)),
    )
    parser.add_argument("--workers", type=int, choices=range(1, 4), default=2)
    a = parser.parse_args()
    errors = sum(acquire(a.folder, y, a.workers, a.months) for y in a.years)
    LOG.info("Missing windows %d", errors)
    raise SystemExit(int(bool(errors)))
