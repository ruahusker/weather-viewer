"""Bounded, resumable ATMS history for FART trials, never a scheduled downloader.

The hours are fixed by the clock, independent of weather and downstream scores.
Cache only filtered brightness temperatures, source hashes and availability
metadata. Inventory and raw HDF files live in a per-day temporary directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from scripts.fart_atms_probe import BANDS, MONIKER, observe

LOG = logging.getLogger(__name__)
HOURS = 5
YEARS = (2023, 2024, 2025, 2026)


def dates(year: int) -> list[datetime]:
    if year not in YEARS:
        raise ValueError("Year outside microwave pilot")
    return [
        datetime(year, month, day, hour, tzinfo=UTC)
        for month in range(1, 13)
        for day in ((8, 22) if month != 12 else (7, 14))
        for hour in (10, 22)
    ]


def filename(sat: str, issue: datetime) -> str:
    return f"{sat}-{issue - timedelta(hours=HOURS):%Y%m%d%H}-{issue:%Y%m%d%H}.npz"


def load(path: Path, sat: str, issue: datetime) -> tuple[np.ndarray, np.ndarray]:
    """Enforce both exposure and public receipt before the launch.

    Times returned are age at the start of the granule in hours. Assign
    the oldest age to every footprint in each 32-second file.
    """
    if issue.tzinfo != UTC or path.name != filename(sat, issue):
        raise ValueError("Unexpected ATMS issue or filename")
    with np.load(path, allow_pickle=False) as z:
        p, info = z["points"], json.loads(str(z["meta"]))
    start = issue - timedelta(hours=HOURS)
    if not (
        info["satellite"] == sat
        and sat in MONIKER
        and tuple(info["channels"]) == BANDS
        and info["start"] == start.isoformat()
        and info["end"] == issue.isoformat()
        and p.ndim == 2
        and p.shape[1] == 11
        and np.isfinite(p).all()
        and np.all((p[:, 5] >= 0) & (p[:, 5] <= 55))
        and np.all((p[:, 6:] > 65) & (p[:, 6:] < 330))
    ):
        raise ValueError("Wrong ATMS inventory")
    ages, counts = [], []
    for m in info["files"]:
        begin, end, received = (
            datetime.fromisoformat(m[k]) for k in ("begin", "end", "received")
        )
        if not start <= begin < issue or not begin <= end <= received:
            raise ValueError("Invalid ATMS time metadata")
        ages.append(
            (issue - begin).total_seconds() / 3600 if received <= issue else np.nan
        )
        counts.append(m["points"])
    index = np.repeat(np.arange(len(ages)), counts)
    if not np.array_equal(index, p[:, 0]):
        raise ValueError("Unexpected ATMS granule counts")
    a = np.asarray(ages, np.float32)[index]
    keep = np.isfinite(a)
    return p[keep], a[keep]


def collect(root: Path, year: int, workers: int, months: list[int]) -> int:
    root.mkdir(parents=True, exist_ok=True)
    issues = [i for i in dates(year) if i.month in months]
    failed = 0
    for day in sorted({t.date() for t in issues}):
        with tempfile.TemporaryDirectory(dir=root, prefix="probe-") as tmp:
            for issue in [i for i in issues if i.date() == day]:
                if issue > datetime.now(UTC):
                    raise ValueError("Future measurement window")
                for sat in MONIKER:
                    dest = root / filename(sat, issue)
                    file = dest if dest.is_file() else Path(tmp) / dest.name
                    try:
                        if not file.exists():
                            if shutil.disk_usage(root).free < 6 * 1024**3:
                                raise RuntimeError("Insufficient research storage")
                            observe(
                                Path(tmp),
                                sat,
                                issue - timedelta(hours=HOURS),
                                issue,
                                workers,
                            )
                        p, _ = load(file, sat, issue)
                        digest = hashlib.sha256(file.read_bytes()).hexdigest()
                        certificate = dest.with_suffix(".sha256")
                        if (
                            certificate.exists()
                            and certificate.read_text().strip() != digest
                        ):
                            raise ValueError("Changed ATMS file")
                        if file != dest:
                            file.replace(dest)
                        if not certificate.exists():
                            certificate.write_text(digest + "\n")
                        LOG.info(
                            "%s %d on time, %.2f MiB",
                            dest.name,
                            len(p),
                            dest.stat().st_size / 2**20,
                        )
                    except (
                        ValueError,
                        KeyError,
                        OSError,
                        requests.RequestException,
                    ) as exc:
                        LOG.warning("%s unavailable %s", dest.name, exc)
                        failed += 1
            if failed >= 10:
                raise RuntimeError("Review failed dates before further downloads")
    return failed


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--years", nargs="+", choices=YEARS, required=True, type=int)
    parser.add_argument(
        "--months",
        nargs="+",
        choices=range(1, 13),
        default=list(range(1, 13)),
        type=int,
    )
    parser.add_argument("--workers", choices=range(1, 5), default=2, type=int)
    a = parser.parse_args()
    missing = sum(collect(a.root, year, a.workers, a.months) for year in a.years)
    LOG.info("%d missing windows", missing)
    raise SystemExit(int(bool(missing)))
