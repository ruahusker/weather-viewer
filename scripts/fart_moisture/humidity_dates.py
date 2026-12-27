"""Acquire a third calendar for a deployable 500 hPa moisture experiment.

Use the same calibrated 183 GHz sensors. The issue dates and valid 500 hPa
profiles on the original calendars are excluded. Collection does not touch
forecast outcomes. Keep only selected direct observations and their provenance.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests

from pipeline.atms import BANDS, MONIKER, observe
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.orbits import HISTORY, HOUR, Daily, verify

LOG = logging.getLogger(__name__)
EXTRA_LAG = 20


def dates() -> tuple[datetime, ...]:
    return tuple(
        datetime(2026, m, d, tzinfo=UTC)
        for m in range(1, 13)
        for d in ((6, 11, 14, 25) if m < 12 else (17, 20))
    )


def times() -> tuple[np.ndarray, np.ndarray]:
    issues = np.array(
        [int(d.timestamp()) // 3600 + i for d in dates() for i in range(24)]
    )
    lead = ((-issues - 2) % 12 + 2)[:, None]
    return issues, lead


def archive(root: Path, satellite: str, date: datetime) -> Path:
    if satellite not in MONIKER or date not in dates():
        raise ValueError("Unexpected date or instrument")
    return (
        root
        / f"{satellite}-{date - HISTORY * HOUR:%Y%m%d%H}-{date + 23 * HOUR:%Y%m%d%H}.npz"
    )


def read(path: Path, sat: str, date: datetime, lag: int = EXTRA_LAG) -> Daily:
    if archive(path.parent, sat, date) != path or not 0 <= lag <= 180:
        raise ValueError("Unexpected date, instrument or receipt delay")
    with np.load(path, allow_pickle=False) as z:
        info, points = json.loads(str(z["meta"])), z["points"]
    first = date - HISTORY * HOUR
    last = date + 23 * HOUR
    if (
        info["satellite"] != sat
        or tuple(info["channels"]) != BANDS
        or datetime.fromisoformat(info["start"]) != first
        or datetime.fromisoformat(info["end"]) != last
        or points.ndim != 2
        or points.shape[1] != 11
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid ATMS window")
    starts, ready, counts = [], [], []
    for g in info["files"]:
        a, b, c = (datetime.fromisoformat(g[k]) for k in ("begin", "end", "received"))
        if not (first <= a < last and a < b <= c and b - a < HOUR / 60):
            raise ValueError("Conflicting satellite timestamps")
        starts.append((a - date) / HOUR)
        ready.append((c - date) / HOUR + lag / 60.0)
        counts.append(g["points"])
    if not np.array_equal(
        points[:, 0], np.repeat(np.arange(len(counts)), counts)
    ) or np.any(np.diff(starts) < 0):
        raise ValueError("Invalid granule listing")
    return Daily(date, points, np.asarray(starts), np.asarray(ready))


def collect(root: Path, months: list[int], workers: int) -> None:
    root.mkdir(parents=True, exist_ok=True)
    failures = []
    for day in dates():
        if day.month not in months:
            continue
        if day + 24 * HOUR > datetime.now(UTC):
            raise ValueError("Unfinished day")
        for sat in MONIKER:
            dest = archive(root, sat, day)
            if dest.exists():
                verify(dest)
                read(dest, sat, day)
                continue
            if shutil.disk_usage(root).free < 25 * 1024**3:
                raise RuntimeError("Protect operational storage")
            with tempfile.TemporaryDirectory(dir=root, prefix="read-") as temp:
                src = Path(temp) / dest.name
                try:
                    observe(
                        Path(temp), sat, day - HISTORY * HOUR, day + 23 * HOUR, workers
                    )
                    read(src, sat, day)
                except (
                    requests.RequestException,
                    OSError,
                    KeyError,
                    ValueError,
                ) as exc:
                    failures.append(dest.name)
                    LOG.warning("Incomplete %s %s", dest.name, exc)
                    if len(failures) >= 3:
                        break
                    continue
                dest.with_suffix(".sha256").write_text(sha(src) + "\n")
                src.replace(dest)
                LOG.info(
                    "Collected %s %.2f MiB", dest.name, dest.stat().st_size / 2**20
                )
        if len(failures) >= 3:
            break
    if failures:
        raise RuntimeError(f"Unfinished measurements {failures}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--months",
        nargs="+",
        type=int,
        choices=range(1, 13),
        default=list(range(1, 13)),
    )
    p.add_argument("--workers", choices=(1, 2, 3), type=int, default=2)
    args = p.parse_args()
    collect(args.root, args.months, args.workers)
