"""Measure observation coverage, latency and data volume for a short ATMS pilot.

Read NOAA ATMS-SDR plus the corresponding geolocation file. No retrievals,
model fields or bias corrections. This program is independent of FART and
does not write to its data tree. Use the start time in UTC, allow for delayed
public availability and retain a local inventory for repeat measurements.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pipeline.atms import BANDS, MONIKER, decode, inventory, observe, parse

__all__ = ["BANDS", "MONIKER", "decode", "inventory", "observe", "parse"]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("start")
    p.add_argument("--hours", type=int, choices=range(1, 49), default=24)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    p.add_argument("--satellite", nargs="+", choices=MONIKER, default=list(MONIKER))
    a = p.parse_args()
    start = datetime.strptime(a.start, "%Y%m%d%H").replace(tzinfo=UTC)
    end = start + timedelta(hours=a.hours)
    if end > datetime.now(UTC):
        raise ValueError("Incomplete measurement window")
    a.root.mkdir(parents=True, exist_ok=True)
    for satellite in a.satellite:
        observe(a.root, satellite, start, end, a.workers)


if __name__ == "__main__":
    main()
