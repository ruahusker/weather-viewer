"""Six-hour new snowfall from reporting stations in the IEM raw SHEF archive.

Read only SF (new snow), duration Q (six hours), type R (reading).
Older reports have a six-character key. Later archives include the default
type of event Z. Ignore all other elements in the multi-column station file.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import io
import logging
import time
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import requests

from .archive import AGENT, BASE
from .cooperative import stations
from .daily_reports import DIRECTORY
from .domain import WIDTH
from .observations import hour, instant

LOG = logging.getLogger(__name__)
SIX = DIRECTORY / "six"
SITES = {
    "IA": ("ALXI4", "DMX", "DSXI4", "DUBI4", "DVNI4", "SXGI4", "WLOI4"),
    "NE": ("GRWN1", "NPNN1", "OAXN1", "VTIN1", "HSTN1"),
    "KS": ("GDNK1", "TFOK1"),
    "MO": ("LSX", "PLHM7", "SPFM7", "WTCM7"),
}
IDS = sorted(name for subset in SITES.values() for name in subset)
HEADER = ("station", "utc_valid", "SFQRZZZ")
SNOW = np.dtype([("end", "i8"), ("site", "i4"), ("cell", "i4"), ("amount", "f4"), ("exact", "?")])


def extract(text: str) -> list[tuple[str, str, str]]:
    """Select the whitelisted observation columns from the bulk response."""
    reader = csv.DictReader(io.StringIO(text))
    columns = set(reader.fieldnames or [])
    keys = ("SFQRZZ", "SFQRZZZ")
    if not (set(keys) & columns and {"utc_valid", "station"} <= columns):
        raise ValueError("Missing six-hour observations")
    selected = []
    for row in reader:
        if row["station"] not in IDS:
            continue
        value = {row[k] for k in keys if row.get(k)}
        if len(value) == 1:
            selected.append((row["station"], row["utc_valid"], value.pop()))
    return selected


def collect(year: int, half: int) -> Path:
    """Explicit archive step. No weather observations are requested at run time."""
    start = date(year, half, 1)
    end = date(year + (half == 7), 7 if half == 1 else 1, 1)
    SIX.mkdir(parents=True, exist_ok=True)
    dest = SIX / f"{start}.csv"
    if dest.exists():
        return dest
    params = {"stations": ",".join(IDS), "sts": f"{start}T00:00Z", "ets": f"{end}T00:00Z", "what": "txt"}
    for attempt in range(4):
        try:
            response = requests.get(
                f"{BASE}/cgi-bin/request/hads.py", params=params, headers=AGENT, timeout=(10, 100)
            )
            response.raise_for_status()
            rows = extract(response.text)
            if len(rows) < 100:
                raise ValueError(f"Insufficient six-hour reports in {start}")
            break
        except (ValueError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(10 * 2**attempt)
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(HEADER)
        out.writerows(rows)
    tmp.replace(dest)
    LOG.info("%s %d reports", start, len(rows))
    time.sleep(15)
    return dest


def qualify(source: list[tuple[str, datetime, float]]) -> list[tuple[str, datetime, float, bool]]:
    """Match measurements within ten minutes of the end of a six-hour forecast.

    Count a maximum of four reports per station day for completeness. Never
    fill gaps with zeros, interpolate an amount or infer new snow from depth.
    """
    known = {}
    exact = set()
    for site, t, value in source:
        aligned = (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
        if abs((t - aligned).total_seconds()) > 600 or site not in IDS:
            continue
        if value == 0.0001:
            value = 0.0
        if not 0 <= value <= 20 or abs(round(value * 10) - value * 10) > 1e-5:
            continue
        key = site, aligned
        if t == aligned:
            exact.add(key)
        known[key] = value if known.get(key, value) == value else None
    counts = Counter((site, t.date()) for (site, t), v in known.items() if v is not None)
    months = Counter()
    for (site, day), count in counts.items():
        months[site, day.year, day.month] += min(4, count)
    return [
        (site, t, val, (site, t) in exact)
        for (site, t), val in known.items()
        if val is not None
        and months[site, t.year, t.month] * 10 >= 9 * 4 * calendar.monthrange(t.year, t.month)[1]
    ]


def reports(first: int, end: int) -> np.ndarray:
    """Use UTC observation timestamps and the existing COOP station positions."""
    inventory = {}
    for state, names in SITES.items():
        inventory.update({k: v for k, v in stations(state).items() if k in names})
    source = []
    for year in range(instant(first).year, instant(end - 1).year + 1):
        for half in (1, 7):
            path = SIX / f"{date(year, half, 1)}.csv"
            with path.open(newline="") as f:
                reader = csv.reader(f)
                if tuple(next(reader)) != HEADER:
                    raise ValueError(f"Unexpected six-hour archive {path}")
                for site, timestamp, value in reader:
                    t = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
                    if site in inventory and first <= hour(t) < end:
                        source.append((site, t, float(value)))
    items = []
    for site, t, amount, exact in qualify(source):
        if not first <= hour(t) < end:
            continue
        y, x, _ = inventory[site]
        items.append((hour(t), IDS.index(site), y * WIDTH + x, amount, exact))
    data = np.array(sorted(items), dtype=SNOW)
    if not len(data):
        raise ValueError("No qualifying six-hour measurements")
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=2020)
    parser.add_argument("--last", type=int, default=2026)
    args = parser.parse_args()
    for year in range(args.first, args.last + 1):
        for half in (1, 7):
            collect(year, half)
