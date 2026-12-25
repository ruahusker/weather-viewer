"""Raw NWS cooperative station measurements used to learn 24 h snowfall.

Use the IEM raw observation service, never gap-filled daily climatologies.
The service supplies local observation time and reports traces as 0.0001 in.
Snow depth is not accumulated snowfall.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

from . import national_grid
from .archive import AGENT, BASE, STATES
from .daily_reports import DIRECTORY, FIELDS
from .domain import mask, pixel
from .observations import hour

LOG = logging.getLogger(__name__)


def obtain(path: Path, url: str, params: dict | None = None) -> None:
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with requests.get(BASE + url, headers=AGENT, params=params, timeout=(15, 90)) as req:
        req.raise_for_status()
        if params:
            if not req.content.startswith(b"nwsli,date,time,high_F,low_F,precip,snow_inch,snowd_inch"):
                raise ValueError("Unexpected raw COOP format")
        elif not req.json()["features"]:
            raise ValueError("Invalid station metadata")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(req.content)
        tmp.replace(path)
    time.sleep(6)


@lru_cache(maxsize=4)
def stations(state: str, *, national_cells: bool = False) -> dict[str, tuple[int, int, str]]:
    """Locate reporting sites, optionally on the original national training grid."""
    dest = DIRECTORY / f"{state}_COOP.json"
    obtain(dest, f"/geojson/network/{state}_COOP.geojson")
    sites = {}
    locate = national_grid.pixel if national_cells else pixel
    covered = national_grid.mask if national_cells else mask
    for item in json.loads(dest.read_bytes())["features"]:
        p = item["properties"]
        if not item.get("geometry") or p["state"] != state or not p.get("tzname"):
            continue
        lon, lat = item["geometry"]["coordinates"][:2]
        cell = locate(lat, lon)
        if cell and covered()[cell]:
            sites[p["sid"]] = (*cell, p["tzname"])
    return sites


@lru_cache(maxsize=40000)
def report_hour(day: str, clock: str, zone: str) -> int:
    local = datetime.strptime(day + " " + clock, "%Y-%m-%d %I %p")
    return hour(local.replace(tzinfo=ZoneInfo(zone)))


def inches(text: str, limit: float) -> float:
    try:
        amount = float(text)
    except (ValueError, TypeError):
        return np.nan
    if not 0 <= amount <= limit:
        return np.nan
    return 0.0 if amount == 0.0001 else amount


def rows(state: str, year: int) -> list[tuple]:
    inventory = stations(state)
    path = DIRECTORY / f"{state}_{year}.csv"
    obtain(
        path,
        "/cgi-bin/request/coopobs.py",
        {
            "network": state + "_COOP",
            "stations": "_ALL",
            "sts": f"{year}-01-01",
            "ets": f"{year}-12-31",
            "what": "download",
            "delim": "comma",
        },
    )
    history = {}
    values = []
    with path.open() as f:
        for row in csv.DictReader(f):
            name = row["nwsli"]
            if name not in inventory or not row["time"]:
                continue
            rain = inches(row["precip"], 30)
            snow = inches(row["snow_inch"], 54)
            if not (np.isfinite(rain) or np.isfinite(snow)):
                continue
            y, x, zone = inventory[name]
            t = report_hour(row["date"], row["time"], zone)
            previous = history.get(name)
            history[name] = t
            if not previous or t - previous != 24:
                continue
            values.append((t, name, y, x, rain, snow))
    LOG.info("Read %s %s, %d matched intervals", state, year, len(values))
    # Some small networks (especially DC) have only a few instruments.
    if state != "DC" and len(values) < 500:
        raise ValueError("Insufficient raw COOP measurements")
    return values


def pack(year: int) -> None:
    path = DIRECTORY / f"cooperative-{year}.npy"
    if path.exists():
        return
    data = np.concatenate([np.array(rows(state, year), dtype=FIELDS) for state in STATES])
    data.sort(order=["valid", "id"])
    if np.unique(data[["valid", "id"]]).size != len(data):
        raise ValueError("Duplicate COOP readings")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.save(f, data, allow_pickle=False)
    tmp.replace(path)
    LOG.info(
        "Packed %d snow and %d liquid amounts in %d",
        np.isfinite(data["snow"]).sum(),
        np.isfinite(data["water"]).sum(),
        year,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--first", type=int, default=2020)
    ap.add_argument("--last", type=int, default=2026)
    args = ap.parse_args()
    for y in range(args.first, args.last + 1):
        pack(y)
