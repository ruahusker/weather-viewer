"""Verify scored daily intervals against the raw annual reports on Vibe.

Independently reconstruct both reporting clocks, coordinates, flags and
amounts in the scored intervals. Keep station identifiers out of the report.
"""

from __future__ import annotations

import argparse
import gzip
import logging
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from pyproj import Transformer

from pipeline.plains import national_grid
from scripts.fart_agent import files as f
from scripts.fart_astra import daily_check, daily_plan, daily_score

LOG = logging.getLogger(__name__)
SOURCE = Path("data/plains/snow_archive")


@lru_cache(maxsize=90000)
def local(stamp: int, zone: str) -> bytes:
    instant = datetime.fromtimestamp(stamp * 3600, UTC)
    return instant.astimezone(ZoneInfo(zone)).strftime("%Y%m%d%H%M").encode()


def verify_sites(path: Path, reports: np.ndarray) -> tuple:
    import tzfpy

    trans = Transformer.from_crs(4326, 5070, always_xy=True)
    zones = {}
    station = {}
    ids, idx = np.unique(reports["id"], return_index=True)
    expected = {
        key: (int(row["y"]), int(row["x"]))
        for key, row in zip(ids, reports[idx], strict=True)
    }
    radius = []
    with path.open("rb") as lines:
        for line in lines:
            key = line[:11]
            if key not in expected:
                continue
            lat, lon = float(line[12:20]), float(line[21:30])
            cell = national_grid.pixel(lat, lon)
            if cell != expected[key] or key in station:
                raise ValueError("Changed station projection")
            y, x = cell
            u, v = trans.transform(lon, lat)
            radius.append(
                float(
                    np.hypot(
                        u - (-2361000 + (x + 0.5) * 3000),
                        v - (3177000 - (y + 0.5) * 3000),
                    )
                )
            )
            zone = tzfpy.get_tz(lon, lat)
            if not zone:
                raise ValueError("Missing observer time zone")
            zones[key] = zone
            station[key] = cell
    if set(station) != set(expected) or max(radius) > 5000:
        raise ValueError("Unmatched station or remote assignment")
    return zones, station, radius


def intervals(rows: np.ndarray, zones: dict, sites: dict) -> tuple:
    required = {}
    water = np.rint(rows["water"].astype("d") * 100)
    snow = np.rint(rows["snow"].astype("d") * 10)
    for i, (key, stamp, y, x) in enumerate(
        zip(*(rows[k] for k in ("id", "valid", "y", "x")), strict=True)
    ):
        if (y, x) != sites[key]:
            raise ValueError("Inconsistent station coordinates")
        for h in (24, 0):
            clock = local(int(stamp) - h, zones[key])
            if clock[-2:] != b"00" or not b"0500" <= clock[-4:] <= b"0900":
                raise ValueError("Wrong clock")
            token = key + clock
            required.setdefault(token, [False, False, None, None])
            if h == 0:
                item = required[token]
                if item[2] is not None:
                    raise ValueError("Repeated gauge")
                item[2] = int(water[i])
                item[3] = int(snow[i]) if np.isfinite(snow[i]) else None
    return required, int(np.isfinite(snow).sum())


def decode(raw: bytes, flag: bytes) -> int:
    """Nearest original hundredth inch of rain or tenth inch of new snow."""
    amount = int(raw)
    if amount < 0 or flag not in (b"", b"T"):
        raise ValueError("Invalid raw amount")
    return 0 if flag == b"T" else round((amount * 100) / 254)


def confirm(path: Path, requests: dict) -> tuple:
    snow = 0
    with gzip.open(path, "rb") as src:
        for line in src:
            if not line.startswith(b"US1") or line[21:25] not in (b"PRCP", b"SNOW"):
                continue
            key, day, field, raw, qual, qc, network, clock = line.rstrip(b"\r\n").split(
                b","
            )
            item = requests.get(key + day + clock)
            if item is None or qc or network != b"N" or qual not in (b"", b"T"):
                continue
            if field == b"SNOW" and item[3] is None:
                continue
            value = int(field == b"SNOW")
            if item[2 + value] is not None and decode(raw, qual) != item[2 + value]:
                raise ValueError("Reported quantity differs from the archive")
            if value and not item[1]:
                snow += 1
            item[value] = True
    if not all(x[0] and (x[3] is None or x[1]) for x in requests.values()):
        raise ValueError("Missing reporting endpoint")
    return len(requests), snow


def run(j: Path, sig: str) -> str:
    home = j / "unified/qc/astra/batch/daily"
    stats = f.check(home / "summary.json", sig)
    if stats["code"] != f.hash_file(Path(daily_score.__file__)):
        raise ValueError("Changed daily score")
    proof = f.check(home / "delivery.json", stats["delivery"])
    home, task, _ = daily_plan.load(j, proof["plan"])
    raw = SOURCE / "2026.csv.gz"
    meta = SOURCE / "ghcnd-stations.txt"
    inventory = {p.name: f.hash_file(p) for p in (raw, meta)}
    data = daily_plan.observations()
    rows = np.concatenate(
        [daily_plan.select(data, int(key)) for key in daily_check.cases(task)]
    )
    zones, sites, dist = verify_sites(meta, rows)
    lookup, expected = intervals(rows, zones, sites)
    LOG.info("Checking %s endpoints for %s intervals", len(lookup), len(rows))
    endpoints, snow = confirm(raw, lookup)
    n = stats["overall"]["qpf_0.01"]["values"]["r29a"]["reports"]
    ns = stats["overall"]["kuchera_0.1"]["values"]["r29a"]["reports"]
    if len(rows) != n or snow != expected or ns != snow:
        raise ValueError("Observation denominator changed")
    if any(f.hash_file(p) != inventory[p.name] for p in (raw, meta)):
        raise ValueError("Source changed during audit")
    return f.record(
        home / "raw.json",
        {
            "summary": sig,
            "code": f.hash_file(Path(__file__)),
            "files": inventory,
            "stations": len(sites),
            "time_zones": len(set(zones.values())),
            "max_distance_m": max(dist),
            "median_distance_m": float(np.median(dist)),
            "liquid": len(rows),
            "snow": snow,
            "endpoints": endpoints,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("sig")
    LOG.info("Raw checks %s", run(**vars(p.parse_args())))
