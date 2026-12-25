"""Add stations across the contiguous United States to the original observing network.

Keep the original sites in their original order and reuse their packed values.
Only the new reports need to be downloaded. No other model data is read.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import requests

from .archive import AGENT, asos_request, batches, download
from .archive import BASE as IEM
from .coverage import BASE, LOWER_48
from .observations import SURFACE, hour, igra_rows, surface_rows

LOG = logging.getLogger(__name__)
NORTH = BASE / "conus"
NEW = ["CT", "DE", "MA", "MD", "ME", "NH", "NJ", "NY", "PA", "RI", "VT", "CA_QC", "CA_NB", "CA_NS"]
PRIOR = Path(__file__).with_name("sites.json")


def registry() -> None:
    """Prefer active stations with longer hourly records and measured precipitation."""
    directory = NORTH / "networks"
    directory.mkdir(exist_ok=True, parents=True)
    networks = {p.name: p for p in (BASE / "networks").glob("*_ASOS.json")}
    with requests.Session() as session:
        for state in NEW:
            name = state + "_ASOS"
            path = directory / (name + ".json")
            if not path.exists():
                response = session.get(f"{IEM}/geojson/network/{name}.geojson", headers=AGENT, timeout=40)
                response.raise_for_status()
                path.write_text(json.dumps(response.json()["features"]))
            networks[path.name] = path
    prior = json.loads(PRIOR.read_text())
    sites, upper = prior["surface"], prior["balloons"]
    old = len(sites)
    ids = {s["id"] for s in sites}
    eligible = []
    for key, path in sorted(networks.items()):
        for f in json.loads(path.read_text()):
            p = f["properties"]
            uid = p["sid"]
            if not p["online"] or not f["geometry"] or p["elevation"] is None or uid in ids:
                continue
            x, y = f["geometry"]["coordinates"][:2]
            year = int((p["archive_begin"] or "2099")[:4])
            home = p["country"] == "US" and p["state"] in LOWER_48
            if not (21 <= y <= 61 and -131 <= x <= -58 and year <= 2019):
                continue
            if not home and (p["country"] != "CA" or not uid.startswith("CY")):
                continue
            attr = p.get("attributes") or {}
            row = {
                "id": uid,
                "lon": x,
                "lat": y,
                "z": round(p["elevation"], 1),
                "state": p["state"],
                "country": p["country"],
                "asos": "HAS1MIN" in attr,
                "gauge": attr.get("HAS_PHOUR") == "1" and home,
                "start": year,
            }
            eligible.append(
                (
                    not home,
                    not row["asos"],
                    not row["gauge"],
                    "HASTAF" not in attr,
                    year,
                    uid,
                    row,
                )
            )
    for outside, *_, uid, row in sorted(eligible, key=lambda r: r[:-1]):
        radius = 144 if outside else 38 if row["asos"] else 61
        scale = math.cos(math.radians(row["lat"]))
        if uid not in ids and all(
            math.hypot((row["lon"] - s["lon"]) * scale, row["lat"] - s["lat"]) * 111 > radius for s in sites
        ):
            sites.append(row)
            ids.add(uid)
    LOG.info(
        "%s airports, %s new, %s ASOS",
        len(sites),
        len(sites) - old,
        sum(s["asos"] for s in sites),
    )
    inventory = BASE / "networks" / "igra2-station-list.txt"
    raw = {line[:11]: line for line in inventory.read_text().splitlines()}
    seen = {s["igra"] for s in upper}
    for f in json.loads((BASE / "networks" / "RAOB.json").read_text()):
        p = f["properties"]
        key = p["country"] + "M000" + str(p["synop"])
        if key in seen or key not in raw or not p["online"] or p["country"] not in ("US", "CA"):
            continue
        line = raw[key].split()
        y, x, z = map(float, line[1:4])
        if not (23 <= y <= 59 and -131 <= x <= -61 and int(line[-2]) >= 2024 and int(line[-1]) > 2500):
            continue
        if z < -150:
            continue
        upper.append(
            {
                "id": p["sid"],
                "lon": x,
                "lat": y,
                "z": z,
                "state": p["state"],
                "country": p["country"],
                "igra": key,
            }
        )
        seen.add(key)
    LOG.info("%s balloon sites", len(upper))
    out = NORTH / "sites.json"
    if out.exists() and json.loads(out.read_text()) != prior:
        raise ValueError("Incompatible station order")
    out.write_text(json.dumps(prior, indent=2))


def surface(first: int, last: int) -> None:
    sites = json.loads((NORTH / "sites.json").read_text())["surface"]
    n = len(json.loads(PRIOR.read_text())["surface"])
    with requests.Session() as session:
        for year in range(last, first - 1, -1):
            start = datetime(year, 1, 1, tzinfo=UTC)
            finish = start.replace(year=year + 1)
            end = min(finish, datetime.now(UTC).replace(minute=0))
            out = NORTH / "observations" / f"surface-{year}.npy"
            if out.exists():
                continue
            paths = []
            for i, keys in enumerate(batches(sites[n:])):
                path = NORTH / "archive" / str(year) / f"extra-{i:03d}.csv.gz"
                download(
                    session,
                    path,
                    f"{IEM}/cgi-bin/request/asos.py",
                    asos_request(keys, start, end),
                )
                paths.append(path)
            original = np.load(BASE / "observations" / out.name, mmap_mode="r", allow_pickle=False)
            base = hour(start)
            data = np.full((hour(finish) - base + 1, len(sites), len(SURFACE)), np.nan, np.float16)
            data[:, :n] = original
            for path in paths:
                t, index, values = surface_rows(path, sites)
                if np.any(index < n) or np.any(t < base) or np.any(t > hour(finish)):
                    raise ValueError(f"Invalid surface indices {path}")
                data[t - base, index] = values
            tmp = out.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.save(stream, data, allow_pickle=False)
            tmp.replace(out)
            LOG.info("Saved %d, %d temperatures", year, np.isfinite(data[..., 0]).sum())


def soundings() -> None:
    import shutil

    with requests.Session() as session:
        for site in json.loads((NORTH / "sites.json").read_text())["balloons"]:
            out = NORTH / "observations" / (site["id"] + ".npz")
            if out.exists():
                continue
            prior = BASE / "observations" / out.name
            if prior.exists():
                shutil.copy2(prior, out)
                continue
            key = site["igra"]
            path = NORTH / "archive" / f"{key}.zip"
            download(
                session,
                path,
                f"https://www.ncei.noaa.gov/pub/data/igra/data/data-por/{key}-data.txt.zip",
            )
            times, values = igra_rows(path, 2005)
            tmp = out.with_suffix(".part")
            with tmp.open("wb") as stream:
                np.savez(stream, hours=times, values=values)
            tmp.replace(out)
            LOG.info("Saved %d ascents at %s", len(times), site["id"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("catalog", "surface", "upper"))
    ap.add_argument("--first", type=int, default=2014)
    ap.add_argument("--last", type=int, default=2025)
    args = ap.parse_args()
    (NORTH / "observations").mkdir(exist_ok=True, parents=True)
    if args.kind == "catalog":
        registry()
    elif args.kind == "surface":
        surface(args.first, args.last)
    else:
        soundings()
