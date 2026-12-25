"""Retrieve primary station observations from Iowa Environmental Mesonet.

No imports from viewer data loaders. The only weather requests in this module
are for routine airport reports and observed balloon soundings.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import requests

from .coverage import NATIONAL, ROOT, STATES

LOG = logging.getLogger(__name__)
BASE = "https://mesonet.agron.iastate.edu"
REGION = [
    "SD",
    "ND",
    "MT",
    "WY",
    "CO",
    "NM",
    "OK",
    "AR",
    "IL",
    "WI",
    "MN",
    "TX",
    "LA",
    "MS",
    "IN",
    "KY",
    "TN",
    "MI",
    "OH",
    "AL",
    "GA",
    "FL",
    "WV",
    "NC",
    "SC",
    "VA",
    "UT",
    "ID",
    "AZ",
    "NV",
    "OR",
    "WA",
    "CA",
]
NETWORKS = (
    [s + "_ASOS" for s in (*STATES, *REGION)]
    + ["CA_" + s + "_ASOS" for s in ("AB", "BC", "SK", "MB", "ON", "NT")]
    + ["MX__ASOS", "RAOB"]
)
FIELDS = [
    "tmpf",
    "dwpf",
    "sknt",
    "drct",
    "gust",
    "p01i",
    "mslp",
    "alti",
    "vsby",
    "skyc1",
    "skyc2",
    "skyc3",
    "skyl1",
    "skyl2",
    "skyl3",
    "wxcodes",
]
AGENT = {"User-Agent": "WXViewer-Plains/1.0 (https://www.vibeprojects.us/wx/)"}


def fetch_catalog() -> None:
    """Cache the input network registry once for reproducible site selection."""
    folder = ROOT / "networks"
    folder.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for name in NETWORKS:
            path = folder / (name + ".json")
            if path.is_file():
                continue
            with session.get(
                f"{BASE}/geojson/network/{name}.geojson", headers=AGENT, timeout=40
            ) as response:
                response.raise_for_status()
                features = response.json()["features"]
                LOG.info("%s %d", name, len(features))
                path.write_text(json.dumps(features))
            time.sleep(0.55)


BALLOONS = [
    "KOAX",
    "KTOP",
    "KLBF",
    "KDDC",
    "KSGF",
    "KDVN",
    "KMPX",
    "KABR",
    "KUNR",
    "KOUN",
    "KILX",
    "KAMA",
    "KRIW",
    "KFWD",
    "KGGW",
    "KGJT",
    "KABQ",
    "KBIS",
    "KGRB",
    "KINL",
    "KLZK",
    "KSHV",
    "KMAF",
    "KLMN",
    "KTFX",
    "KDRT",
    "KCRP",
    "KEPZ",
    "KSLC",
    "KBOI",
    "KLKN",
    "KFGZ",
    "KOTX",
    "KVEF",
    "KUIL",
    "KREV",
    "KJAN",
    "KLCH",
    "KBNA",
    "KDTX",
    "KAPX",
    "KILN",
    "CWSE",
    "CXWI",
    "CYQD",
    "CWPL",
    "CWVK",
    "CYYQ",
    "CYSM",
]
BATCH = 40


def create_sites() -> dict[str, list[dict]]:
    """Use dense local coverage, favor long records and ASOS gauges upwind."""
    import math

    def distance_km(a: dict, b: dict) -> float:
        dx = (a["lon"] - b["lon"]) * math.cos(math.radians((a["lat"] + b["lat"]) / 2))
        return 111 * math.hypot(dx, a["lat"] - b["lat"])

    # The IEM station inventory includes several rounded or historical launch
    # locations. Use the IGRA coordinates attached to the soundings themselves.
    inventory = ROOT / "networks" / "igra2-station-list.txt"
    if not inventory.exists():
        r = requests.get(
            "https://www.ncei.noaa.gov/pub/data/igra/igra2-station-list.txt", headers=AGENT, timeout=40
        )
        r.raise_for_status()
        inventory.write_bytes(r.content)
    coords = {line[:11]: line.split()[1:4] for line in inventory.read_text().splitlines()}
    sites, remote, balloons = [], [], {}
    for net in NETWORKS:
        for f in json.loads((ROOT / "networks" / (net + ".json")).read_text()):
            p = f["properties"]
            if not p["online"] or not f["geometry"] or p["elevation"] is None:
                continue
            lon, lat = f["geometry"]["coordinates"][:2]
            sid = p["sid"]
            row = {
                "id": sid,
                "lon": lon,
                "lat": lat,
                "z": round(p["elevation"], 1),
                "state": p["state"],
                "country": p["country"],
            }
            if net == "RAOB":
                if sid in BALLOONS:
                    key = p["country"] + "M000" + str(p["synop"])
                    lat, lon, elev = map(float, coords[key])
                    balloons[sid] = dict(row, igra=key, lat=lat, lon=lon, z=elev)
                continue
            attr = p.get("attributes") or {}
            begin = (p["archive_begin"] or "2099")[:4]
            row.update(
                asos="HAS1MIN" in attr,
                gauge=attr.get("HAS_PHOUR") == "1" and p["country"] == "US",
                start=int(begin),
            )
            if net[:2] in STATES and p["country"] == "US":
                sites.append(row)
            elif 22 <= lat <= 61 and -126 <= lon <= -77 and begin <= "2017":
                if p["country"] == "CA" and not sid.startswith("CY"):
                    continue
                remote.append((not row["asos"], "HASTAF" not in attr, not p["synop"], begin, sid, row))

    center = {"lon": -97, "lat": 40}
    for *_, row in sorted(remote):
        km = distance_km(center, row)
        spacing = 54 if km < 830 else 100 if km < 1350 else 160 if km < 2000 else 220
        if all(distance_km(row, s) > spacing for s in sites):
            sites.append(row)
    sites.sort(key=lambda s: (s["state"] not in STATES, not s["asos"], distance_km(center, s)))
    assert len({s["id"] for s in sites}) == len(sites)
    return {"surface": sites, "balloons": [balloons[s] for s in BALLOONS]}


def catalog() -> dict[str, list[dict]]:
    """The ordered observation sites are part of the model's input contract."""
    path = ROOT / "sites.json"
    if not path.exists():
        path = Path(__file__).with_name("conus-sites.json" if NATIONAL else "sites.json")
    return json.loads(path.read_text())


def asos_request(sites: list[str], start: datetime, end: datetime) -> dict:
    """Request actual hourly reports only. The IEM end time is exclusive."""
    return {
        "station": sites,
        "sts": start.strftime("%Y-%m-%dT%H:%MZ"),
        "ets": end.strftime("%Y-%m-%dT%H:%MZ"),
        "report_type": 3,
        "data": FIELDS,
        "tz": "Etc/UTC",
        "format": "onlycomma",
        "latlon": "no",
        "elev": "no",
        "missing": "M",
        "trace": "T",
        "direct": "no",
    }


def batches(sites: list[dict], n: int = BATCH) -> Iterator[list[str]]:
    for start in range(0, len(sites), n):
        yield [s["id"] for s in sites[start : start + n]]


def download(session: requests.Session, path: Path, url: str, params: dict | None = None) -> None:
    """Serial, restartable archive transfer. A partial file is never reused."""
    if path.is_file():
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".partial")
    for attempt in range(5):
        t0 = time.monotonic()
        try:
            with session.get(url, params=params, headers=AGENT, stream=True, timeout=(15, 240)) as r:
                r.raise_for_status()
                raw = 0
                with gzip.open(tmp, "wb", compresslevel=2) if params else tmp.open("wb") as out:
                    for chunk in r.iter_content(262144):
                        if not raw and not chunk.startswith(b"station,valid," if params else b"PK"):
                            raise ValueError(f"Unexpected response {chunk[:160]!r}")
                        out.write(chunk)
                        raw += len(chunk)
                    if raw < 1024:
                        raise ValueError("Empty response")
            tmp.replace(path)
            LOG.info("Saved %s (%.1f MB in %.1fs)", path, raw / 1e6, time.monotonic() - t0)
            time.sleep(3)
            return
        except (requests.RequestException, ValueError) as exc:
            LOG.warning("%s attempt %d: %.200s", path, attempt + 1, exc)
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(min(65 * 2**attempt, 300))


def history(kind: str, oldest: int, newest: int) -> None:
    sites = catalog()
    errors = []
    with requests.Session() as session:
        if kind == "balloons":
            for site in sites[kind]:
                key = site["igra"]
                try:
                    download(
                        session,
                        ROOT / "archive" / f"{key}.zip",
                        f"https://www.ncei.noaa.gov/pub/data/igra/data/data-por/{key}-data.txt.zip",
                    )
                except (requests.RequestException, ValueError):
                    errors.append(key)
        else:
            for year in range(newest, oldest - 1, -1):
                start = datetime(year, 1, 1, tzinfo=UTC)
                end = min(start.replace(year=year + 1), datetime.now(UTC).replace(minute=0))
                for idx, keys in enumerate(batches(sites[kind])):
                    file = ROOT / "archive" / str(year) / f"{idx:03d}.csv.gz"
                    try:
                        download(
                            session, file, f"{BASE}/cgi-bin/request/asos.py", asos_request(keys, start, end)
                        )
                    except (requests.RequestException, ValueError):
                        errors.append(file.name)
    if errors:
        raise RuntimeError(f"Incomplete downloads: {errors}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kind", choices=("catalog", "surface", "balloons"))
    ap.add_argument("--oldest", type=int, default=2005)
    ap.add_argument("--newest", type=int, default=datetime.now(UTC).year)
    args = ap.parse_args()
    if args.kind == "catalog":
        fetch_catalog()
        with (ROOT / "sites.json").open("x") as out:
            json.dump(create_sites(), out, indent=2)
    else:
        history(args.kind, args.oldest, args.newest)
