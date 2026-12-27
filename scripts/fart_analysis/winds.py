"""Summarize pre-issue Level II radial velocity on the private study calendar.

Use the same Py-ART volume decoder and fit as FART. Keep the twenty height
estimates and quality, antenna, timing, public object name and original
digest. The issue day, UTC hour and selected sites never depend on weather.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pipeline.plains import doppler_data, doppler_fit
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import YEARS, H, wind_sites

LOG = logging.getLogger(__name__)
SESSION: requests.Session | None = None
DELAY = timedelta(minutes=3)
SPAN = timedelta(minutes=20)
MAX_SIZE = 40 * 1024**2


def initialize() -> None:
    """A private Mac installation needs only the standalone decoder from Py-ART."""
    global SESSION
    name = "pyart.io.nexrad_level2"
    if name not in sys.modules:
        pkg = importlib.metadata.distribution("arm-pyart")
        if pkg.version != "2.2.1":
            raise ValueError("Recheck Py-ART format and parity")
        spec = importlib.util.spec_from_file_location(
            name, pkg.locate_file("pyart/io/nexrad_level2.py")
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("No NEXRAD decoder")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    SESSION = requests.Session()
    SESSION.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3,
                connect=2,
                read=2,
                backoff_factor=0.8,
                status_forcelist=[429, 500, 502, 503, 504],
            )
        ),
    )


def prefix(site: str, issue: datetime) -> str:
    if (
        site not in doppler_data.PAIRS
        or issue.tzinfo != UTC
        or issue.minute
        or issue.second
        or issue.microsecond
    ):
        raise ValueError("Unexpected wind issue")
    t = issue - H
    return f"{t:%Y/%m/%d}/{site}/{site}{t:%Y%m%d_%H}"


def options(content: bytes, site: str, issue: datetime) -> list[dict]:
    """Archive copies made during migration cannot certify historical delivery.

    The development years use a simulated three-minute delay after scan end.
    The 2026 test also requires actual object publication by the forecast cutoff.
    """
    stem = prefix(site, issue)
    rows = []
    for x in ET.fromstring(content).findall("{*}Contents"):
        k = x.findtext("{*}Key", "")
        if not k.startswith(stem) or not k.endswith("_V06") or len(k) != len(stem) + 8:
            continue
        try:
            a = datetime.strptime(k.split("/")[-1][4:19], "%Y%m%d_%H%M%S").replace(
                tzinfo=UTC
            )
            size = int(x.findtext("{*}Size", "0"))
            b = datetime.fromisoformat(x.findtext("{*}LastModified", ""))
        except ValueError:
            continue
        if (
            not timedelta(seconds=435) <= issue - a <= SPAN
            or not 0 < size <= MAX_SIZE
            or b.tzinfo is None
            or b < a
            or (issue.year == 2026 and b > issue)
        ):
            continue
        rows.append({"key": k, "bytes": size, "modified": b.isoformat()})
    return sorted(rows, key=lambda x: x["key"], reverse=True)


def check(info: dict, site: str, issue: datetime) -> None:
    if (
        info["site"] != site
        or info["issue"] != issue.isoformat()
        or not info["key"].startswith(prefix(site, issue))
    ):
        raise ValueError("Invalid volume identity")
    a, b, c = [datetime.fromisoformat(info[k]) for k in ("start", "end", "modified")]
    if (
        not issue - SPAN <= a < b <= issue - DELAY
        or c < b
        or (issue.year == 2026 and c > issue)
        or abs(
            (
                a
                - datetime.strptime(
                    info["key"].split("/")[-1][4:19], "%Y%m%d_%H%M%S"
                ).replace(tzinfo=UTC)
            ).total_seconds()
        )
        > 3
        or not (
            20 < info["lat"] < 55
            and -130 < info["lon"] < -60
            and -150 < info["z"] < 4000
        )
    ):
        raise ValueError("Wind volume timing or geometry")
    if len(info["sha256"]) != 64 or not 0 < info["bytes"] <= MAX_SIZE:
        raise ValueError("Invalid source")


def read(path: Path, site: str, issue: datetime) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as f:
        info = json.loads(str(f["metadata"]))
        profile = f["profile"]
    check(info, site, issue)
    if profile.shape != (len(doppler_fit.HEIGHTS), 5) or np.isinf(profile).any():
        raise ValueError("Invalid Doppler profile")
    return profile, info


def destination(folder: Path, site: str, issue: datetime) -> Path:
    return folder / f"{issue.year:04}" / f"{site}_{issue:%Y%m%d%H}.npz"


def collect(job: tuple[Path, str, int]) -> tuple[str, int, int]:
    folder, site, hour = job
    issue = instant(hour)
    dest = destination(folder, site, issue)
    if dest.exists():
        data, _ = read(dest, site, issue)
        return "cached", int(np.isfinite(data[:, 0]).sum()), 0
    if SESSION is None:
        raise RuntimeError("Initialize worker first")
    url = doppler_data.BUCKET + "/"
    total = 0
    try:
        r = SESSION.get(
            url,
            params={"list-type": "2", "prefix": prefix(site, issue)},
            timeout=(6, 30),
        )
        r.raise_for_status()
        for row in options(r.content, site, issue):
            s = SESSION.get(url + row["key"], timeout=(8, 55))
            s.raise_for_status()
            total += len(s.content)
            if len(s.content) != row["bytes"]:
                raise ValueError("Truncated volume")
            try:
                rings, timing = doppler_data.read(BytesIO(s.content), issue)
            except (ValueError, OSError, IndexError):
                continue
            if datetime.fromisoformat(timing["end"]) > issue - DELAY:
                continue
            info = {
                **row,
                **timing,
                "site": site,
                "issue": issue.isoformat(),
                "sha256": hashlib.sha256(s.content).hexdigest(),
            }
            check(info, site, issue)
            p = doppler_fit.fit(rings)
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f, profile=p, metadata=json.dumps(info, allow_nan=False)
                )
            tmp.replace(dest)
            return "recorded", int(np.isfinite(p[:, 0]).sum()), total
    except requests.RequestException as error:
        LOG.warning("Network error at %s %s", dest.name, error)
        return "network", 0, total
    return "missing", 0, total


def run(folder: Path, years: list[int], workers: int, limit: int) -> None:
    tasks = []
    for year in years:
        (folder / str(year)).mkdir(parents=True, exist_ok=True)
        tasks.extend(
            (folder, site, h) for h, sites in wind_sites(year).items() for site in sites
        )
    if len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate wind sample")
    if limit > 0:
        tasks = tasks[:limit]
    stats = {"cached": 0, "recorded": 0, "missing": 0, "network": 0}
    levels = total = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        for i, (kind, n, b) in enumerate(pool.map(collect, tasks), 1):
            stats[kind] += 1
            levels += n
            total += b
            if i % 40 == 0 or i == len(tasks) or i == 8:
                LOG.info(
                    "%d/%d %s %d levels %.2f GiB",
                    i,
                    len(tasks),
                    stats,
                    levels,
                    total / 1024**3,
                )
    if stats["network"]:
        raise SystemExit(2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    p.add_argument("--workers", default=3, type=int, choices=range(1, 6))
    p.add_argument("--limit", default=0, type=int)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(args.folder, args.years, args.workers, args.limit)


if __name__ == "__main__":
    main()
