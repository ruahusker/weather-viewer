"""Build a private, issue-causal Pacific archive from radar-only NEXRAD NCR scans.

One record is a sequence of single-site composite reflectivity images on a
3 km azimuthal equidistant grid. Store exact keys and scan and product clocks.
A missing scan is distinct from a no-return bin. Keep all usable dry scans.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from pipeline.plains import pacific_obs

LOG = logging.getLogger(__name__)
ORIGIN = "https://unidata-nexrad-level3.s3.amazonaws.com/"
SITES = ("LGX", "BHX", "MUX", "VBX", "NKX")
LEADS = tuple(range(-1, 19))
MISSING = -128
LOCAL = threading.local()
LOCK = threading.Lock()
NEXT = 0.0
REQUEST_INTERVAL = 0.13


def design(folder: Path, year: int) -> list[dict]:
    """Systematic controls plus lows selected by lagged pressure only, >=48 h apart."""
    with np.load(folder / f"moorings-{year}.npz") as src:
        if list(src["stations"]) != list(pacific_obs.SITES):
            raise ValueError("Wrong order of pressure observations")
        obs = src["obs"][:, :, 0]
        start = int(src["first"])
    result = []
    # Alternate 00/12 UTC across calendar years, both on the GOES archive clock.
    for i, offset in enumerate(range(48 + 12 * (year % 2), len(obs) - 18, 48)):
        p = obs[offset - 1]
        previous = obs[offset - 7]
        low = bool(np.any((p < 1005) | ((p < 1012) & (previous - p >= 4))))
        if i % 2 == 0 or low:
            stamp = datetime.fromtimestamp((start + offset) * 3600, UTC)
            result.append(
                {"stamp": f"{stamp:%Y%m%d%H}", "low": low, "calendar": i % 2 == 0}
            )
    return result


def download(key: str, listing: bool = False) -> bytes:
    """A shared, bounded request rate, including retries."""
    global NEXT
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
    for retry in range(3):
        with LOCK:
            now = time.monotonic()
            wait = max(0, NEXT - now)
            NEXT = now + wait + REQUEST_INTERVAL
        time.sleep(wait)
        try:
            response = LOCAL.session.get(
                ORIGIN if listing else ORIGIN + key,
                params={"list-type": 2, "prefix": key} if listing else None,
                timeout=(5, 20),
            )
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if retry == 2:
                raise
            time.sleep(2 ** (2 * retry + 1))
    raise RuntimeError("No response")


def listing(site: str, date: datetime) -> list[tuple[int, str]]:
    prefix = f"{site}_NCR_{date:%Y_%m_%d}_"
    inventory = ElementTree.fromstring(download(prefix, True))
    if inventory.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete radar directory")
    keys = []
    for entry in inventory.findall(".//{*}Key"):
        name = entry.text or ""
        if not name.startswith(prefix) or len(name) != len(prefix) + 8:
            continue
        dt = datetime.strptime(name[len(prefix) :], "%H_%M_%S")
        t = date.replace(hour=dt.hour, minute=dt.minute, second=dt.second)
        keys.append((int(t.timestamp()), name))
    return sorted(keys, reverse=True)


def decode(
    payload: bytes, cutoff: int
) -> tuple[np.ndarray, tuple[float, float], int, int, int]:
    """Decode only product 37, validating the complete volume before use."""
    from metpy.io import Level3File

    radar = Level3File(BytesIO(payload))
    meta = radar.metadata
    start = int(meta["vol_time"].replace(tzinfo=UTC).timestamp())
    end = int(meta["prod_time"].replace(tzinfo=UTC).timestamp())
    if not cutoff - 1200 <= start <= end <= cutoff:
        raise ValueError("Invalid sweep clocks")
    if (
        radar.header.code != 37
        or radar.max_range != 230
        or radar.product_name != "Composite Reflectivity"
    ):
        raise ValueError("Expected single-station NCR")
    raw = np.asarray(radar.sym_block[0][0]["data"])
    if raw.shape != (464, 464):
        raise ValueError("Invalid grid")
    table = radar.map_data(np.arange(16))
    if not (
        np.isnan(table[0]) and np.any(table == 20) and np.isin(table[-1], (28, 75))
    ):
        raise ValueError("Unexpected radar level table")
    # Raster 1 km bins, row zero north, antenna at the center. Map the native
    # categorical levels before pooling. Use a 3x3 median to reject speckles.
    cut = np.nan_to_num(table[raw[40:-40, 40:-40]], nan=-32.0)
    bins = cut.reshape(128, 3, 128, 3).transpose(0, 2, 1, 3).reshape(128, 128, 9)
    pixels = np.partition(bins, 4, axis=2)[:, :, 4].astype(np.int8)
    return pixels, (radar.lon, radar.lat), start, end, int(table[-1])


def collect(folder: Path, site: str, stamp: str, last: int = 18) -> int:
    issue = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    path = folder / stamp / f"{site}.npz"
    first = 0
    coords = None
    dbz = np.full((len(LEADS), 128, 128), MISSING, np.int8)
    starts = np.zeros(len(LEADS), np.int64)
    ends = starts.copy()
    ceiling = np.zeros(len(LEADS), np.int8)
    keys = np.full(len(LEADS), "", "U40")
    if path.exists():
        with np.load(path) as done:
            if "ceiling" in done:
                if int(done["issue"]) != int(
                    issue.timestamp() // 3600
                ) or not np.array_equal(done["leads"], LEADS):
                    raise ValueError("Radar cache time mismatch")
                # Replays in progress can add observed hours, but never change
                # initialization or replace already scored observations.
                first = LEADS.index(int(done["last"])) + 1
                if last <= int(done["last"]):
                    return int((done["starts"][: LEADS.index(last) + 1] > 0).sum())
                for out, name in (
                    (dbz, "dbz"),
                    (starts, "starts"),
                    (ends, "ends"),
                    (ceiling, "ceiling"),
                    (keys, "keys"),
                ):
                    out[:first] = done[name][:first]
                coords = tuple(done["coords"])
    path.parent.mkdir(parents=True, exist_ok=True)
    cutoffs = [issue + timedelta(hours=h) for h in LEADS[first:] if h <= last]
    days = sorted({(dt - timedelta(seconds=1)).date() for dt in cutoffs})
    names = []
    for day in days:
        names += listing(site, datetime(day.year, day.month, day.day, tzinfo=UTC))
    names.sort(reverse=True)
    for i, dt in enumerate(cutoffs, first):
        cutoff = int(dt.timestamp())
        picks = [key for t, key in names if 300 <= cutoff - t <= 1200]
        for key in picks[:3]:
            try:
                pixels, xy, start, end, top = decode(download(key), cutoff)
            except (ValueError, KeyError, IndexError, OSError, EOFError) as exc:
                if str(exc) != "Invalid sweep clocks":
                    LOG.warning("%s %s", key, str(exc)[:100])
                continue
            if coords is not None and np.max(np.abs(np.subtract(coords, xy))) > 0.02:
                raise ValueError("Inconsistent antenna")
            coords = xy
            ceiling[i] = top
            dbz[i], keys[i], starts[i], ends[i] = pixels, key, start, end
            break
    if coords is None:
        LOG.warning("%s %s no valid scans", stamp, site)
        return 0
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(
        tmp,
        issue=int(issue.timestamp() // 3600),
        leads=LEADS,
        dbz=dbz,
        coords=coords,
        keys=keys,
        starts=starts,
        ends=ends,
        ceiling=ceiling,
        last=last,
    )
    tmp.replace(path)
    return int((starts > 0).sum())


def main() -> None:
    global REQUEST_INTERVAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--years", nargs="+", type=int)
    parser.add_argument("--stamps", nargs="+")
    parser.add_argument("--last", type=int, default=18, choices=LEADS)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--interval", type=float, default=REQUEST_INTERVAL)
    args = parser.parse_args()
    if not np.isfinite(args.interval) or args.interval < REQUEST_INTERVAL:
        parser.error("Request interval is too short")
    REQUEST_INTERVAL = args.interval
    from metpy.io import Level3File  # load once before worker threads

    del Level3File
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("metpy").setLevel(logging.ERROR)
    archive = args.root / "ncr"
    archive.mkdir(exist_ok=True)
    stamps = list(args.stamps or [])
    for year in args.years or ():
        rows = design(args.root / "obs", year)
        LOG.info(
            "%s launches %d with low %d", year, len(rows), sum(r["low"] for r in rows)
        )
        schedule = archive / f"origins-{year}.json"
        text = json.dumps(rows, indent=2)
        if schedule.exists() and schedule.read_text() != text:
            raise ValueError("Calendar already frozen")
        schedule.write_text(text)
        stamps += [r["stamp"] for r in rows]
    if not stamps:
        raise ValueError("Specify years or stamps")
    random.Random(3801).shuffle(stamps)

    def job(args2: tuple[str, str]) -> int:
        stamp, site = args2
        try:
            return collect(archive, site, stamp, args.last)
        except (requests.RequestException, ValueError, ElementTree.ParseError) as exc:
            LOG.warning("%s %s %s", stamp, site, exc)
            return 0

    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [(stamp, site) for stamp in stamps for site in SITES]
        count = 0
        for i, n in enumerate(pool.map(job, jobs), 1):
            count += n
            if i % 5 == 0:
                LOG.info("%d/%d sequences %d valid scans", i, len(jobs), count)


if __name__ == "__main__":
    main()
