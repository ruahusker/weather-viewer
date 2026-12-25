"""Build matched radar histories for learning the growth and decay of echoes.

Each date supplies one preselected site, initialization and valid time. Keep
missing beams distinct from quiet weather. Read only measured reflectivity
and terrain, with a strict time cutoff on every initial sweep.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import struct
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from scipy.ndimage import uniform_filter
from urllib3.util.retry import Retry

from . import radar_history, volume
from .coverage import EXTENDED, ROOT
from .domain import grid, mask, terrain
from .doppler_data import BUCKET, read
from .radar_columns import at_km, linear_z
from .storm_dates import design

LOG = logging.getLogger(__name__)
ARCHIVE = ROOT / "storm_growth" / "v1"
RADIUS = 144_000


@lru_cache(maxsize=1)
def geometry() -> tuple[np.ndarray, ...]:
    area = mask()
    return np.nonzero(area) + tuple(x[area] for x in (*grid(), terrain()))


def keys(
    session: requests.Session, site: str, hour: datetime
) -> list[tuple[datetime, str]]:
    prefix = f"{hour:%Y/%m/%d}/{site}/{site}{hour:%Y%m%d_%H}"
    r = session.get(
        BUCKET + "/", params={"list-type": "2", "prefix": prefix}, timeout=(7, 25)
    )
    r.raise_for_status()
    tree = ElementTree.fromstring(r.content)
    if tree.findtext("{*}IsTruncated", "false") != "false":
        raise ValueError("Incomplete Archive II inventory")
    found = []
    for row in tree.findall("{*}Contents"):
        key = row.findtext("{*}Key", "")
        if (
            key.startswith(prefix)
            and key.endswith("_V06")
            and len(key) == len(prefix) + 8
        ):
            stamp = datetime.strptime(
                key.split("/")[-1][4:19], "%Y%m%d_%H%M%S"
            ).replace(tzinfo=UTC)
            found.append((stamp, key))
    return found


def column(
    session: requests.Session, site: str, when: datetime, future: bool
) -> volume.SweepStack | None:
    cutoff = when + timedelta(minutes=10 if future else 0)
    scans = keys(session, site, when - timedelta(hours=1))
    if future:
        scans += keys(session, site, when)
    for start, key in sorted(scans, reverse=True):
        if not 450 <= (cutoff - start).total_seconds() <= 1200:
            continue
        with session.get(BUCKET + "/" + key, stream=True, timeout=(8, 55)) as response:
            response.raise_for_status()
            length = int(response.headers.get("Content-Length", "0"))
            if not 0 < length <= 35_000_000:
                continue
            data = response.content
        if len(data) != length or data[:4] not in (b"AR2V", b"ARCH"):
            continue
        volumes = volume.Volumes(cutoff)
        try:
            _, detail = read(
                BytesIO(data),
                cutoff,
                velocity_data=False,
                reflectivity=lambda radar, info, volumes=volumes: volumes.collect(
                    site, radar, info
                ),
            )
        except (ValueError, OSError, IndexError, KeyError, struct.error, EOFError):
            continue
        if site not in volumes.sites:
            continue
        a, b = (datetime.fromisoformat(detail[k]) for k in ("start", "end"))
        if not cutoff - timedelta(minutes=20) <= a < b <= cutoff:
            raise ValueError("Out-of-window radar volume")
        if future and abs((a + (b - a) / 2 - when).total_seconds()) > 420:
            continue
        result = volumes.sites[site]
        result.meta.update(key=key, sha256=hashlib.sha256(data).hexdigest())
        return result
    return None


def echoes(scan: volume.SweepStack) -> np.ndarray:
    """Use the same height, signal averaging and clutter checks as the maps."""
    rows, cols, _, _, height = geometry()
    ids = scan.ids
    z = scan.z - height[ids]
    valid = (z > 0) & np.isfinite(scan.dbz)
    low = np.min(np.where(valid, z, np.inf), axis=0)
    peak = np.max(np.where(valid, scan.dbz, -np.inf), axis=0)
    zmax = np.where((valid.sum(0) >= 2) & (low <= 4500), peak, np.nan)
    km = at_km(scan, z, linear_z(scan.dbz))
    i = rows[ids] - rows[ids].min()
    j = cols[ids] - cols[ids].min()
    for field in (zmax, km):
        patch = np.zeros((i.max() + 1, j.max() + 1), np.float32)
        patch[i, j] = field >= 5
        nearby = uniform_filter(patch, 3, mode="constant")[i, j] >= 2.5 / 9
        field[~nearby & np.isfinite(field)] = volume.NO_ECHO
    return np.column_stack((zmax, km)).astype(np.float16)


def build(
    session: requests.Session, day: date, launch: int, lead: int, *,
    site: str | None = None, tiles: Path = radar_history.TILES, archive: Path = ARCHIVE,
) -> str:
    dest = archive / f"{day:%Y%m%d}.npz"
    if dest.is_file():
        return "cached"
    site = site or radar_history.chosen_site(day)
    base = tiles / f"{day:%Y%m%d}_{site}.npz"
    issue = datetime.combine(day, datetime.min.time(), UTC) + timedelta(hours=launch)
    valid = issue + timedelta(hours=lead)
    if not base.is_file():
        return "no base"
    with np.load(base) as z:
        clock = z["times"]
        pair = []
        for t in (issue - timedelta(minutes=20), issue):
            pos = np.flatnonzero(clock[:, 0] == int(t.timestamp()))
            if len(pos) != 1:
                return "no motion"
            if (
                not t.timestamp() - 900
                <= clock[pos[0], 1]
                <= clock[pos[0], 2]
                <= t.timestamp()
            ):
                raise ValueError("Later sweep in launch inputs")
            pair.append(int(pos[0]))
        coordinates = z["coords"]
        if not np.isfinite(coordinates).all():
            return "missing coordinates"
    initial = column(session, "K" + site, issue, False)
    if initial is None:
        return "no start"
    outcome = column(session, "K" + site, valid, True)
    if outcome is None:
        return "no target"
    if datetime.fromisoformat(outcome.meta["start"]) <= issue:
        raise ValueError("Unverified future target")
    if any(
        abs(initial.meta[k] - coordinates[i]) > 0.03
        for i, k in enumerate(("lon", "lat"))
    ):
        raise ValueError("Radar position differs between sweeps")
    target = np.full((len(initial.ids), 2), np.nan, np.float16)
    _, a, b = np.intersect1d(initial.ids, outcome.ids, return_indices=True)
    target[a] = echoes(outcome)[b]
    allowed = (initial.distance >= 15000) & (initial.distance <= RADIUS)
    target[~allowed] = np.nan
    if np.isfinite(target[:, 0]).sum() < 500:
        return "insufficient coverage"
    rows, cols, lon, lat, _ = geometry()
    ids = initial.ids
    meta = {
        "site": site,
        "issue": issue.isoformat(),
        "lead": lead,
        "pair": pair,
        "base": hashlib.sha256(base.read_bytes()).hexdigest(),
        "initial": initial.meta,
        "outcome": outcome.meta,
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(meta, allow_nan=False),
            row=rows[ids].astype("i2"),
            col=cols[ids].astype("i2"),
            lon=lon[ids].astype("f"),
            lat=lat[ids].astype("f"),
            initial=echoes(initial),
            target=target,
        )
    dest.with_suffix(".part").replace(dest)
    return "saved"


def run(start: int, stop: int, stride: int) -> None:
    if not EXTENDED or start < 0 or stop <= start or stride < 1:
        raise ValueError(
            "Expected extended national geometry and a valid date selection"
        )
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    jobs = design()
    failed = 0
    with requests.Session() as session:
        retry = Retry(
            total=3, backoff_factor=1.4, status_forcelist=[429, 500, 502, 503, 504]
        )
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for i in range(start, min(stop, len(jobs)), stride):
            day, launch, lead = jobs[i]
            try:
                result = build(session, day, launch, lead)
                failed = 0
            except (requests.RequestException, ElementTree.ParseError) as exc:
                result = type(exc).__name__
                failed += 1
                if failed >= 5:
                    raise
            LOG.info("%d/%d %s +%02dh %s", i + 1, len(jobs), day, lead, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=3000)
    parser.add_argument("--stride", type=int, default=1)
    run(**vars(parser.parse_args()))
