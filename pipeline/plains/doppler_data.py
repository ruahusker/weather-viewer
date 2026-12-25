"""NEXRAD radial velocity observations for the independent wind experiment.

Read the folded Level II VEL moment from completed radar scans. No Level III
wind product, external environmental wind or other de-aliasing input is used.
Aggregate on the velocity circle before fitting winds so values just across
the Nyquist boundary do not average to calm.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as np
import requests

from .archive import AGENT, ROOT
from .coverage import NATIONAL

LOG = logging.getLogger(__name__)
BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com"
STORE = ROOT / "doppler" / "v1"
PAIRS = {
    "KOAX": "KOAX",
    "KDVN": "KDVN",
    "KDDC": "KDDC",
    "KSGF": "KSGF",
    "KTWX": "KTOP",
    "KLNX": "KLBF",
}
if NATIONAL:
    # Nearest locally ingested radar within 100 km of each in-domain
    # sounding site. Freeze the list on both hosts before sampling volumes.
    PAIRS = dict(
        item.split("/")
        for item in [
            "KOAX/KOAX",
            "KTWX/KTOP",
            "KDDC/KDDC",
            "KSGF/KSGF",
            "KDVN/KDVN",
            "KABR/KABR",
            "KUDX/KUNR",
            "KTLX/KOUN",
            "KILX/KILX",
            "KAMA/KAMA",
            "KFWS/KFWD",
            "KGGW/KGGW",
            "KGJX/KGJT",
            "KABX/KABQ",
            "KBIS/KBIS",
            "KLZK/KLZK",
            "KSHV/KSHV",
            "KMAF/KMAF",
            "KTFX/KTFX",
            "KCBX/KBOI",
            "KOTX/KOTX",
            "KESX/KVEF",
            "KRGX/KREV",
            "KDGX/KJAN",
            "KLCH/KLCH",
            "KDTX/KDTX",
            "KAPX/KAPX",
            "KILN/KILN",
            "KYUX/K1Y7",
            "KENX/KALB",
            "KBMX/KBMX",
            "KFFC/KFFC",
            "KLWX/KIAD",
            "KJAX/KJAX",
            "KAMX/KMFL",
            "KMAX/KMFR",
            "KMHX/KMHX",
            "KNKX/KNKX",
            "KOKX/KOKX",
            "KPBZ/KPIT",
            "KIWA/KPSR",
            "KFCX/KRNK",
            "KTBW/KTBW",
            "KTLH/KTLH",
            "KEMX/KTUS",
            "KMLB/KXMR",
            "KLNX/KLBF",
            "KFSX/KFGZ",
            "KLGX/KUIL",
            "KCLX/KCHS",
            "KHDC/KLIX",
            "KMUX/KOAK",
            "KRTX/KSLE",
            "KDOX/KWAL",
        ]
    )
LEADS = (1, 2, 3, 4, 6)
SECTORS = 72
BINS = 22
STEP = 2000.0
R0 = 4000.0
OBS = np.dtype([("az", "f4"), ("velocity", "f4"), ("spread", "f4"), ("count", "u2")])
RING = np.dtype(
    [
        ("nyquist", "f4"),
        ("elevation", "f4"),
        ("range", "f4"),
        ("height", "f4"),
        ("obs", OBS, (SECTORS,)),
    ]
)


def summarize(
    velocity: np.ndarray,
    azimuth: np.ndarray,
    ranges: np.ndarray,
    elevation: float,
    nyquist: float,
) -> np.ndarray:
    """Pool gates in two-kilometer annuli and five-degree sectors."""
    result = np.zeros(BINS, RING)
    if velocity.shape != (len(azimuth), len(ranges)) or not 8 <= nyquist <= 55:
        raise ValueError("Unsupported Level II velocity geometry")
    result["nyquist"] = nyquist
    result["elevation"] = elevation
    r = R0 + (np.arange(BINS) + 0.5) * STEP
    result["range"] = r
    # Beam height above the antenna with 4/3 Earth refraction.
    radius = 6371000.0 * 4 / 3
    result["height"] = (
        np.sqrt(radius**2 + r**2 + 2 * radius * r * np.sin(np.deg2rad(elevation)))
        - radius
    )
    ibin = ((ranges - R0) // STEP).astype(int)
    ray, gate = np.where(
        np.isfinite(velocity)
        & (ibin >= 0)
        & (ibin < BINS)
        & (np.abs(velocity) <= nyquist + 0.55)
    )
    az = azimuth[ray] % 360
    sector = np.minimum((az * (SECTORS / 360)).astype(int), SECTORS - 1)
    index = ibin[gate] * SECTORS + sector

    def accumulate(values: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(index, weights=values, minlength=SECTORS * BINS).reshape(
            BINS, SECTORS
        )

    counts = accumulate()
    phase = velocity[ray, gate].astype(np.float64) * (np.pi / nyquist)
    u = accumulate(np.cos(phase))
    v = accumulate(np.sin(phase))
    rho = np.clip(np.hypot(u, v) / np.maximum(1, counts), 0.0001, 1)
    result["obs"]["velocity"] = np.arctan2(v, u) * (nyquist / np.pi)
    result["obs"]["count"] = counts
    result["obs"]["spread"] = np.sqrt(-2 * np.log(rho)) * (nyquist / np.pi)
    result["obs"]["az"] = accumulate(az) / np.maximum(1, counts)
    return result[(result["height"] < 4200) & (counts.sum(1) > 100)]


def read(
    source: Path | BytesIO,
    cutoff: datetime,
    *,
    reflectivity: Callable[[Any, dict], None] | None = None,
    velocity_data: bool = True,
) -> tuple[np.ndarray, dict]:
    """Accept a complete volume strictly within the final 20 minutes."""
    os.environ.setdefault("PYART_QUIET", "1")
    from pyart.io.nexrad_level2 import NEXRADLevel2File

    radar = NEXRADLevel2File(str(source) if isinstance(source, Path) else source)
    try:
        start, times = radar.get_times()
        start = start.replace(tzinfo=UTC)
        end = start + timedelta(seconds=float(np.max(times)))
        if end > cutoff or start < cutoff - timedelta(minutes=20) or start >= end:
            raise ValueError("Volume outside observation window")
        lat, lon, z = radar.location()
        result = []
        for i, m in enumerate(radar.scan_info() if velocity_data else ()):
            if "VEL" not in m["moments"]:
                continue
            elevation = radar.get_elevation_angles([i])
            vn = radar.get_nyquist_vel([i])
            if not (
                0.1 <= elevation.mean() <= 15
                and np.ptp(elevation) < 0.4
                and np.ptp(vn) < 0.1
                and 8 <= vn.mean() <= 55
            ):
                continue
            az = radar.get_azimuth_angles([i])
            if len(az) < 340:
                continue
            ranges = radar.get_range(i, "VEL")
            n = np.searchsorted(ranges, R0 + BINS * STEP)
            velocity = radar.get_data("VEL", len(ranges), [i])[:, :n].filled(np.nan)
            result.append(
                summarize(
                    velocity, az, ranges[:n], float(elevation.mean()), float(vn.mean())
                )
            )
        meta = {
            "start": start.isoformat(),
            "end": end.isoformat(),
            "lat": float(lat),
            "lon": float(lon),
            "z": float(z),
        }
        if reflectivity is not None:
            reflectivity(radar, {**meta, "file": source.name} if isinstance(source, Path) else meta)
        return (np.concatenate(result) if result else np.empty(0, RING)), meta
    finally:
        radar.close()


def sample(year: int) -> list[tuple[str, datetime, int]]:
    """Choose sites and times before seeing either the radar or balloon values."""
    rng = np.random.default_rng(12043 + year)
    cases = []
    for day in range(3, 351 if NATIONAL else 353, 2):
        sampled = (
            rng.choice(list(PAIRS), 8, replace=False).tolist() if NATIONAL else PAIRS
        )
        for site in sampled:
            valid = datetime(year, 1, 1, tzinfo=UTC) + timedelta(
                days=day, hours=12 * int(rng.integers(2))
            )
            lead = int(rng.choice(LEADS))
            cases.append((site, valid - timedelta(hours=lead), lead))
    rng.shuffle(cases)
    return cases


def destination(site: str, cutoff: datetime) -> Path:
    return STORE / f"{cutoff:%Y}" / f"{site}_{cutoff:%Y%m%d%H}.npz"


def fetch(session: requests.Session, site: str, cutoff: datetime) -> str:
    """Select a scan like the local cache, allowing for the volume duration."""
    import json

    dest = destination(site, cutoff)
    if dest.exists():
        return "cached"
    dest.parent.mkdir(exist_ok=True, parents=True)
    stamp = cutoff - timedelta(hours=1)
    prefix = f"{stamp:%Y/%m/%d}/{site}/{site}{stamp:%Y%m%d_%H}"
    q = session.get(
        BUCKET + "/", params={"list-type": "2", "prefix": prefix}, timeout=(8, 30)
    )
    q.raise_for_status()
    keys = []
    for row in ET.fromstring(q.content).findall("{*}Contents"):
        key = row.findtext("{*}Key", "")
        if (
            not key.startswith(prefix)
            or not key.endswith("_V06")
            or len(key) != len(prefix) + 8
        ):
            continue
        age = (
            cutoff
            - datetime.strptime(key.split("/")[-1][4:19], "%Y%m%d_%H%M%S").replace(
                tzinfo=UTC
            )
        ).total_seconds()
        if 450 <= age <= 1200:
            keys.append(key)
    for key in sorted(keys, reverse=True):
        src = session.get(BUCKET + "/" + key, timeout=(10, 80))
        src.raise_for_status()
        try:
            rings, info = read(BytesIO(src.content), cutoff)
        except (ValueError, IndexError, OSError) as e:
            LOG.debug("%s %s", key, e)
            continue
        info["key"] = key
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, rings=rings, metadata=json.dumps(info))
        dest.with_suffix(".tmp").replace(dest)
        return f"{len(rings)} rings from {key} ({len(src.content) / 1e6:.1f} MB)"
    return "no complete volume"


def run(year: int, limit: int | None = None) -> None:
    cases = sample(year)[:limit]
    with requests.Session() as session:
        session.headers.update(AGENT)
        for i, (site, t, h) in enumerate(cases):
            if destination(site, t).exists():
                continue
            for attempt in range(3):
                try:
                    status = fetch(session, site, t)
                    break
                except (requests.RequestException, ET.ParseError) as e:
                    status = str(e)
                    time.sleep(5 * (attempt + 1))
            LOG.info("%d/%d %s %s +%dh %s", i + 1, len(cases), site, t, h, status)
            time.sleep(0.75)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("year", type=int, choices=(2025, 2026))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    run(args.year, args.limit)
