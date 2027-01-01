"""Private r37 issue-causal microwave fetcher. Reuses r36c's SDR decoder and gridding."""

from __future__ import annotations

import json
import logging
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree.ElementTree import ParseError

import numpy as np

from pipeline.atms import FOLDER, Source, decode, file_string, in_region, listing, parse

from .atms_v2_live import (
    _H5_LOCK,
    AGE_STEP,
    SATELLITES,
    _fetch_safe,
    _prune_cache,
    grid_atms_granules,
)

LOG = logging.getLogger(__name__)
READ_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    RuntimeError,
    ParseError,
)


def live_inventory(
    cache: Path, satellite: str, day: datetime, group: str, issue: datetime
) -> list[Source]:
    """Refresh rolling inventories once per issue, including the day before midnight.

    An archive inventory can be immutable. A listing made before this issue
    can miss newly delivered files even when its modification time is recent.
    """
    path = cache / f"{satellite}-{group}-{day:%Y%m%d}.json"
    if path.is_file() and path.stat().st_mtime >= issue.timestamp():
        try:
            return [parse(satellite, r) for r in json.loads(path.read_bytes())]
        except (ValueError, KeyError, TypeError):
            LOG.warning("Refreshing invalid ATMS inventory %s", path.name)
    records = listing(satellite, day.strftime(group + "/%Y/%m/%d/"))
    parsed = [parse(satellite, r) for r in records]
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
        tmp.write(json.dumps(records).encode())
    Path(tmp.name).replace(path)
    return parsed


def _read_pair(
    cache: Path, pair: tuple[Source, Source, dict[str, Source]], deadline: float
) -> tuple[str, tuple[datetime, datetime, np.ndarray]] | None:
    """Decode only the sensor's own causal geolocation, preserving instrument QC."""
    import h5py

    geo, sensor, geos = pair
    if time.monotonic() >= deadline:
        return None
    try:
        path = _fetch_safe(cache, geo)
        with _H5_LOCK, h5py.File(path, "r") as f:
            g = f["All_Data/ATMS-SDR-GEO_All"]
            if not in_region(g["Latitude"][...], g["Longitude"][...]).any():
                return None
        if time.monotonic() >= deadline:
            return None
        sdr = _fetch_safe(cache, sensor)
        with _H5_LOCK, h5py.File(sdr, "r") as f:
            ref = geos.get(file_string(f, "N_GEO_Ref"))
        if ref is None or ref.identity != sensor.identity:
            return None
        exact = _fetch_safe(cache, ref)
        with _H5_LOCK:
            pts = decode(sdr, exact, sensor)
        if len(pts):
            return sensor.satellite, (
                sensor.start,
                max(sensor.available, ref.available),
                pts,
            )
    except READ_ERRORS as exc:
        LOG.debug("Live ATMS granule skip %s: %s", geo.identity, exc)
    return None


def fetch_live_atms_u8(
    cycle_dt: datetime,
    *,
    cache_dir: Path,
    lookback_h: float = 8.0,
    timeout_s: float = 25.0,
) -> tuple[np.ndarray | None, dict]:
    """Fetch strictly causal NOAA-20/21 ATMS Ch 18-22 mosaic (`<= cycle_dt`) for `NeuralAtmos-v3`."""
    t0 = time.monotonic()
    deadline = t0 + max(5.0, float(timeout_s))
    if cycle_dt.tzinfo is None:
        cycle_dt = cycle_dt.replace(tzinfo=UTC)
    else:
        cycle_dt = cycle_dt.astimezone(UTC)

    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    _prune_cache(cdir)

    win_start = cycle_dt - timedelta(hours=float(lookback_h))
    days = sorted({win_start.date(), cycle_dt.date()})
    granules: list[tuple[datetime, datetime, np.ndarray]] = []

    try:
        pairs = []
        failures = 0
        for sat in SATELLITES:
            readings: dict[str, Source] = {}
            geos: dict[str, Source] = {}
            for day in days:
                for group in FOLDER.values():
                    if time.monotonic() >= deadline:
                        break
                    try:
                        rows = live_inventory(
                            cdir,
                            sat,
                            datetime.combine(day, datetime.min.time(), UTC),
                            group,
                            cycle_dt,
                        )
                    except READ_ERRORS as exc:
                        failures += 1
                        LOG.warning(
                            "ATMS inventory %s %s %s failed: %s", sat, day, group, exc
                        )
                        continue
                    for item in rows:
                        if not (
                            win_start <= item.start < cycle_dt
                            and item.available <= cycle_dt
                        ):
                            continue
                        if group == "ATMS-SDR-GEO":
                            geos[Path(item.path).name] = item
                        elif (
                            item.identity not in readings
                            or item.available > readings[item.identity].available
                        ):
                            readings[item.identity] = item
            for key, geo in {g.identity: g for g in geos.values()}.items():
                if key in readings:
                    pairs.append((geo, readings[key], geos))
        # Interleave satellites so the first platform cannot exhaust the budget.
        pairs.sort(key=lambda pair: pair[0].start, reverse=True)
        hits = dict.fromkeys(SATELLITES, 0)
        with ThreadPoolExecutor(max_workers=6) as pool:
            for first in range(0, len(pairs), 24):
                if time.monotonic() >= deadline:
                    break
                for result in pool.map(
                    lambda pair: _read_pair(cdir, pair, deadline),
                    pairs[first : first + 24],
                ):
                    if result is not None:
                        satellite, granule = result
                        hits[satellite] += 1
                        granules.append(granule)
        used_sats = [f"{sat}:{n}" for sat, n in hits.items() if n]
        audit = {
            "eligible_pairs": len(pairs),
            "inventory_failures": failures,
            "timed_out": time.monotonic() >= deadline,
        }
        if not granules:
            return None, {
                "live": False,
                **audit,
                "reason": "timeout"
                if audit["timed_out"]
                else ("inventory_error" if failures else "no_causal_overpass"),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }

        arr = grid_atms_granules(cycle_dt, granules, lookback_h=float(lookback_h))
        cov_pct = float((arr[5] != 0).mean() * 100.0)
        if cov_pct <= 0.0:
            return None, {
                "live": False,
                "reason": "zero_domain_coverage",
                "granules": len(granules),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
        ages = arr[5][arr[5] != 0].astype(np.float32) * AGE_STEP
        return arr, {
            "live": True,
            "source": "noaa_atms_183ghz",
            "granules": len(granules),
            "satellites": used_sats,
            "cov_pct": round(cov_pct, 2),
            "min_age_h": round(float(ages.min()), 2),
            "elapsed_s": round(time.monotonic() - t0, 2),
            **audit,
        }
    except READ_ERRORS as exc:
        LOG.warning("Live ATMS unavailable: %s", exc)
        return None, {
            "live": False,
            "error": str(exc),
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
