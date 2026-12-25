"""Supplement missing routine station reports directly from NOAA AWC METAR."""

from __future__ import annotations

import csv
import io
import logging
import math
import time
from datetime import UTC, datetime

import numpy as np
import requests

from .archive import AGENT, FIELDS
from .observations import SURFACE, surface_rows

LOG = logging.getLogger(__name__)
URL = "https://aviationweather.gov/api/data/metar"


def icao(site: dict) -> str:
    key = site["id"]
    return "K" + key if site["country"] == "US" and len(key) == 3 else key


def decode(reports: list[dict], sites: list[dict], now: int) -> np.ndarray:
    """Reconcile station locations and measurement times, then use common QC."""
    expected = {icao(site): site for site in sites}
    rows = io.StringIO()
    table = csv.DictWriter(rows, fieldnames=["station", "valid", *FIELDS])
    table.writeheader()

    def fahrenheit(celsius: float | None) -> float | None:
        return None if celsius is None else float(celsius) * 1.8 + 32

    for ob in reports:
        station = expected.get(ob.get("icaoId"))
        if station is None or ob.get("metarType") != "METAR":
            continue
        try:
            stamp = int(ob["obsTime"])
            if not (now - 1) * 3600 < stamp <= now * 3600 or stamp % 60:
                continue
            distance = math.hypot(
                (float(ob["lat"]) - station["lat"]) * 111.2, (float(ob["lon"]) - station["lon"]) * 85.0
            )
            if not math.isfinite(distance) or distance > 12:
                continue
            raw = ob.get("rawOb") or ""
            if ob["icaoId"] not in raw.split() or "TAF" in raw.split():
                continue
            row = {
                "station": station["id"],
                "valid": datetime.fromtimestamp(stamp, UTC).strftime("%Y-%m-%d %H:%M"),
                "tmpf": fahrenheit(ob.get("temp")),
                "dwpf": fahrenheit(ob.get("dewp")),
                "sknt": ob.get("wspd"),
                "drct": ob.get("wdir"),
                "gust": ob.get("wgst"),
                "alti": float(ob["altim"]) / 33.8638867 if ob.get("altim") else None,
                "mslp": ob.get("slp"),
                "vsby": str(ob.get("visib", "")).rstrip("+"),
                "wxcodes": ob.get("wxString"),
            }
            for i, cloud in enumerate((ob.get("clouds") or [])[:3], 1):
                row[f"skyc{i}"] = cloud.get("cover")
                row[f"skyl{i}"] = cloud.get("base")
            if "skyc1" not in row and ob.get("cover") in ("CLR", "SKC", "NSC", "CAVOK"):
                row["skyc1"] = ob["cover"]
            # Leave gauge precipitation missing. Only the archived ASOS
            # hourly gauge column is eligible as a quantitative rain target.
            table.writerow(row)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    result = np.full((len(sites), len(SURFACE)), np.nan, np.float32)
    hours, index, values = surface_rows(io.BytesIO(rows.getvalue().encode()), sites)
    if np.any(hours != now):
        raise ValueError("Unexpected measurement time in AWC data")
    result[index] = values
    return result


def supplement(session: requests.Session, now: int, sites: list[dict], existing: np.ndarray) -> np.ndarray:
    missing = np.flatnonzero(~np.isfinite(existing[:, :2]).all(-1))
    updated = np.full_like(existing, np.nan)
    for start in range(0, len(missing), 120):
        if start:
            time.sleep(6)
        idx = missing[start : start + 120]
        ids = ",".join(icao(sites[i]) for i in idx)
        with session.get(
            URL, params={"ids": ids, "format": "json", "hours": 2}, timeout=(8, 25), headers=AGENT
        ) as response:
            response.raise_for_status()
            if response.status_code == 204:
                continue
            reports = response.json()
            if not isinstance(reports, list):
                raise TypeError("Invalid METAR response")
            decoded = decode(reports, sites, now)
        valid = np.isfinite(decoded[idx, :2]).all(-1)
        updated[idx[valid]] = decoded[idx[valid]]
    return updated
