"""Canadian Met Service observed upper-air BUFR bulletins for upstream coverage."""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime

import numpy as np
import requests

from .archive import AGENT
from .observations import LEVELS, UPPER, upper_values

LOG = logging.getLogger(__name__)
BASE = "https://dd.weather.gc.ca/today/bulletins/alphanumeric"
# IEM's identifier for Pickle Lake differs from the current message header.
LOCATORS = {"CWSE": "CWSE", "CWVK": "CWVK", "CWPL": "CYPL", "CYYQ": "CYYQ", "CYSM": "CYSM", "CYQD": "CYQD"}


def decode(payload: bytes, site: dict, nominal: datetime) -> np.ndarray:
    """Read only observations at standard levels in a WMO 3-09-057 sounding."""
    import eccodes as ec

    data = payload[payload.index(b"BUFR") :]
    size = int.from_bytes(data[4:7], "big")
    if size > len(data) or data[size - 4 : size] != b"7777":
        raise ValueError("Incomplete BUFR message")
    h = ec.codes_new_from_message(data[:size])
    try:
        ec.codes_set(h, "unpack", 1)

        def values(key: str) -> np.ndarray:
            return ec.codes_get_array(h, key).astype(np.float64)

        when = f"{int(ec.codes_get(h, 'typicalDate')):08d}{int(ec.codes_get(h, 'typicalTime')):06d}"
        wmo = int(values("blockNumber")[0]) * 1000 + int(values("stationNumber")[0])
        if (
            when != nominal.strftime("%Y%m%d%H%M%S")
            or int(site["igra"][-5:]) != wmo
            or not np.array_equal(values("unexpandedDescriptors"), [309057])
            or ec.codes_get(h, "numberOfSubsets") != 1
            or abs(values("latitude")[0] - site["lat"]) > 0.25
            or abs(values("longitude")[0] - site["lon"]) > 0.25
        ):
            raise ValueError(f"Unexpected station, cycle or template: {wmo}, {when}")
        n = int(values("extendedDelayedDescriptorReplicationFactor")[0])
        # The wind-shear section can append pressure values after the profile.
        p = values("pressure")[:n]
        fields = np.stack(
            [
                values(k)
                for k in (
                    "airTemperature",
                    "dewpointTemperature",
                    "windDirection",
                    "windSpeed",
                    "nonCoordinateGeopotentialHeight",
                )
            ]
        )
        if p.shape != (n,) or fields.shape != (5, n):
            raise ValueError("Misaligned rawinsonde levels")
        fields[np.abs(fields) > 1e6] = np.nan
        fields[:2] -= 273.15
        fields[3] /= 0.514444444
        result = np.full((len(LEVELS), len(UPPER)), np.nan, np.float32)
        for j, level in enumerate(LEVELS):
            # Consecutive high-frequency samples can share a rounded pressure.
            matches = np.flatnonzero((p == level * 100) & np.isfinite(fields[0]))
            if matches.size:
                result[j] = upper_values(*fields[:, matches[0]])
        return result
    finally:
        ec.codes_release(h)


def supplement(session: requests.Session, sites: list[dict], nominal: datetime, data: np.ndarray) -> int:
    """Add available Canadian launches. Missing bulletins remain missing."""
    import eccodes as ec

    added = 0
    for j, site in enumerate(sites):
        key = LOCATORS.get(site["id"])
        if key is None or np.isfinite(data[j, LEVELS.index(500), 0]):
            continue
        for lag, code in ((1, "S"), (0, "K")):
            directory = f"{BASE}/{nominal:%Y%m%d}/IU/{key}/{nominal.hour + lag:02d}/"
            try:
                index = session.get(directory, headers=AGENT, timeout=(4, 8))
                if index.status_code == 404:
                    continue
                index.raise_for_status()
                files = re.findall(
                    r'href="(IU'
                    + code
                    + r"B\d\d_"
                    + key
                    + "_"
                    + nominal.strftime("%d%H%M")
                    + r'_[A-Z_]*_\d+)"',
                    index.text,
                )
                if not files:
                    continue
                chosen = max(files, key=lambda name: ("_CC" in name, name))
                raw = session.get(directory + chosen, headers=AGENT, timeout=(4, 8))
                raw.raise_for_status()
                profile = decode(raw.content, site, nominal)
                if np.isfinite(profile[LEVELS.index(500), 0]):
                    data[j] = profile
                    added += 1
                    break
            except (ec.CodesInternalError, requests.RequestException, ValueError, IndexError) as exc:
                LOG.warning("Canadian sonde %s %s: %.150s", key, nominal, exc)
                if isinstance(exc, requests.Timeout):
                    return added
        time.sleep(0.2)
    return added
