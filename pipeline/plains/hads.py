"""Rural GOES-transmitted air observations from the IEM HADS/SHEF archive.

Read TA (air temperature in degrees F) and XR (relative humidity in percent).
Require instantaneous I, observed R, GOES source G, no extrema or forecast.
Discard the rest of the bulk reply without using it. All timestamps are UTC.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .archive import AGENT, BASE, ROOT
from .observations import hour, instant

REGISTRY = Path(__file__).with_name("hads_sites.json")
STATIONS = json.loads(REGISTRY.read_text())
ORDER = hashlib.sha256(REGISTRY.read_bytes()).hexdigest()
INDEX = {item["id"]: i for i, item in enumerate(STATIONS)}
FOLDER = ROOT / "hads"
LOG = logging.getLogger(__name__)
MIN_AGE, MAX_AGE = 15, 75
COLUMNS = ("station", "utc_valid", "TAIRGZ", "TAIRGZZ", "XRIRGZ", "XRIRGZZ")


def fetch(session: requests.Session, first: int, last: int, live: bool = False) -> bytes:
    """One request for all selected instruments with a safety margin for telemetry latency."""
    start = instant(first) - timedelta(minutes=MAX_AGE)
    end = instant(last - 1) - timedelta(minutes=MIN_AGE) + timedelta(seconds=60)
    params = {
        "stations": ",".join(INDEX),
        "sts": start.strftime("%Y-%m-%dT%H:%MZ"),
        "ets": end.strftime("%Y-%m-%dT%H:%MZ"),
        "what": "txt",
    }
    with session.get(
        BASE + "/cgi-bin/request/hads.py", params=params, headers=AGENT, timeout=(6, 24 if live else 90)
    ) as response:
        response.raise_for_status()
        if not response.content.startswith(b"station,utc_valid,") or len(response.content) > 128 * 2**20:
            raise ValueError("Unexpected HADS reply")
        return response.content


def dewpoint(t: np.ndarray, humid: np.ndarray) -> np.ndarray:
    """Invert the same saturation-vapor relation as the humidity maps."""
    c = (t - 32) / 1.8
    q = np.where((humid >= 2) & (humid <= 100), humid, np.nan)
    x = np.log(q * 0.01) + 17.625 * c / (243.04 + c)
    d = 32 + 1.8 * (243.04 * x / (17.625 - x))
    return np.where((d >= -100) & (d <= 93), np.minimum(t, d), np.nan)


def decode(raw: bytes, first: int, end: int) -> np.ndarray:
    frame = pd.read_csv(BytesIO(raw), usecols=lambda k: k in COLUMNS, dtype={"station": str})
    if not ({"TAIRGZ", "TAIRGZZ"} & set(frame.columns)):
        raise ValueError("Missing instantaneous air temperature")

    def values(kind: str) -> np.ndarray:
        data = []
        for suffix in ("IRGZ", "IRGZZ"):
            if kind + suffix in frame:
                data.append(pd.to_numeric(frame[kind + suffix], errors="coerce").to_numpy(dtype=np.float32))
        if not data:
            return np.full(len(frame), np.nan, np.float32)
        if len(data) == 1:
            return data[0]
        a, b = data
        conflict = np.isfinite(a) & np.isfinite(b) & (a != b)
        return np.where(conflict, np.nan, np.fmax(a, b))

    temperature = values("TA")
    frame["t"] = np.where((temperature >= -70) & (temperature <= 130), temperature, np.nan)
    frame["td"] = dewpoint(frame["t"].to_numpy(), values("XR"))
    frame["id"] = frame.station.map(INDEX)
    stamps = pd.to_datetime(frame.utc_valid, format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce")
    frame = frame.loc[stamps.notna()].copy()
    seconds = stamps.dropna().to_numpy(dtype="datetime64[s]").astype(np.int64)
    t = (seconds + 60 * MIN_AGE + 3599) // 3600
    frame["age"] = (t * 3600 - seconds) / 60
    frame["slot"] = t - first
    frame = frame.loc[
        frame.t.notna() & frame.id.notna() & (t >= first) & (t < end) & frame.age.between(MIN_AGE, MAX_AGE)
    ]
    frame = frame.drop_duplicates(["slot", "id", "age"], keep=False).sort_values("age", kind="stable")
    frame = frame.drop_duplicates(["slot", "id"], keep="first")
    result = np.full((end - first, len(STATIONS), 3), np.nan, np.float32)
    result[frame.slot.to_numpy(int), frame.id.to_numpy(int)] = frame[["t", "td", "age"]].to_numpy(
        np.float32
    )
    return result


def collect(first: int, end: int) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        t = first
        while t < end:
            date = instant(t)
            stop = min(end, hour((date + timedelta(days=32)).replace(day=1)))
            path = FOLDER / (date.strftime("%Y%m") + ".npz")
            if not path.is_file():
                for attempt in range(4):
                    try:
                        started = time.monotonic()
                        body = fetch(session, t, stop)
                        data = decode(body, t, stop)
                        if np.isfinite(data[..., 0]).sum() < 100:
                            raise ValueError("Sparse or empty HADS block")
                        break
                    except (requests.RequestException, ValueError) as exc:
                        if attempt == 3 or (
                            isinstance(exc, requests.HTTPError)
                            and exc.response is not None
                            and exc.response.status_code in (403, 404)
                        ):
                            raise
                        LOG.warning("HADS %s: %.140s", date, exc)
                        time.sleep(60 * (attempt + 1))
                tmp = path.with_suffix(".part")
                with tmp.open("wb") as out:
                    np.savez_compressed(out, sites=np.array(list(INDEX)), data=data, first=t, stop=stop)
                tmp.replace(path)
                LOG.info(
                    "%s %.1f MB %s",
                    date,
                    len(body) / 1e6,
                    np.isfinite(data[:, :, :2]).sum(1).mean(0).round(1),
                )
                time.sleep(max(3, 20 - (time.monotonic() - started)))
            t = stop


def history(first: int, last: int) -> np.ndarray:
    """Read only earlier raw observations. Fail closed on changed station order or gaps in the archive."""
    result = np.full((last - first, len(STATIONS), 3), np.nan, np.float32)
    covered = np.zeros(last - first, bool)
    for path in sorted(FOLDER.glob("??????.npz")):
        with np.load(path, allow_pickle=False) as src:
            start, stop = int(src["first"]), int(src["stop"])
            lo, hi = max(first, start), min(last, stop)
            if lo >= hi:
                continue
            target = slice(lo - first, hi - first)
            if src["sites"].tolist() != list(INDEX) or covered[target].any():
                raise ValueError("Unexpected HADS metadata")
            data = src["data"]
            if data.shape != (stop - start, len(INDEX), 3) or np.isinf(data).any():
                raise ValueError("Corrupt HADS archive")
            result[target] = data[lo - start : hi - start]
            covered[target] = True
    if not covered.all():
        raise ValueError("Incomplete HADS coverage")
    return result


def current(valid: int) -> np.ndarray:
    """A telemetry outage must not prevent forecasting from the other networks."""
    try:
        with requests.Session() as session:
            return decode(fetch(session, valid, valid + 1, True), valid, valid + 1)[0]
    except (ValueError, KeyError, requests.RequestException) as exc:
        LOG.warning("HADS observations unavailable: %.140s", exc)
        return np.full((len(INDEX), 3), np.nan, np.float32)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    collect(hour(datetime(2020, 4, 1, tzinfo=UTC)), hour(datetime(2026, 12, 20, tzinfo=UTC)))
