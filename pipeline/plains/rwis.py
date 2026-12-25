"""Road Weather Information System air sensors from the IEM observation archive.

Only air temperature and dew point are requested. Keep the final report
4–30 minutes before each UTC hour. The four-minute guard also excludes
reports stamped just past an initialization in real-time CSV responses.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import time
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .archive import AGENT, BASE, ROOT
from .observations import hour, instant

LOG = logging.getLogger(__name__)
INVENTORY = Path(__file__).with_name("rwis_sites.json")
REGISTRY = json.loads(INVENTORY.read_text())
STATIONS = [dict(site, state=state) for state, sites in REGISTRY.items() for site in sites]
ORDER = hashlib.sha256(INVENTORY.read_bytes()).hexdigest()
OFFSETS = {(p["state"], p["id"]): i for i, p in enumerate(STATIONS)}
CACHE = ROOT / "rwis"
COLUMNS = ("station", "obtime", "tmpf", "dwpf")
EMPTY = b"Sorry, no results found for query!"


def fetch(
    session: requests.Session, state: str, start: datetime, end: datetime, live: bool = False
) -> bytes:
    params = {
        "network": state + "_RWIS",
        "stations": "_ALL",
        "tz": "UTC",
        "what": "txt",
        "src": "atmos",
        "sts": start.strftime("%Y-%m-%dT%H:%M"),
        "ets": end.strftime("%Y-%m-%dT%H:%M"),
        "vars": "tmpf,dwpf",
    }
    with session.get(
        BASE + "/cgi-bin/request/rwis.py", params=params, headers=AGENT, timeout=(6, 15 if live else 150)
    ) as r:
        r.raise_for_status()
        if not r.content.startswith(b"station,obtime,tmpf,dwpf") and r.content.strip() != EMPTY:
            raise ValueError("Unexpected RWIS response")
        return r.content


def decode(body: bytes, state: str, first: int, last: int, out: np.ndarray) -> None:
    """Populate [first,last) on the common catalog, keeping missing observations unknown."""
    if body.strip() == EMPTY:
        return
    frame = pd.read_csv(BytesIO(body), na_values=["M"], keep_default_na=False, dtype={"station": str})
    if tuple(frame.columns) != COLUMNS:
        raise ValueError("Unexpected RWIS fields")
    dt = pd.to_datetime(frame["obtime"], format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce")
    frame = frame.loc[dt.notna()].copy()
    stamp = dt.dropna().to_numpy(dtype="datetime64[s]").astype(np.int64)
    valid = (stamp + 4 * 60 + 3599) // 3600
    frame["age"] = valid * 3600 - stamp
    frame["slot"] = valid - first
    frame["site"] = frame["station"].map({p["id"]: OFFSETS[state, p["id"]] for p in REGISTRY[state]})
    frame = frame[
        frame["site"].notna() & (valid >= first) & (valid < last) & frame["age"].between(240, 1800)
    ]
    if not len(frame):
        return
    frame = frame.sort_values("age", kind="stable").drop_duplicates(["slot", "site"], keep="first")
    values = frame[["tmpf", "dwpf"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
    t, d = values.T
    t = np.where((t >= -75) & (t <= 130), t, np.nan)
    d = np.where((d >= -100) & (d <= 93) & (d <= t + 1.5), np.minimum(d, t), np.nan)
    out[frame.slot.to_numpy(dtype=int), frame.site.to_numpy(dtype=int)] = np.column_stack(
        (t, d, frame.age / 60)
    )


def periods(start: date, end: date) -> list[tuple[datetime, datetime]]:
    current = datetime(start.year, start.month, 1, tzinfo=UTC)
    stop = datetime(end.year, end.month, end.day, tzinfo=UTC)
    result = []
    while current < stop:
        following = min((current + timedelta(days=32)).replace(day=1), stop)
        result.append((current, following))
        current = following
    return result


def archive(start: date, end: date) -> None:
    if end > datetime.now(UTC).date():
        raise ValueError("The requested observation archive is incomplete")
    CACHE.mkdir(exist_ok=True, parents=True)
    ranges = periods(start, end)
    np.random.default_rng(3085).shuffle(ranges)
    with requests.Session() as session:
        last_fetch = 0
        for a, b in ranges:
            path = CACHE / f"rwis-{a:%Y%m}-{b:%d}.npz"
            if path.is_file():
                continue
            first, last = hour(a) + 1, hour(b) + 1
            data = np.full((last - first, len(STATIONS), 3), np.nan, np.float32)
            for state in REGISTRY:
                src = CACHE / f"{state}-{a:%Y%m}.csv.gz"
                if b.day != 1:
                    src = src.with_name(f"{state}-{a:%Y%m}-{b.day:02d}.csv.gz")
                if src.is_file():
                    with gzip.open(src, "rb") as file:
                        body = file.read()
                else:
                    time.sleep(max(0, last_fetch + 12 - time.monotonic()))
                    body = fetch(session, state, a, b)
                    last_fetch = time.monotonic()
                    tmp = src.with_suffix(".part")
                    with gzip.open(tmp, "wb", compresslevel=1) as file:
                        file.write(body)
                    tmp.replace(src)
                decode(body, state, first, last, data)
                LOG.info("%s %s %.1f MB", state, a.date(), len(body) / 1e6)
            tmp = path.with_suffix(".part")
            with tmp.open("wb") as file:
                np.savez_compressed(
                    file, order=ORDER, first=first, last=last, values=data.astype(np.float16)
                )
            tmp.replace(path)
            LOG.info(
                "Packed %s with %.1f median thermometers",
                path.name,
                np.median(np.isfinite(data[..., 0]).sum(1)),
            )


def history(first: int, last: int) -> np.ndarray:
    """Read archived air measurements strictly within the requested period."""
    data = np.full((last - first, len(STATIONS), 3), np.nan, np.float32)
    for path in sorted(CACHE.glob("rwis-*.npz")):
        with np.load(path, allow_pickle=False) as z:
            start, end = int(z["first"]), int(z["last"])
            lo, hi = max(first, start), min(last, end)
            if lo >= hi:
                continue
            if str(z["order"]) != ORDER:
                raise ValueError("Changed RWIS sensor catalog")
            data[lo - first : hi - first] = z["values"][lo - start : hi - start]
    return data


def current(valid: int) -> np.ndarray:
    """Independent state requests. A gap in one feed does not erase the others."""
    out = np.full((1, len(STATIONS), 3), np.nan, np.float32)
    end = instant(valid)
    with requests.Session() as session:
        for i, state in enumerate(REGISTRY):
            if i:
                time.sleep(5)
            try:
                body = fetch(session, state, end - timedelta(minutes=31), end, True)
                decode(body, state, valid, valid + 1, out)
            except (ValueError, requests.RequestException, KeyError) as exc:
                LOG.warning("No RWIS observations for %s: %.120s", state, exc)
                if isinstance(exc, requests.HTTPError) and exc.response.status_code in (403, 429):
                    break
    return out[0]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=date.fromisoformat, default=date(2020, 4, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 12, 20))
    args = ap.parse_args()
    archive(args.start, args.end)
