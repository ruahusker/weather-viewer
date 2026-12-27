"""Keep bounded NOAA ATMS observations and publish time-stamped swath samples.

Output is a set of measured footprints. There is no weather model dependency
or interpolation across gaps. Local acquisition times stay with the observations
so the forecaster can distinguish a delayed download from timely data.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from pipeline import atms

LOG = logging.getLogger(__name__)
DELTA = timedelta(hours=1)
WEB_HOURS = 30
KEEP_HOURS = 14 * 24
RAW_HOURS = 4
DATA = Path(__file__).resolve().parent.parent / "data"
SCHEMA = 1
HEADER = (
    "lon100",
    "lat100",
    "zenith100",
    *[f"bt{i}_100" for i in atms.BANDS],
    "start_second",
    "end_second",
)
HOURLY = re.compile(r"^(n20|n21)-(\d{10})-(\d{10})\.npz$")
WEB_FILE = re.compile(r"^(n20|n21)-(\d{10})-[0-9a-f]{16}\.bin$")
UTC_HOUR = "%Y%m%d%H"
INVALID = (ValueError, KeyError, TypeError, IndexError, OSError, EOFError, BadZipFile)


def save(path: Path, content: bytes) -> None:
    """Atomic within directory, so readers see a complete immutable swath."""
    temp = path.with_name(path.name + ".part")
    temp.write_bytes(content)
    temp.replace(path)


def filename(sat: str, when: datetime) -> str:
    return f"{sat}-{when:%Y%m%d%H}-{when + DELTA:%Y%m%d%H}.npz"


def inventory(sat: str, t: datetime, now: datetime) -> list[atms.Source]:
    found = []
    for code, folder in atms.FOLDER.items():
        prefix = t.strftime(f"{folder}/%Y/%m/%d/{code}_{atms.MONIKER[sat]}_d%Y%m%d_t%H")
        for record in atms.listing(sat, prefix):
            item = atms.parse(sat, record)
            if not t <= item.start < t + DELTA:
                raise ValueError("Wrong hour returned by satellite archive")
            if item.available <= now:
                found.append(item)
    return found


def restore(path: Path) -> tuple[dict, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        info, p = json.loads(str(f["meta"])), f["points"]
    if (
        tuple(info["channels"]) != atms.BANDS
        or p.ndim != 2
        or p.shape[1] != 11
        or not np.isfinite(p).all()
    ):
        raise ValueError("Invalid compact ATMS archive")
    t = datetime.fromisoformat(info["start"])
    if (
        t.tzinfo != UTC
        or t.minute
        or t.second
        or t.microsecond
        or info["satellite"] not in atms.MONIKER
        or path.name != filename(info["satellite"], t)
        or datetime.fromisoformat(info["end"]) != t + DELTA
    ):
        raise ValueError("Wrong sensor or measurement window")
    if len(p) != sum(g["points"] for g in info["files"]) or not np.array_equal(
        p[:, 0],
        np.repeat(np.arange(len(info["files"])), [g["points"] for g in info["files"]]),
    ):
        raise ValueError("Inconsistent beam indices")
    for entry in info["files"]:
        start, end, received = (
            datetime.fromisoformat(entry[k]) for k in ("begin", "end", "received")
        )
        if not (
            t <= start < t + DELTA
            and start < end <= received
            and (end - start).total_seconds() < 60
        ):
            raise ValueError("Invalid ATMS measurement time")
        if "updated" in info and not (
            received
            <= datetime.fromisoformat(entry["local_receipt"])
            <= datetime.fromisoformat(info["updated"])
        ):
            raise ValueError("Inconsistent ATMS local receipt")
    return info, p


def retain(work: Path, dest: Path, receipt: datetime, digest: str) -> bool:
    meta, p = restore(work)
    if not len(p):
        return False
    prior = {}
    if dest.exists():
        try:
            prev, old = restore(dest)
        except INVALID:
            # Never backdate a recovered observation to an unknown acquisition.
            LOG.warning("Rebuilding corrupt ATMS data %s", dest.name)
            prev, old = {"files": []}, []
        prior = {f["sdr"]: f for f in prev["files"]}
        if len(old) > len(p) or not set(prior).issubset(
            f["sdr"] for f in meta["files"]
        ):
            LOG.warning("Keeping more complete existing pass %s", dest.name)
            return False
    for entry in meta["files"]:
        if datetime.fromisoformat(entry["received"]) > receipt:
            raise ValueError("ATMS receipt before publication")
        existing = prior.get(entry["sdr"])
        if existing and existing["sha256"] != entry["sha256"]:
            raise ValueError("Changed satellite source at the same key")
        entry["local_receipt"] = (
            existing["local_receipt"] if existing else receipt.isoformat()
        )
    meta.update(inventory=digest, updated=receipt.isoformat())
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, meta=json.dumps(meta, allow_nan=False), points=p)
    dest.with_suffix(".part").replace(dest)
    return True


def refresh(
    root: Path, raw: Path, sat: str, t: datetime, now: datetime, workers: int = 2
) -> int:
    records = inventory(sat, t, now)
    if not records:
        return 0
    signature = hashlib.sha256(
        json.dumps(sorted((x.path, x.size, x.etag) for x in records)).encode()
    ).hexdigest()
    dest = root / filename(sat, t)
    seen = raw / (dest.name + ".seen")
    if seen.exists():
        token = seen.read_bytes()
        if token == (signature + ":empty").encode() and not dest.exists():
            return 0
        if (
            dest.is_file()
            and token
            == (
                signature + ":" + hashlib.sha256(dest.read_bytes()).hexdigest()
            ).encode()
        ):
            return 0
    if not {r.identity for r in records if r.path.startswith("ATMS-SDR/")}.intersection(
        r.identity for r in records if r.path.startswith("ATMS-SDR-GEO/")
    ):
        return 0
    atms.observe(raw, sat, t, t + DELTA, workers, records=records)
    p = raw / dest.name
    changed = retain(p, dest, datetime.now(UTC), signature)
    if changed:
        save(
            seen,
            (signature + ":" + hashlib.sha256(dest.read_bytes()).hexdigest()).encode(),
        )
    elif not dest.exists():
        save(seen, (signature + ":empty").encode())
    p.unlink(missing_ok=True)
    return int(changed)


def encode(meta: dict, points: np.ndarray) -> bytes:
    """Ten little-endian 16-bit words per beam. First word is signed longitude."""
    start = datetime.fromisoformat(meta["start"])
    epoch = int(start.timestamp())
    if (
        not len(points)
        or not atms.in_region(points[:, 3], points[:, 4]).all()
        or not np.all(
            (points[:, 5] >= 0)
            & (points[:, 5] <= 55)
            & (points[:, 6:].min(1) > 65.0)
            & (points[:, 6:].max(1) < 330.0)
        )
    ):
        raise ValueError("Invalid measurement")
    interval = np.array(
        [
            [
                math.floor(datetime.fromisoformat(f["begin"]).timestamp()) - epoch,
                math.ceil(datetime.fromisoformat(f["end"]).timestamp()) - epoch,
            ]
            for f in meta["files"]
        ]
    )
    if (
        np.any(interval[:, 0] < 0)
        or np.any(interval[:, 0] >= 3600)
        or np.any(interval[:, 1] < interval[:, 0])
        or np.any(interval[:, 1] > 3660)
    ):
        raise ValueError("Beam time outside granule")
    active = interval[points[:, 0].astype(int)]
    codes = np.column_stack(
        (np.rint(points[:, [4, 3, 5, 6, 7, 8, 9, 10]].astype(float) * 100), active)
    )
    return codes.astype("<i4").astype("<u2").tobytes()


def publish(root: Path, web: Path, now: datetime) -> dict:
    web.mkdir(exist_ok=True, parents=True)
    entries = []
    for f in sorted(root.glob("n2?-*.npz")):
        m = HOURLY.fullmatch(f.name)
        if not m:
            continue
        try:
            t = datetime.strptime(m[2], UTC_HOUR).replace(tzinfo=UTC)
            if not now - DELTA * WEB_HOURS < t + DELTA or t > now:
                continue
            meta, p = restore(f)
            if datetime.fromisoformat(meta["updated"]) > now:
                raise ValueError("Future ATMS receipt")
            blob = encode(meta, p)
        except INVALID:
            LOG.exception("Skipping invalid microwave archive %s", f.name)
            continue
        name = f"{m[1]}-{m[2]}-{hashlib.sha256(blob).hexdigest()[:16]}.bin"
        dest = web / name
        if not dest.exists() or dest.read_bytes() != blob:
            save(dest, blob)
        active = [v for v in meta["files"] if v["points"]]
        entries.append(
            {
                "satellite": m[1],
                "epoch": int(t.timestamp()),
                "file": name,
                "count": len(p),
                "first": min(v["begin"] for v in active),
                "last": max(v["end"] for v in active),
                "updated": meta["updated"],
            }
        )
    payload = {
        "version": SCHEMA,
        "columns": HEADER,
        "generated": now.isoformat(),
        "observations": sorted(entries, key=lambda v: (v["first"], v["satellite"])),
    }
    # A prolonged outage must expire the previous index, even if now empty.
    save(web / "passes.json", json.dumps(payload, allow_nan=False).encode())
    return payload


def prune(root: Path, raw: Path, web: Path, now: datetime) -> None:
    cutoff = now - DELTA * KEEP_HOURS
    for p in root.glob("n2?-*.npz"):
        m = HOURLY.fullmatch(p.name)
        if m and m[3] < cutoff.strftime(UTC_HOUR):
            p.unlink(missing_ok=True)
    for p in raw.iterdir():
        if not p.is_file() or not (
            atms.KEY.fullmatch(p.name)
            or HOURLY.fullmatch(p.name.removesuffix(".seen"))
            or p.suffix in {".partial", ".part"}
        ):
            continue
        if now.timestamp() - p.stat().st_mtime > RAW_HOURS * 3600:
            p.unlink(missing_ok=True)
    current = web / "passes.json"
    active = set()
    if current.exists():
        try:
            active = {
                x["file"] for x in json.loads(current.read_bytes())["observations"]
            }
        except INVALID:
            LOG.warning("Rebuilding damaged ATMS manifest")
    stale = (now - DELTA * (WEB_HOURS + 2)).strftime(UTC_HOUR)
    for p in web.glob("*.bin"):
        m = WEB_FILE.fullmatch(p.name)
        if (
            m
            and (p.name not in active or m[2] < stale)
            and now.timestamp() - p.stat().st_mtime > 7200
        ):
            p.unlink(missing_ok=True)


def collect(base: Path, back: int, workers: int) -> int:
    root = base / "observations" / "atms"
    raw = base / "satellite_cache" / "atms"
    web = base / "rendered" / "satellite" / "atms"
    for p in (root, raw, web):
        p.mkdir(parents=True, exist_ok=True)
    with (root / "feed.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOG.info("Another ATMS reader is still active")
            return 0
        started = time.monotonic()
        now = datetime.now(UTC)
        prune(root, raw, web, now)
        if shutil.disk_usage(base).free < 8 * 1024**3:
            LOG.warning("Low disk reserve, keeping the previous microwave index")
            return 0
        count = 0
        failed = 0
        for lag in range(back):
            t = now.replace(minute=0, second=0, microsecond=0) - lag * DELTA
            for sat in atms.MONIKER:
                try:
                    count += refresh(root, raw, sat, t, now, workers)
                except Exception:
                    LOG.exception(
                        "ATMS %s %s failed, preserving previous samples", sat, t
                    )
                    failed += 1
            if failed >= 4:
                break
        payload = publish(root, web, datetime.now(UTC))
        LOG.info(
            "ATMS completed %d updates with %d errors, %d measured samples in %.2fs",
            count,
            failed,
            sum(e["count"] for e in payload["observations"]),
            time.monotonic() - started,
        )
        return int(bool(failed))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--hours", type=int, default=3, choices=range(1, 33))
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 5))
    a = parser.parse_args()
    os.nice(10)
    raise SystemExit(collect(a.data, a.hours, a.workers))


if __name__ == "__main__":
    main()
