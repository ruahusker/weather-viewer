"""Reserve a new calendar for late reflectivity and two-hour changes.

Select entire three-hour sequences without seeing the radar archive. Separate
from the two December 27 samples and the earlier six-site evaluation. Collect
only the outcome volume. Never replace a site because it was quiet or missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pipeline.plains import storm_archive, storm_spatial
from pipeline.plains.coverage import EXTENDED
from pipeline.plains.radar_history import SITES

LOG = logging.getLogger(__name__)
SEED = 625571
LEADS = (13, 24, 36, 48, 58)
SIZE = 6
HOURS = 3
END = 2026
BUFFER = 3


def hour(t: datetime) -> int:
    return int(t.timestamp() // 3600)


def stamp(h: int) -> datetime:
    return datetime.fromtimestamp(h * 3600, UTC)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exclusions(root: Path) -> tuple[set[int], dict[str, str]]:
    hours = set()
    hashes = {}
    for group in ("main", "replication"):
        p = root / f"{group}.json"
        hashes[group] = sha(p)
        for j in json.loads(p.read_text())["cases"]:
            if j["year"] == END:
                hours.add(int(j["valid"]))
    p = storm_archive.ROOT / "storm_growth" / "echo-audit-v1" / "roster.json"
    hashes["audit"] = sha(p)
    for date, launch, lead, _ in json.loads(p.read_text()):
        hours.add(
            hour(datetime.fromisoformat(date).replace(tzinfo=UTC)) + launch + lead
        )
    if len(hours) < 990:
        raise ValueError("Missing previous tests")
    return hours, hashes


def windows(blocked: set[int], seed: int = SEED) -> list[int]:
    """Balance months, UTC time and site use before observing any outcomes."""
    rng = np.random.default_rng(seed)
    first = hour(datetime(END, 1, 6, tzinfo=UTC))
    last = hour(datetime(END, 12, 16, tzinfo=UTC))
    eligible = [
        h
        for h in range(first, last - HOURS + 1)
        if blocked.isdisjoint(range(h - BUFFER, h + HOURS + BUFFER))
    ]
    result = []
    clock = Counter()
    for month in range(1, 13):
        choices = [h for h in eligible if stamp(h).month == month]
        for _ in range(10):
            if not choices:
                raise ValueError("Insufficient independent times")
            rng.shuffle(choices)
            h = min(choices, key=lambda h: clock[h % 24])
            result.append(h)
            clock[h % 24] += 1
            choices = [v for v in choices if v // 24 != h // 24 and abs(h - v) >= 8]
    result.sort()
    if min(np.diff(result)) < HOURS:
        raise ValueError("Overlapping sequences")
    return result


def assign(times: list[int]) -> list[dict]:
    if len(SITES) != 106 or len(set(SITES)) != len(SITES):
        raise ValueError("Use all national sites")
    counts = Counter()
    rng = np.random.default_rng(SEED + 1)
    trials = []
    for t in times:
        choices = list(SITES)
        rng.shuffle(choices)
        sites = []
        for s in sorted(choices, key=counts.__getitem__):
            if all(storm_spatial.separation(s, k) > 350 for k in sites):
                sites.append(s)
                counts[s] += 1
            if len(sites) == SIZE:
                break
        if len(sites) != SIZE:
            raise ValueError("Insufficient separated locations")
        trials.append({"valid": t, "utc": stamp(t).isoformat(), "sites": sites})
    return trials


def design(root: Path, out: Path) -> dict:
    excluded, proof = exclusions(root)
    plan = {
        "seed": SEED,
        "leads": LEADS,
        "excluded": proof,
        "buffer": BUFFER,
        "hours": HOURS,
        "design": assign(windows(excluded)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        json.dump(plan, f, sort_keys=True, indent=1)
    LOG.info("Reserved %d triplets, %s", len(plan["design"]) * SIZE, sha(out))
    return plan


@lru_cache(maxsize=1)
def session() -> requests.Session:
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=2, backoff_factor=0.9, status_forcelist=(429, 500, 502, 503, 504)
            )
        ),
    )
    return s


def target(root: Path, site: str, valid: int) -> Path:
    return root / "observed" / site / f"{valid}.npz"


def collect_one(task: tuple[str, int], root: Path) -> tuple[str, int, str]:
    site, t = task
    out = target(root, site, t)
    if out.exists():
        return site, t, "cached"
    out.parent.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(root).free < 16 * 2**30:
        raise RuntimeError("Insufficient storage")
    try:
        scan = storm_archive.column(session(), "K" + site, stamp(t), True)
    except (OSError, requests.RequestException) as exc:
        return site, t, f"transport {str(exc)[:90]}"
    if scan is None:
        return site, t, "missing"
    lat, lon = scan.meta["lat"], scan.meta["lon"]
    if (
        max(
            abs(a - b)
            for a, b in zip((lon, lat), storm_spatial.ANTENNAS[site], strict=True)
        )
        > 0.12
    ):
        raise ValueError(f"Unexpected position {site} {lon} {lat}")
    rows, cols, lons, lats, _ = storm_archive.geometry()
    ids = scan.ids
    meta = {
        "site": site,
        "initial": {"lon": lon, "lat": lat},
        "outcome": scan.meta,
        "valid": t,
    }
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            meta=json.dumps(meta, allow_nan=False),
            row=rows[ids].astype("i2"),
            col=cols[ids].astype("i2"),
            lon=lons[ids].astype("f"),
            lat=lats[ids].astype("f"),
            target=storm_archive.echoes(scan),
        )
    tmp.replace(out)
    return site, t, "saved"


def harvest(root: Path, plan: dict, months: list[int], workers: int) -> None:
    if not EXTENDED or not 1 <= workers <= 3 or len(plan["design"]) != 120:
        raise ValueError("Use the complete calendar and 1–3 workers")
    tasks = [
        (s, w["valid"] + k)
        for w in plan["design"]
        if stamp(w["valid"]).month in months
        for s in w["sites"]
        for k in range(HOURS)
    ]
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Empty or repeated selections")
    start = time.monotonic()
    used = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (site, h, state) in enumerate(
            pool.map(partial(collect_one, root=root), tasks), 1
        ):
            valid = state in ("saved", "cached")
            used += valid
            if not valid:
                LOG.warning("%s %s %s", site, stamp(h), state)
            if i <= workers or i % 15 == 0 or i == len(tasks):
                LOG.info(
                    "%d/%d volumes collected %d elapsed %.1fs",
                    i,
                    len(tasks),
                    used,
                    time.monotonic() - start,
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--design", type=Path)
    ap.add_argument("--lock")
    ap.add_argument("--months", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    lock = a.root / "design.json"
    if a.design:
        design(a.design, lock)
    if a.months:
        if not a.lock or sha(lock) != a.lock:
            raise ValueError("A frozen calendar is required for collection")
        harvest(a.root, json.loads(lock.read_text()), a.months, a.workers)
