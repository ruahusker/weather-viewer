"""Stage only pre-issue sensors for the fixed, independent 30-launch calendar.

There is no target reader or data-dependent choice of cases in this module.
The earlier development collectors remain restricted to their original years.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from pipeline.plains import echo_satellite as abi
from pipeline.plains import records
from pipeline.plains.observations import instant
from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, physics
from scripts.fart_unified import portable_pairs, satellite, sweeps

LOG = logging.getLogger(__name__)
PLAN = "e18c65fbc0541cd3a28a83f05622260c4bf5243058f574aa08854536de168083"
STATIONS = "40fcc35a3ced34e70deead7968140b6bfe6b6ba7be19adf51525028d08666e12"


def folder(root: Path) -> Path:
    return root / "unified/independent-inputs"


def schedule(info: dict) -> dict[int, list[str]]:
    dates = sorted(cases.launches(info))
    if (
        info["group"] != "reserve"
        or len(dates) != 30
        or np.min(np.diff(dates)) < 172
        or info["frames"] != 10080
    ):
        raise ValueError("Need all 30 designated launches")
    todo = {}
    for t in dates:
        pairs = cases.pairs(info, t)
        if len(pairs) != 112 or any(not 13 <= h <= 58 for _, h in pairs):
            raise ValueError("Wrong independent calendar")
        todo[t] = sorted({s for s, _ in pairs})
    return todo


def stations(root: Path, info: dict) -> dict:
    launches = schedule(info)
    parent = root / "storm/reserve"
    rec = archive.read(parent / "stations-receipt.json", STATIONS)
    design = archive.read(parent / "stations.json", rec["method"])
    if (
        design["plan"] != PLAN
        or design["group"] != "reserve"
        or design["dates"] != list(launches)
        or set(rec["files"]) != set(map(str, launches))
    ):
        raise ValueError("Independent station schedule changed")
    for t in launches:
        if physics.source(root, t) != rec["files"][str(t)]:
            raise ValueError(f"Station driver changed at {t}")
        with np.load(drivers.archive(root, t), allow_pickle=False) as z:
            reports = records.surface_history(t - 6, t)
            if (
                int(z["t"]) != t
                or len(reports) != 7
                or not np.array_equal(reports[-1].astype("f"), z["obs"], equal_nan=True)
            ):
                raise ValueError(f"Station reports changed at {t}")
    return launches


def pair(job: tuple[Path, int, str]) -> str:
    dest, t, site = job
    path = dest / "launch" / str(t) / (site + ".npz")
    if path.is_symlink():
        raise ValueError("Unexpected launch link")
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            sweeps.check(z, t, site)
        return "cached"
    if shutil.disk_usage(dest).free < 25 * 2**30:
        raise RuntimeError("Low free space")
    try:
        result = sweeps.pairs(*sweeps.runtime(), site, instant(t))
    except (requests.RequestException, ElementTree.ParseError):
        return "retry"
    if result is None:
        return "missing"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    with np.load(tmp, allow_pickle=False) as z:
        sweeps.check(z, t, site)
    tmp.replace(path)
    return "new"


def collect(dest: Path, launches: dict, workers: int) -> str:
    jobs = [(dest, t, s) for t, sites in launches.items() for s in sites]
    counts = Counter()
    missing = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (job, status) in enumerate(
            zip(jobs, pool.map(pair, jobs), strict=True), 1
        ):
            counts[status] += 1
            if status == "missing":
                missing.append(list(job[1:]))
            if i == 1 or i % 125 == 0 or i == len(jobs):
                LOG.info("Launch radar %d/%d %s", i, len(jobs), dict(counts))
    if counts["retry"] or counts["missing"] > len(jobs) / 2:
        raise RuntimeError("Check launch archive availability and resume")
    return freeze(
        dest / "coverage.json",
        {"plan": PLAN, "attempts": len(jobs), "missing": missing},
    )


def validate(launches: dict, sources: dict, coverage: dict) -> None:
    missing = []
    if set(sources) != set(map(str, launches)):
        raise ValueError("Mismatched issue hours")
    for t, sites in launches.items():
        data = sources[str(t)]
        seen = data["radar"]
        if sorted(seen) != sites or not any(seen.values()) or not data["abi"]:
            raise ValueError("Incomplete launch sensor inventory")
        missing.extend([t, s] for s in sites if not seen[s])
    if coverage != {
        "plan": PLAN,
        "attempts": sum(map(len, launches.values())),
        "missing": missing,
    }:
        raise ValueError("Unrecorded missing launch sensors")


def inventory(root: Path, info: dict) -> dict:
    dest = folder(root)
    launches = stations(root, info)
    for t in launches:
        path = dest / "abi" / f"{t}.npz"
        if path.is_symlink():
            raise ValueError("Unexpected satellite link")
        with np.load(path, allow_pickle=False) as z:
            if int(z["day"]) != t or int(z["lead"]) != 0:
                raise ValueError("Wrong satellite date")
            satellite.check(z, t)
    sources = portable_pairs.sensor_set(root, info, dest)
    coverage = dest / "coverage.json"
    validate(launches, sources, archive.read(coverage))
    return {
        "plan": PLAN,
        "stations": STATIONS,
        "inputs": sources,
        "coverage": digest(coverage),
        "collector": digest(Path(__file__)),
    }


def run(root: Path, mode: str, workers: int) -> None:
    dest = folder(root)
    dest.mkdir(exist_ok=True, parents=True)
    info = cases.load(root, "reserve", PLAN)
    if mode == "seal":
        LOG.info(
            "Launch inputs %s", freeze(dest / "inventory.json", inventory(root, info))
        )
        return
    if (dest / "inventory.json").exists() or (root / "storm/reserve/truth").exists():
        raise ValueError("Independent inputs closed")
    launches = stations(root, info)
    LOG.info(
        "%d launches, %d radar pairs requested",
        len(launches),
        sum(map(len, launches.values())),
    )
    if mode == "abi":
        abi.collect(dest / "abi", [(t, t, 0) for t in launches], workers)
    elif mode == "launch":
        LOG.info("Pre-issue coverage %s", collect(dest, launches, workers))
    elif mode != "check":
        raise ValueError("Unknown sensor step")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("check", "abi", "launch", "seal"))
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    run(args.root, args.mode, args.workers)
