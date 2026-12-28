"""Calendar and direct radar retrieval for three adjacent hours on 2025 dates.

Start at the two hours preceding each eligible daily case. A forecast and
its controls see identical issue-time data. This module never reads 2026 or
chooses a replacement for a missing measurement.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from pipeline.plains.observations import instant
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout as radar
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, native

LOG = logging.getLogger(__name__)


def extend(items: dict) -> dict:
    series = {}
    for t, rows in items.items():
        keep = [(s, h - 2) for s, h in rows if h >= 15]
        if not keep:
            continue
        if instant(t).year != 2025 or any(
            not 13 <= h <= 58 or instant(t + h + 2).year != 2025 for s, h in keep
        ):
            raise ValueError("Timing study is limited to 2025")
        if len({(s, h + j) for s, h in keep for j in range(3)}) != len(keep) * 3:
            raise ValueError("Overlapping triplets")
        series[t] = keep
    return series


def requested(series: dict) -> list[tuple]:
    return sorted(
        {(s, t + h + j) for t, row in series.items() for s, h in row for j in (0, 1)},
        key=lambda x: (x[1], x[0]),
    )


def calendar(root: Path) -> None:
    series = extend(native.roster(root, "development"))
    if (len(series), sum(map(len, series.values())), len(requested(series))) != (
        357,
        2835,
        3430,
    ):
        raise ValueError("Daily sample changed")
    folder = root / "unified" / "triplets"
    folder.mkdir(exist_ok=True)
    LOG.info(
        "Planned %s",
        freeze(
            folder / "plan.json",
            {
                "code": digest(Path(__file__)),
                "group": "development",
                "inputs": arrays.INPUTS["development"],
                "parent": arrays.OUTCOMES["development"],
                "series": {str(k): v for k, v in series.items()},
                "scans": requested(series),
                "endpoints": 2835,
            },
        ),
    )


def read(root: Path, pin: str) -> dict:
    r = archive.read(root / "unified" / "triplets" / "plan.json", pin)
    series = {int(t): [(s, h) for s, h in rows] for t, rows in r["series"].items()}
    if (
        r["code"] != digest(Path(__file__))
        or r["group"] != "development"
        or r["inputs"] != arrays.INPUTS["development"]
        or r["parent"] != arrays.OUTCOMES["development"]
        or [tuple(x) for x in r["scans"]] != requested(series)
        or len(series) != 357
        or sum(map(len, series.values())) != r["endpoints"]
    ):
        raise ValueError("Changed calendar")
    return series


def gather(root: Path, pin: str, workers: int) -> None:
    todo = requested(read(root, pin))
    folder = root / "unified" / "triplets" / "radar"
    folder.mkdir(exist_ok=True)
    if (folder / "receipt.json").exists():
        raise ValueError("Observation inventory already frozen")
    method = freeze(
        folder / "method.json",
        {
            "plan": pin,
            "fetch": digest(Path(radar.__file__)),
            "archive": digest(Path(radar.storm_archive.__file__)),
            "code": digest(Path(__file__)),
        },
    )
    keys = [k for k in todo if not radar.target(folder, *k).exists()]
    start = time.monotonic()
    for attempt in range(3):
        if not keys:
            break
        if shutil.disk_usage(folder).free < 27 * 2**30:
            raise RuntimeError("Storage reserve")
        retry = []
        stats = Counter()
        with ProcessPoolExecutor(
            max_workers=workers, initializer=winds.initialize
        ) as pool:
            work = pool.map(partial(radar.collect_one, root=folder), keys)
            for j, (s, h, msg) in enumerate(work, 1):
                if (s, h) != keys[j - 1]:
                    raise ValueError("Wrong radar origin")
                stats[msg.split()[0]] += 1
                if msg.startswith("transport"):
                    retry.append((s, h))
                if j in (1, 10, len(keys)) or j % 100 == 0:
                    LOG.info(
                        "Pass %d %d/%d %s %.1fs",
                        attempt + 1,
                        j,
                        len(keys),
                        dict(stats),
                        time.monotonic() - start,
                    )
                    if shutil.disk_usage(folder).free < 26 * 2**30:
                        raise RuntimeError("Storage reserve")
        keys = retry
    if keys:
        raise OSError(f"{len(keys)} unsettled observations")
    files = {}
    for s, h in todo:
        fp = radar.target(folder, s, h)
        if fp.is_symlink():
            raise ValueError("Unexpected archive link")
        if fp.is_file():
            files[f"{s}-{h}"] = digest(fp)
    if len(files) < 0.9 * len(todo):
        raise ValueError("Insufficient volume coverage")
    LOG.info(
        "Measured %d/%d %s",
        len(files),
        len(todo),
        freeze(
            folder / "receipt.json",
            {"files": files, "plan": pin, "method": method, "requests": len(todo)},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--plan")
    ap.add_argument("--workers", choices=(1, 2, 3), type=int, default=2)
    a = ap.parse_args()
    if a.plan:
        gather(a.root, a.plan, a.workers)
    else:
        calendar(a.root)
