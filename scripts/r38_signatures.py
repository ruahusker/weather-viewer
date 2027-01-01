"""Prepare independent, simultaneous GOES and NCR training pairs.

The M5 already has C13 and C10 from the motion experiment. The M1 reads
only the missing channels for those target hours. Retain station windows
only. Neither set of later measurements is accessible to forecast code.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import requests

from pipeline.plains import pacific_imagery as geo
from scripts.r38_ir_targets import AREA, LEADS
from scripts.r38_windows import CENTERS, OBS, indices

LOG = logging.getLogger(__name__)
SHAPE = (len(CENTERS), 128, 128)


def clock(stamp: str) -> datetime:
    start = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    if (
        not 2021 <= start.year <= 2025
        or (start + timedelta(hours=18)).year != start.year
    ):
        raise ValueError("Reserved year or crossing split")
    return start


def extract(a: np.ndarray, *, cropped: bool = False) -> np.ndarray:
    """Retain the same windows around the antenna on both Macs."""
    row, col = indices()
    r = row[OBS] - geo.NORTH
    c = col[OBS] - geo.WEST
    if cropped:
        r -= AREA[0].start
        c -= AREA[1].start
    if r.min() < 0 or c.min() < 0 or c.max() >= a.shape[-1] or r.max() >= a.shape[-2]:
        raise ValueError("Site window outside archive")
    return a[:, r, c].transpose(1, 0, 2, 3)


def save(path: Path, **values) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def supplement(path: Path, pool: ThreadPoolExecutor) -> int:
    """Store C08 water vapor and C15 infrared at the target times."""
    start = clock(path.stem)
    a = np.zeros((len(LEADS), SHAPE[0], 2, *SHAPE[1:]), np.uint8)
    times = np.zeros((len(LEADS), 2, 2))
    keys = np.full((len(LEADS), 2), "", "U150")
    for i, h in enumerate(LEADS):
        when = start + timedelta(hours=h)
        try:
            s = geo.channels(when, (8, 15), (0, 0), pool)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            OSError,
            ElementTree.ParseError,
        ) as exc:
            LOG.warning("%s +%d %s", path.stem, h, str(exc)[:120])
            continue
        a[i], times[i], keys[i] = extract(s["data"]), s["clocks"], s["keys"]
    save(
        path,
        issue=int(start.timestamp() // 3600),
        extra=a,
        clocks=times,
        keys=keys,
        leads=LEADS,
    )
    return int((times[:, 0, 0] > 0).sum())


def reduce(root: Path, path: Path) -> int:
    """Extract two existing channels and the simultaneous four-channel launch."""
    issue = int(clock(path.stem).timestamp() // 3600)
    with (
        np.load(root / "archive/goes" / path.name) as g,
        np.load(root / "targets/infrared" / path.name) as t,
    ):
        if (
            int(g["hours"]) != issue
            or int(t["issue"]) != issue
            or not np.array_equal(t["leads"], LEADS)
        ):
            raise ValueError("Mismatched training frames")
        launch = extract(g["data"][:4])
        data = np.stack([extract(x, cropped=True) for x in t["data"]])
        clocks = np.stack([t["ends"], t["produced"]], -1)
        save(
            path,
            issue=issue,
            leads=LEADS,
            launch=launch,
            at=g["clocks"][:4],
            data=data,
            clocks=clocks,
        )
    return int((clocks[:, 0, 0] > 0).sum())


def tasks(root: Path, short: bool) -> list[tuple[Path, str]]:
    runs = []
    for folder in [root, root / "storms"]:
        for path in sorted((folder / "obs").glob("origins-202[1-5].json")):
            for row in json.loads(path.read_text()):
                stamp = row["stamp"]
                t = clock(stamp)
                if t.year == 2025 and folder != root:
                    raise ValueError("Extra development launch")
                if short and not all(
                    (folder / k / f"{stamp}.npz").is_file()
                    for k in ("archive/goes", "targets/infrared")
                ):
                    continue
                runs.append((folder, stamp))
    if len({s for r, s in runs}) != len(runs):
        raise ValueError("Duplicate signatures")
    random.Random(3806).shuffle(runs)
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reduce", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = opt.root / "targets" / ("paired" if opt.reduce else "extra")
    dest.mkdir(exist_ok=True, parents=True)
    rows = [
        (f, dest / f"{s}.npz")
        for f, s in tasks(opt.root, opt.reduce)
        if not (dest / f"{s}.npz").exists()
    ]
    n = 0
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for i, (folder, name) in enumerate(rows[: opt.limit or None], 1):
            n += reduce(folder, name) if opt.reduce else supplement(name, pool)
            if i == 1 or i % 10 == 0:
                LOG.info(
                    "%s %d/%d cases %d pairs %.1fs",
                    name.stem,
                    i,
                    len(rows),
                    n,
                    time.monotonic() - start,
                )
    LOG.info("Complete %d pairs in %.1fs", n, time.monotonic() - start)


if __name__ == "__main__":
    main()
