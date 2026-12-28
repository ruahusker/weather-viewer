"""Fetch a disjoint portion of the same frozen training radar calendar on the M1."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import transition_archive as tr

LOG = logging.getLogger(__name__)


def section(keys: list, start: int, stop: int) -> list:
    if not 0 <= start < stop <= len(keys):
        raise ValueError("Requested scans outside the frozen plan")
    return list(reversed(keys[start:stop]))


def run(root: Path, pin: str, start: int, stop: int, workers: int) -> None:
    series = tr.read(root, pin)
    keys = section(tr.trio.requested(series), start, stop)
    folder = tr.base(root) / "radar"
    folder.mkdir(exist_ok=True)
    dest = folder / "sections" / f"{start}-{stop}"
    dest.mkdir(exist_ok=True, parents=True)
    policy = freeze(
        dest / "method.json",
        {
            "plan": pin,
            "range": [start, stop],
            "source": digest(Path(__file__)),
            "reader": digest(Path(tr.__file__)),
            "collector": digest(Path(tr.radar.__file__)),
            "archive": digest(Path(tr.radar.storm_archive.__file__)),
            "decoder": digest(Path(tr.winds.__file__)),
        },
    )
    if not 1 <= workers <= 3:
        raise ValueError("Use at most three workers for a calendar portion")
    todo = keys
    ts = time.monotonic()
    for k in range(3):
        if not todo:
            break
        if shutil.disk_usage(folder).free < 20 * 2**30:
            raise RuntimeError("M1 research reserve")
        counts = Counter()
        retry = []
        with ProcessPoolExecutor(workers, initializer=tr.winds.initialize) as pool:
            for i, (s, t, msg) in enumerate(
                pool.map(partial(tr.radar.collect_one, root=folder), todo), 1
            ):
                if (s, t) != todo[i - 1] or not 2020 <= tr.instant(t).year <= 2024:
                    raise ValueError("Different scan")
                counts[msg.split()[0]] += 1
                if msg.startswith("transport"):
                    retry.append((s, t))
                if i in (1, 10, len(todo)) or i % 200 == 0:
                    LOG.info(
                        "%d–%d pass %d %d/%d %s %.1fs",
                        start,
                        stop,
                        k + 1,
                        i,
                        len(todo),
                        dict(counts),
                        time.monotonic() - ts,
                    )
                    if shutil.disk_usage(folder).free < 20 * 2**30:
                        raise RuntimeError("M1 research reserve")
        todo = retry
    if todo:
        raise OSError("Transport errors remain")
    receipts = {}
    for key in keys:
        path = tr.radar.target(folder, *key)
        if path.is_symlink():
            raise ValueError("Unexpected link")
        if path.is_file():
            receipts[str(path.relative_to(folder))] = digest(path)
    if len(receipts) < 0.9 * len(keys):
        raise ValueError("Insufficient measured coverage")
    LOG.info(
        "Read %d/%d %s",
        len(receipts),
        len(keys),
        freeze(dest / "receipt.json", {"method": policy, "files": receipts}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan")
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    run(a.root, a.plan, a.start, a.stop, a.workers)
