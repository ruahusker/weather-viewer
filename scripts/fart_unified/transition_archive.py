"""Build radar-only labels for training 1–2 h changes. No development years.

Freeze the time selection first. One scan can verify several issues. Keep its
identity, require the entire forecast in the same year and record missing
measurements without substitutions. Source and processing mirror trio.gather.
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
from scripts.fart_unified import arrays, atmosphere, trio

LOG = logging.getLogger(__name__)


def calendar(items: dict[int, list[tuple[str, int]]]) -> dict:
    """Preserve all the historical issue/valid pairs at F04–60 only."""
    out = {}
    for t, row in sorted(items.items()):
        year = instant(t).year
        if not 2020 <= year <= 2024 or not row:
            raise ValueError("Training issues only")
        chosen = []
        for s, h in row:
            if not 1 <= h <= 60 or h != int(h):
                raise ValueError("Unexpected hour")
            if h >= 4 and instant(t + h).year == year:
                chosen.append((s, int(h) - 2))
        if chosen:
            if len(set(chosen)) != len(chosen):
                raise ValueError("Duplicate endpoint")
            out[t] = chosen
    if not out:
        raise ValueError("Empty archive")
    return out


def description(series: dict) -> dict:
    scans = trio.requested(series)
    return {
        "source": digest(Path(__file__)),
        "endpoints": arrays.OUTCOMES["train"],
        "issues": arrays.INPUTS["train"],
        "group": "train",
        "lag_hours": [2, 1],
        "series": {str(t): v for t, v in series.items()},
        "scans": scans,
        "triples": sum(len(v) for v in series.values()),
        "per_year": dict(Counter(str(instant(k).year) for _, k in scans)),
    }


def base(root: Path) -> Path:
    return root / "unified" / "transition-training"


def plan(root: Path) -> None:
    folder = base(root)
    folder.mkdir(exist_ok=True)
    data = description(calendar(atmosphere.roster(root, "train")))
    pin = freeze(folder / "plan.json", data)
    LOG.info(
        "Training windows %d, distinct scans %d %s",
        data["triples"],
        len(data["scans"]),
        data["per_year"],
    )
    LOG.info("Plan %s", pin)


def read(root: Path, pin: str) -> dict:
    d = archive.read(base(root) / "plan.json", pin)
    m = calendar(atmosphere.roster(root, "train"))
    keys = {int(t): [tuple(v) for v in row] for t, row in d["series"].items()}
    if (
        m != keys
        or d["group"] != "train"
        or d["source"] != digest(Path(__file__))
        or d["endpoints"] != arrays.OUTCOMES["train"]
        or d["issues"] != arrays.INPUTS["train"]
        or [tuple(k) for k in d["scans"]] != trio.requested(m)
    ):
        raise ValueError("Unverified training series")
    return m


def gather(root: Path, pin: str, workers: int) -> None:
    folder = base(root) / "radar"
    folder.mkdir(exist_ok=True)
    series = read(root, pin)
    todo = trio.requested(series)
    if (folder / "receipt.json").exists():
        raise ValueError("Inventory already sealed")
    method = freeze(
        folder / "method.json",
        {
            "plan": pin,
            "source": digest(Path(__file__)),
            "observations": digest(Path(radar.__file__)),
            "volume": digest(Path(radar.storm_archive.__file__)),
        },
    )
    before = time.monotonic()
    keys = [k for k in todo if not radar.target(folder, *k).exists()]
    for attempt in range(3):
        if not keys:
            break
        if shutil.disk_usage(folder).free < 25 * 2**30:
            raise RuntimeError("Research reserve")
        counts = Counter()
        retry = []
        with ProcessPoolExecutor(
            max_workers=workers, initializer=winds.initialize
        ) as pool:
            work = pool.map(partial(radar.collect_one, root=folder), keys)
            for i, (s, h, msg) in enumerate(work, 1):
                if (s, h) != keys[i - 1] or not 2020 <= instant(h).year <= 2024:
                    raise ValueError("Unplanned time")
                counts[msg.split()[0]] += 1
                if msg.startswith("transport"):
                    retry.append((s, h))
                if i in (1, 10, len(keys)) or not i % 200:
                    LOG.info(
                        "Training pass %d %d/%d %s %.1fs",
                        attempt + 1,
                        i,
                        len(keys),
                        dict(counts),
                        time.monotonic() - before,
                    )
                    if shutil.disk_usage(folder).free < 24 * 2**30:
                        raise RuntimeError("Research reserve")
        keys = retry
    if keys:
        raise OSError(f"Retry {len(keys)} scans")
    files = {}
    for s, h in todo:
        fp = radar.target(folder, s, h)
        if fp.is_symlink():
            raise ValueError("Unexpected link")
        if fp.is_file():
            files[f"{s}-{h}"] = digest(fp)
    if len(files) < 0.9 * len(todo):
        raise ValueError("Insufficient coverage")
    LOG.info(
        "Scans %d/%d %s",
        len(files),
        len(todo),
        freeze(
            folder / "receipt.json",
            {"files": files, "plan": pin, "method": method, "requests": len(todo)},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    a = p.parse_args()
    if a.plan:
        gather(a.root, a.plan, a.workers)
    else:
        plan(a.root)
