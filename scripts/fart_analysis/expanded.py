"""A larger, three-hour development sample with 2025 radar and multiple leads.

Place weather windows independently of storms. Use the same observations at
several lead times to explore whether the effect weakens with time. There is
no reader for 2026 radar here.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_lifetime import calendar as previous
from scripts.fart_moisture import storm_holdout as radar

LOG = logging.getLogger(__name__)
N = 9
SEED = 521245
SUB = "extended-dev"


def plan() -> list:
    rng = np.random.default_rng(SEED)
    used = Counter()
    result = []
    for day in issues(2025).reshape(-1, 6).tolist():
        for j in range(6):
            start = day[0] + 22 + 8 * j + int(rng.integers(0, 7))
            times = [t for t in day if 13 <= start - t <= 33 or 36 <= start - t <= 58]
            if not times:
                raise ValueError("No cycle available")
            if len(times) > 3:
                times = [times[0], int(rng.choice(times[1:-1])), times[-1]]
            names = previous.sites(start, {}, used, rng)[:N]
            if len(names) != N:
                raise ValueError("Inadequate site coverage")
            used.update(names)
            for site in names:
                for t in times:
                    result.append((site, t, start - t, 3))
    if set(used) != set(radar.SITES) or len(set(result)) != len(result):
        raise ValueError("Missing sites or repeated launches")
    return sorted(result)


def scans(jobs: list) -> list:
    items = sorted({(s, t + h + i) for s, t, h, n in jobs for i in range(n)})
    if len(items) != 24 * 6 * N * 3 or any(
        radar.stamp(h).year != 2025 for _, h in items
    ):
        raise ValueError("Expected development radar only")
    # Shuffle by sequence to cover all months when downsampling.
    rng = np.random.default_rng(SEED + 1)
    return [
        r for j in rng.permutation(len(items) // 3) for r in items[3 * j : 3 * j + 3]
    ]


def collect(root: Path, jobs: list, workers: int, limit: int = 0) -> None:
    work = scans(jobs)
    if limit:
        work = work[:limit]
    stats = Counter()
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
        for i, (s, h, msg) in enumerate(
            pool.map(partial(radar.collect_one, root=root), work), 1
        ):
            if work[i - 1] != (s, h):
                raise ValueError("Sequence order")
            stats[msg.split()[0]] += 1
            if i == 1 or i % 60 == 0 or i == len(work):
                LOG.info(
                    "%d/%d %s %.1fs",
                    i,
                    len(work),
                    dict(stats),
                    time.monotonic() - start,
                )
    if stats["transport"]:
        raise SystemExit(2)
    if limit:
        return
    files = {
        f"{s}-{h}": digest(path)
        for s, h in work
        if (path := radar.target(root, s, h)).is_file()
    }
    if len(files) < 0.90 * len(work):
        raise ValueError("Missing scans")
    LOG.info(
        "Development radar %s",
        freeze(root / "responses.json", {"count": len(files), "files": files}),
    )


def forecasts(root: Path, jobs: list, workers: int) -> None:
    from scripts.fart_analysis import column_replay as col
    from scripts.fart_analysis import rain_fields as rain

    folder = root / SUB / "columns/2025"
    folder.mkdir(exist_ok=True, parents=True)
    src = root / "hourly/inventory-2025.json"
    source = {j["issue"]: j for j in json.loads(src.read_bytes())["cases"]}
    sig = freeze(
        folder / "manifest.json",
        {
            "year": 2025,
            "paths": jobs,
            "code": digest(Path(col.__file__)),
            "models": {
                m: col.supply_net.load(root, m, "cpu")[1] for m in col.supply_net.MODES
            },
            "weather": digest(src),
            "gain": col.air_report.GAIN,
        },
    )
    work = [(g, folder / name, sig) for name, g in col.groups(jobs).items()]
    start = time.monotonic()
    seen = 0
    files = {}
    with ProcessPoolExecutor(
        max_workers=workers, initializer=col.init, initargs=(root, source)
    ) as pool:
        for j, (key, sha, n) in enumerate(pool.map(col.bundle, work), 1):
            files[key] = sha
            seen += n
            if j == 1 or j % 25 == 0 or j == len(work):
                LOG.info(
                    "Extended %d/%d %d maps %.1fs",
                    j,
                    len(work),
                    seen,
                    time.monotonic() - start,
                )
    LOG.info(
        "Columns %s",
        freeze(
            folder / "receipt.json", {"manifest": sig, "files": files, "count": seen}
        ),
    )
    rain.cv2.setNumThreads(1)
    rain.torch.set_num_threads(1)
    rain.run(root / SUB, 2025, "mps")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=("radar", "model"))
    p.add_argument("--workers", type=int, choices=range(1, 7), default=3)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    folder = a.root / SUB
    folder.mkdir(exist_ok=True)
    if shutil.disk_usage(folder).free < 50 * 1024**3:
        raise RuntimeError("Scratch space")
    jobs = plan()
    LOG.info(
        "Development only %d sequences %s",
        len(jobs),
        freeze(folder / "plan.json", {"jobs": jobs, "seed": SEED}),
    )
    if a.task == "radar":
        collect(folder, jobs, a.workers, a.limit)
    else:
        forecasts(a.root, jobs, a.workers)
