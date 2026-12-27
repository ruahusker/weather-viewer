"""Run the 3 km full-domain solver on a weather-blind subset of the 2025 cases.

Keep one three-hour window per launch date and lead band, including all sites
of each selected window. The other meshes are compared at these same points.
Use one process to fit alongside the coarser grids and GPU work.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import resource
import time
from collections import defaultdict
from pathlib import Path

from scripts.fart_analysis import balance
from scripts.fart_analysis import resolution as mesh
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)


def subset(jobs: list) -> dict:
    options = defaultdict(lambda: defaultdict(set))
    for site, t, h, n in jobs:
        if n != 3 or not (13 <= h <= 33 or 36 <= h <= 58):
            raise ValueError("Need a three-hour window within a lead band")
        sites = options[(t // 24, h >= 36)][(t, h)]
        if site in sites:
            raise ValueError("Duplicate forecast")
        sites.add(site)
    selected = defaultdict(list)
    for windows in options.values():
        t, h = min(
            windows,
            key=lambda x: hashlib.sha256(f"3km-v1-{x[0]}-{x[1]}".encode()).digest(),
        )
        selected[t].extend(
            (s, j) for j in range(h, h + 3) for s in sorted(windows[t, h])
        )
    return {
        k: sorted(v, key=lambda x: (x[1], x[0])) for k, v in sorted(selected.items())
    }


def run(root: Path) -> None:
    folder = root / "resolution" / "2025" / "3"
    folder.mkdir(parents=True, exist_ok=True)
    tasks = subset(mesh.jobs(root, 2025))
    if sum(len(v) for v in tasks.values()) != 1296:
        raise ValueError("Expected two windows per date and nine sites each")
    key = freeze(
        folder / "identity.json",
        {
            "sampler": digest(Path(__file__)),
            "code": digest(Path(mesh.__file__)),
            "physics": digest(Path(balance.__file__)),
            "km": 3,
            "year": 2025,
            "entries": {str(h): v for h, v in tasks.items()},
        },
    )
    begin = time.monotonic()
    files = {}
    seen = 0
    mesh.init(3)
    for i, (t, pairs) in enumerate(tasks.items(), 1):
        name, sha, n = mesh.one((root, t, pairs, folder / f"{t}.npz", key))
        files[name] = sha
        seen += n
        LOG.info(
            "3 km %d/%d %d frames %.1fs peak RSS %d",
            i,
            len(tasks),
            seen,
            time.monotonic() - begin,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    LOG.info(
        "Resolution %s",
        freeze(
            folder / "receipt.json", {"identity": key, "count": seen, "files": files}
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    run(ap.parse_args().root)
