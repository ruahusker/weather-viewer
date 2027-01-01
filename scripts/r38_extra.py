"""Supplement 2021–24 with 06/18 UTC storm and routine starts.

The ordinary calendar is mostly around microwave overpasses. This training
set deliberately includes other acquisition times. It does not draw from
the independent 2025 secondary clock test or the reserved radar archive.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.r38_storm_sample import YEARS, pick, score_launch
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def select(root: Path, year: int) -> list[dict]:
    if year not in YEARS:
        raise ValueError("Training years only")
    paths = [r / "obs" / f"origins-{year}.json" for r in (root, root / "storms")]
    prior = [issue_hour(k["stamp"]) for p in paths for k in json.loads(p.read_text())]
    times, score = score_launch(year, offtime=True)
    wet = pick(times, score, np.ones_like(times, dtype=bool), prior, 36)
    rng = np.random.default_rng(3806 + year)
    routine = []
    for t in rng.permutation(times):
        if any(abs(t - z) < 24 for z in prior):
            continue
        stamp = datetime.fromtimestamp(int(t) * 3600, UTC)
        routine.append({"stamp": f"{stamp:%Y%m%d%H}", "sector": "routine"})
        prior.append(int(t))
        if len(routine) >= 36:
            break
    rows = wet + routine
    rng.shuffle(rows)
    return rows


def prepare(root: Path) -> None:
    dest = root / "train06"
    (dest / "obs").mkdir(exist_ok=True, parents=True)
    for year in YEARS:
        rows = select(root, year)
        LOG.info(
            "%d %d recent storm %d routine %d 06UTC",
            year,
            len([r for r in rows if "score" in r]),
            len([r for r in rows if "score" not in r]),
            len([r for r in rows if r["stamp"].endswith("06")]),
        )
        doc = dest / "obs" / f"origins-{year}.json"
        if doc.exists() and json.loads(doc.read_text()) != rows:
            raise ValueError("Training calendar changed")
        doc.write_text(json.dumps(rows, indent=2))
        name = f"moorings-{year}.npz"
        shutil.copyfile(root / "obs" / name, dest / "obs" / name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare(p.parse_args().root)
