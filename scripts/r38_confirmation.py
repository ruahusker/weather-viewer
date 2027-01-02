"""Freeze a separate confirmation schedule for a *new* Pacific method.

Keep the completed r38 comparison intact. All F-1 through F18 single-radar
times here must be outside those 2026 sequences. Neighboring days can still
share a synoptic system. Select by the clock and lagged buoy pressure only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_obs
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
PREVIOUS = "72b4d4a1733d39c6dd97ed9b5aff9169f0d57d418057002c40427cf25f606464"


def calendar(moorings: Path, previous: Path) -> list[dict]:
    contents = previous.read_bytes()
    if hashlib.sha256(contents).hexdigest() != PREVIOUS:
        raise ValueError("Wrong prior calendar")
    prior = np.asarray([issue_hour(a["stamp"]) for a in json.loads(contents)])
    with np.load(moorings) as v:
        if list(v["stations"]) != list(pacific_obs.SITES):
            raise ValueError("Station sequence mismatch")
        p = v["obs"][:, :, 0]
        first = int(v["first"])
    if first != issue_hour("2026010100"):
        raise ValueError("Unexpected pressure archive")
    rows = []
    for i, j in enumerate(range(72, len(p) - 18, 48)):
        if np.min(np.abs(first + j - prior)) < 24:
            raise ValueError("Overlap with first test")
        low = bool(
            np.any((p[j - 1] < 1005) | ((p[j - 1] < 1012) & (p[j - 7] - p[j - 1] >= 4)))
        )
        if i % 3 == 0 or low:
            launch = datetime.fromtimestamp((first + j) * 3600, UTC)
            rows.append(
                {"stamp": f"{launch:%Y%m%d%H}", "low": low, "calendar": i % 3 == 0}
            )
    return rows


def freeze(root: Path) -> None:
    old = root / "ncr/origins-2026.json"
    moorings = root / "obs/moorings-2026.npz"
    dest = root / "confirmation/obs"
    dest.mkdir(parents=True, exist_ok=True)
    schedule = dest / "origins-2026.json"
    rows = calendar(moorings, old)
    raw = json.dumps(rows, indent=2).encode()
    if schedule.exists() and schedule.read_bytes() != raw:
        raise ValueError("Comparison schedule was already fixed")
    if not schedule.exists():
        schedule.write_bytes(raw)
        shutil.copyfile(moorings, dest / moorings.name)
    LOG.info(
        "%d starts, %d lows, %s",
        len(rows),
        sum(r["low"] for r in rows),
        hashlib.sha256(raw).hexdigest(),
    )


def trim(root: Path) -> None:
    """Physically separate issue pairs from the later verification volumes."""
    source = root / "confirmation/ncr"
    dest = root / "confirmation/initial/ncr"
    count = 0
    for f in sorted(source.glob("??????????/???.npz")):
        out = dest / f.parent.name / f.name
        if out.exists():
            continue
        with np.load(f, allow_pickle=False) as a:
            if int(a["issue"]) != issue_hour(f.parent.name) or list(a["leads"][:2]) != [
                -1,
                0,
            ]:
                raise ValueError("Issue clock mismatch")
            packet = {
                k: a[k][:2]
                for k in ("leads", "dbz", "keys", "starts", "ends", "ceiling")
            }
            packet.update(coords=a["coords"], issue=a["issue"], last=0)
        out.parent.mkdir(exist_ok=True, parents=True)
        temp = out.with_suffix(".tmp.npz")
        np.savez_compressed(temp, **packet)
        temp.replace(out)
        count += 1
    LOG.info("%d additional launch-only radar pairs", count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--initial", action="store_true")
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    freeze(args.root)
    if args.initial:
        trim(args.root)
