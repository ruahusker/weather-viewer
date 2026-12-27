"""Cache launch observations needed to project historical forecasts, no outcomes."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.records import History, Window

LOG = logging.getLogger(__name__)


def freeze(root: Path, group: str) -> None:
    output = root / "launch"
    output.mkdir(exist_ok=True)
    plan = json.loads((root / f"{group}.json").read_bytes())["cases"]
    for year in sorted({j["year"] for j in plan}):
        hours = sorted({j["issue"] for j in plan if j["year"] == year})
        missing = [t for t in hours if not (output / f"{t}.npz").is_file()]
        if not missing:
            continue
        history = History.load((missing[0] - 72) // 12 * 12, missing[-1])
        for t in missing:
            path = output / f"{t}.npz"
            window = history.inputs(np.array([t]))
            with path.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    hour=t,
                    wet=window.surface[0, 0, :, 12:16],
                    upper=window.upper[:, :1],
                )
            path.with_suffix(".part").replace(path)
        del history
        LOG.info("Saved %d %s launches from %d", len(missing), group, year)


def restore(root: Path, hour: int) -> Window:
    with np.load(root / "launch" / f"{hour}.npz") as f:
        if int(f["hour"]) != hour:
            raise ValueError("Mismatched launch time")
        surface = np.full((1, 1, len(f["wet"]), 16), np.nan, np.float32)
        surface[0, 0, :, 12:16] = f["wet"]
        return Window(np.array([hour]), surface, f["upper"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    for name in ("main", "replication"):
        freeze(args.root, name)
