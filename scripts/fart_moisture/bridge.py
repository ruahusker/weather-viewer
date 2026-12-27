"""Recreate the 84-hour air-profile transition on F56–60 where applicable.

Run in a separate process with WX_PLAINS_CORE_HOURS=84. Only store the first
predicted balloon launch past F60. No radiosonde after the issue is read by
the forecaster. All weights are frozen across fit, development and test.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.forecast import Forecaster, interpolate_profiles
from pipeline.plains.long_range import LAST, OVERLAP
from pipeline.plains.records import History
from scripts.fart_moisture.forecasts import BASE, sha

LOG = logging.getLogger(__name__)
EXT = BASE.parent / "fart-long-84-v1"
PIN = "ef4bd918b3c3983e0b6af90efbb402b1300816d398468c98aece066997bffabe"


def bounds(issue: int) -> tuple[int, int]:
    right = OVERLAP + 12 - (issue + OVERLAP) % 12
    return min(OVERLAP, right - 6), right


def bridging(job: dict) -> bool:
    return job["lead"] > bounds(job["issue"])[0]


def build(root: Path) -> None:
    from pipeline.plains.coverage import HORIZON

    if HORIZON != LAST or sha(EXT / "manifest.json") != PIN:
        raise ValueError("Wrong extension replay environment")
    for name, digest in json.loads((EXT / "manifest.json").read_bytes())[
        "files"
    ].items():
        if sha(EXT / name) != digest:
            raise ValueError("Incorrect continuation weights")
    model = Forecaster([EXT / f"member-{i}.pt" for i in (1, 2, 3)])
    dest = root / "bridge"
    dest.mkdir(exist_ok=True)
    for group in ("main", "replication"):
        cases = json.loads((root / f"{group}.json").read_bytes())["cases"]
        for year in sorted({j["year"] for j in cases}):
            issues = sorted(
                {j["issue"] for j in cases if j["year"] == year and bridging(j)}
            )
            if not issues:
                continue
            data = History.load((min(issues) - 72) // 12 * 12, max(issues))
            for k in range(0, len(issues), 6):
                batch = issues[k : k + 6]
                w = data.inputs(np.array(batch))
                _, anchors = model.predict(w, np.array([60]))
                profiles = interpolate_profiles(w, anchors)
                for i, issue in enumerate(batch):
                    right = bounds(issue)[1]
                    np.save(dest / f"{issue}.npy", profiles[i, right])
            del data
            LOG.info("%s %d %d extension launches", group, year, len(issues))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    torch.set_num_threads(1)
    build(parser.parse_args().root)
