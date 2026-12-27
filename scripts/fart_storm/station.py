"""Run the frozen FART station forecasters on additional preselected launches only."""

import argparse
import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_storm import cases, physics

LOG = logging.getLogger(__name__)


def run(root: Path, group: str, pin: str) -> str:
    dates = sorted(cases.launches(cases.load(root, group, pin)))
    folder = root / "storm" / group
    folder.mkdir(exist_ok=True, parents=True)
    year = cases.FAMILIES[group]
    if (
        year != 2026
        or set(dates).intersection(issues(year))
        or any(drivers.bounds(t)[0] != 60 for t in dates)
    ):
        raise ValueError("Must be new launches with full upper-air support")
    if digest(root / "drivers.json") != physics.DRIVER:
        raise ValueError("Unexpected core")
    cfg = json.loads((root / "drivers.json").read_bytes())
    method = folder / "stations.json"
    if not method.exists() and any(drivers.archive(root, t).exists() for t in dates):
        raise ValueError("Refuse to replace an existing forecast")
    proof = freeze(
        method,
        {
            "group": group,
            "plan": pin,
            "dates": dates,
            "source": physics.DRIVER,
            "code": digest(Path(__file__)),
            "driver": digest(Path(drivers.__file__)),
        },
    )
    # Reuse the exact reference path. The only change is its independent calendar.
    with patch.object(
        drivers, "issues", return_value=np.asarray(dates, dtype=np.int64)
    ):
        drivers.run(root, [year], cfg["device"], cfg["batch"], 0)
    checks = {}
    for t in dates:
        item = drivers.Driver.load(root, t)
        if item.issue != t or len(item.surface) != 61 or len(item.air) != 61:
            raise ValueError("Incomplete launch")
        checks[str(t)] = physics.source(root, t)
    return freeze(folder / "stations-receipt.json", {"method": proof, "files": checks})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("reserve", "audit"))
    p.add_argument("--plan", required=True)
    args = p.parse_args()
    LOG.info("Stations %s", run(args.root, args.group, args.plan))
