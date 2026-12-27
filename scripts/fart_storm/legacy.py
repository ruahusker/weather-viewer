"""Register a stricter sensitivity subset before opening any independent radar.

The frozen generator used an older primary radar library for verification.
Conservatively exclude every nearby scan opportunity in that library, even
when a scan was not selected for the generator test. Never read echo values.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from pipeline.plains.archive import ROOT
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import calendar as past
from scripts.fart_storm import cases

LOG = logging.getLogger(__name__)


def calendar(directory: Path) -> tuple[dict, dict]:
    hours = defaultdict(set)
    exact = defaultdict(set)
    for file in sorted(directory.glob("2026*.npz")):
        with np.load(file, allow_pickle=False) as z:
            site = str(z["site"])
            valid = z["times"][:, 0]
        if site not in past.old.SITES or not np.isin(valid % 3600, (0, 2400)).all():
            raise ValueError("Unexpected clock keys")
        for t in valid:
            # Include both adjacent hours for the older HH:40 entries.
            hours[int(t // 3600)].add(site)
            hours[int((t + 3599) // 3600)].add(site)
            if not t % 3600:
                exact[int(t // 3600)].add(site)
    if not hours:
        raise ValueError("No metadata found")
    return dict(hours), dict(exact)


def subset(hours: dict, hourly: dict, info: dict) -> dict:
    retained = []
    exact = 0
    for e in info["cases"]:
        start = e["issue"] + e["lead"]
        exact += sum(
            int(s in hourly.get(t, set()))
            for s in e["sites"]
            for t in range(start, start + 3)
        )
        blocked = past.avoid(hours, start)
        retained.extend(
            [s, e["issue"], e["lead"]] for s in e["sites"] if s not in blocked
        )
    return {
        "retained": retained,
        "direct": exact,
        "hours": len(hours),
        "keys": sum(len(ss) for ss in hours.values()),
        "sites": len(set().union(*hours.values())),
        "spacing": past.SPACING,
        "pad": past.LOCAL,
    }


def run(root: Path, pin: str) -> None:
    info = cases.load(root, "reserve", pin)
    if (root / "storm/reserve/labels").exists():
        raise ValueError("Do this before opening observations")
    data = subset(*calendar(ROOT / "radar_archive"), info)
    checksum = freeze(
        root / "storm/rosters/legacy.json",
        {"plan": pin, "code": digest(Path(__file__)), **data},
    )
    LOG.info(
        "Overlap %d, retained %d triples, %s",
        data["direct"],
        len(data["retained"]),
        checksum,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--plan", required=True)
    a = p.parse_args()
    run(a.root, a.plan)
