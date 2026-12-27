"""Freeze all planned forecast launches for the second motion test.

This step can run while primary Level II volumes are still arriving. It does
not open the directory with the verifying scans, even for quality metadata.
Each site's coordinates come from the fixed table of antenna locations.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from pipeline.plains import extended_grid as grid
from pipeline.plains.observations import instant
from pipeline.plains.storm_spatial import ANTENNAS
from scripts.fart_moisture import archive, inputs
from scripts.fart_moisture.environment import STRIDE
from scripts.fart_moisture.forecasts import PINS, sha

CALENDAR = "d0aafedf62de58954ffa65959289b398e260190bbdfc26bee923e18af9351106"
LOG = logging.getLogger(__name__)


def center(site: str) -> tuple[int, int]:
    """Align the pressure patch with the five-cell national sampling grid."""
    x, y = grid.transform().transform(*ANTENNAS[site])
    return tuple(
        int(t / grid.SPACING) // STRIDE * STRIDE + STRIDE // 2
        for t in (grid.TOP - y, x - grid.LEFT)
    )


def roster(root: Path) -> list[dict]:
    path = root / "design.json"
    if sha(path) != CALENDAR:
        raise ValueError("Unexpected calendar")
    plan = json.loads(path.read_bytes())
    jobs = []
    for w in plan["design"]:
        if len(set(w["sites"])) != 10 or not set(w["sites"]).issubset(ANTENNAS):
            raise ValueError("Missing antenna location")
        if instant(w["valid"]).isoformat() != w["utc"]:
            raise ValueError("Disagreement in calendar time")
        for base in plan["leads"]:
            issue = w["valid"] - base
            for offset in range(plan["hours"]):
                valid = w["valid"] + offset
                lead = valid - issue
                jobs.append(
                    {
                        "year": instant(valid).year,
                        "valid": valid,
                        "issue": issue,
                        "lead": lead,
                        "base": base,
                        "offset": offset,
                        "sites": [{"site": s} for s in w["sites"]],
                        "key": f"{issue}-{lead:02d}",
                    }
                )
    if (
        len(jobs) != 1800
        or len({j["key"] for j in jobs}) != 1800
        or {j["year"] for j in jobs} != {2026}
    ):
        raise ValueError("Incomplete forecast roster")
    return jobs


def save(root: Path) -> None:
    jobs = roster(root)
    for name, cases in [("main", jobs), ("replication", [])]:
        content = json.dumps(
            {
                "manifest": {p.name: s for p, s in PINS.items()},
                "version": archive.DESIGN,
                "sequences": CALENDAR,
                "cases": cases,
            },
            sort_keys=True,
        )
        path = root / f"{name}.json"
        if path.exists() and path.read_text() != content:
            raise ValueError("Existing trial is different")
        if not path.exists():
            path.write_text(content)
    LOG.info(
        "%d hours, %d launches, %d patches",
        len(jobs),
        len({j["issue"] for j in jobs}),
        sum(len(j["sites"]) for j in jobs),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    save(root)
    inputs.freeze(root, "main")
