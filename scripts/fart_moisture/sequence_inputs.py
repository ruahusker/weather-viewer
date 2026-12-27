"""Prepare issue-time weather for blind verification of multi-hour motion.

The only information needed from a radar for the forecast is its location.
Never read radar values here. Missing scans stay missing. For paired changes
use only cells observed at both times when actually running the later test.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_moisture import archive, inputs
from scripts.fart_moisture.forecasts import PINS, sha

CALENDAR = "8dbc6dd9083a82c25123f937457bb1120d36d120797e223c334936db93fbd634"
LOG = logging.getLogger(__name__)


def inspect(root: Path, site: str, valid: int) -> dict | None:
    path = root / "observed" / site / f"{valid}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        info = json.loads(str(z["meta"]))
    outcome = info["outcome"]
    start, end = map(datetime.fromisoformat, [outcome["start"], outcome["end"]])
    center = start + (end - start) / 2
    if not (
        info["site"] == site
        and info["valid"] == valid
        and start < end
        and abs((center - instant(valid)).total_seconds()) <= 420
        and len(outcome["sha256"]) == 64
    ):
        raise ValueError(f"Invalid verification identity {path}")
    return {"site": site, "path": str(path.resolve()), "scan": outcome["sha256"]}


def build(root: Path) -> None:
    path = root / "design.json"
    if sha(path) != CALENDAR:
        raise ValueError("Unrecognized calendar")
    plan = json.loads(path.read_bytes())
    jobs, seen = [], set()
    for selection in plan["design"]:
        for offset in range(plan["hours"]):
            valid = selection["valid"] + offset
            sites = [
                s
                for name in selection["sites"]
                if (s := inspect(root, name, valid)) is not None
            ]
            for site in sites:
                if site["scan"] in seen:
                    raise ValueError("Duplicated verification volume")
                seen.add(site["scan"])
            for base in plan["leads"]:
                lead = base + offset
                issue = valid - lead
                jobs.append(
                    {
                        "year": instant(valid).year,
                        "valid": valid,
                        "issue": issue,
                        "lead": lead,
                        "base": base,
                        "offset": offset,
                        "sites": sites,
                        "key": f"{issue}-{lead:02d}",
                    }
                )
    if len(jobs) != 1800 or len({j["key"] for j in jobs}) != len(jobs) or not seen:
        raise ValueError("Incorrect or incomplete calendar")
    LOG.info("%d unique scans. %d forecast hours.", len(seen), len(jobs))
    for group, cases in [("main", jobs), ("replication", [])]:
        dest = root / f"{group}.json"
        body = json.dumps(
            {
                "manifest": {p.name: s for p, s in PINS.items()},
                "version": archive.DESIGN,
                "sequences": CALENDAR,
                "cases": cases,
            },
            sort_keys=True,
        )
        if dest.exists() and dest.read_text() != body:
            raise ValueError(f"Calendar changed {dest}")
        if not dest.exists():
            dest.write_text(body)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    build(args.root)
    inputs.freeze(args.root, "main")


if __name__ == "__main__":
    main()
