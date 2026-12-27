"""Forecast roster and issue metadata for the FART echo lifetime check.

The forecast jobs start with a forecast lead and end two hours later.
Only the last lead is needed to recreate all three hours from one launch.
No radar outcome path is required to make a forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from scripts.fart_lifetime import calendar as cal
from scripts.fart_moisture.storm_holdout import sha

LOG = logging.getLogger(__name__)
LOCK = "cf5ce68234b5e69f0b85b1d855171f7f5d191dae8c8ad5ffb4efa46f2115ac78"
PER_DATE = 7
N = cal.SIZE * cal.SITES * PER_DATE
FRAMES = N * cal.HOURS
OBS = cal.SIZE * cal.SITES * cal.HOURS


def days(root: Path) -> list[dict]:
    path = root / "design.json"
    if sha(path) != LOCK:
        raise ValueError("Wrong echo calendar")
    records = json.loads(path.read_bytes())["design"]
    cal.validate(records)
    return records


def jobs(root: Path) -> list[dict]:
    result = []
    for w in days(root):
        for h in (*cal.PRIMARY, *w["additional"]):
            stamp = w["valid"]
            launch = stamp - h
            result.append(
                {
                    "key": f"{launch}-{h + 2:02d}",
                    "issue": launch,
                    "base": h,
                    "year": 2026,
                    "lead": h + 2,
                    "valid": stamp + 2,
                    "offset": 2,
                    "primary": h in cal.PRIMARY,
                    "sites": [{"site": s} for s in w["sites"]],
                }
            )
    if len(result) != cal.SIZE * PER_DATE or len({j["key"] for j in result}) != len(
        result
    ):
        raise ValueError("Duplicate launch and lead")
    return result


def order(root: Path) -> list[tuple[str, dict, int]]:
    plan = sorted(
        ((s["site"], j, 3) for j in jobs(root) for s in j["sites"]),
        key=lambda p: (p[0], p[1]["issue"], p[1]["lead"]),
    )
    keys = {(s, j["issue"], j["lead"] - k) for s, j, n in plan for k in range(n)}
    if len(plan) != N or len(keys) != FRAMES:
        raise ValueError("Repeated comparison")
    return plan


def freeze(root: Path) -> None:
    from scripts.fart_moisture import archive, inputs
    from scripts.fart_moisture.forecasts import PINS

    entries = jobs(root)
    for name, cases in (("main", entries), ("replication", [])):
        path = root / (name + ".json")
        data = json.dumps(
            {
                "manifest": {p.name: s for p, s in PINS.items()},
                "version": archive.DESIGN,
                "cases": cases,
                "calendar": LOCK,
            },
            sort_keys=True,
        )
        if not path.exists():
            with path.open("x") as f:
                f.write(data)
        if path.read_text() != data:
            raise ValueError("Changed station forecast schedule")
    LOG.info("Preparing %d launches and %d three-hour site forecasts", len(entries), N)
    inputs.freeze(root, "main")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    freeze(parser.parse_args().root)
