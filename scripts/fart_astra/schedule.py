"""Bind the archived packets to a static schedule before any comparison."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import archive, score
from scripts.fart_astra import runner as r
from scripts.fart_storm import archive as sites
from scripts.fart_storm import cases

PLAN = "e18c65fbc0541cd3a28a83f05622260c4bf5243058f574aa08854536de168083"
CATALOG = "a0a368911218d4107e62677e941795b80c2a0d9a86ca7feeead1b9e0ec50762b"
LOG = logging.getLogger(__name__)


def signed(root: Path, payload: dict) -> str:
    import hashlib
    import json

    data = json.dumps(payload, indent=1, sort_keys=True, allow_nan=False) + "\n"
    pin = hashlib.sha256(data.encode()).hexdigest()
    return r.save(root / f"{pin}.json", payload)


def make(root: Path, pin: str, practice: bool = False) -> str:
    roster = cases.load(root, "reserve", PLAN)
    if tuple(sorted(cases.launches(roster))) != archive.CALENDAR:
        raise ValueError("Calendar mismatch")
    home = root / "unified/qc/astra/batch"
    r.engine(home)
    folder = "test" if practice else "cases"
    issues = (r.PRACTICE,) if practice else archive.CALENDAR
    receipts = f.check(home / folder / "cases.json", pin)["cases"]
    if sorted(map(int, receipts)) != list(issues):
        raise ValueError("Incomplete input set")
    catalog = Path("data/plains/conus/sites.json")
    ids, compact, gauges = score.indices(catalog, CATALOG)
    grid = score.grid.indices()
    if not np.array_equal(grid[grid >= 0], np.arange(r.ACTIVE)):
        raise ValueError("Pixel order")
    pixels = np.flatnonzero(grid >= 0)[compact]
    records = {}
    for t in issues:
        key = str(t)
        case = home / folder / r.stamp(t)
        rec = r.read(case / "receipt.json", receipts[key])
        if (
            rec["packet"] != r.sha(case / "weather.npz")
            or rec["static"]["catalog"] != CATALOG
        ):
            raise ValueError("Observation checksum")
        _, leads, centers = sites.order(roster, archive.CALENDAR[0] if practice else t)
        # Representative cold and warm starts selected by date alone.
        maps = (
            [6, 36, 60]
            if practice or t in (archive.CALENDAR[0], archive.CALENDAR[15])
            else []
        )
        records[key] = {
            "receipt": receipts[key],
            "patches": np.column_stack((leads, centers)).tolist(),
            "maps": maps,
        }
        r.targets(records[key])
    source = Path(r.__file__)
    if (home / "runner.py").exists() and r.sha(home / "runner.py") != r.sha(source):
        raise ValueError("Runner changed")
    shutil.copyfile(source, home / "runner.py")
    return signed(
        home,
        {
            "issues": records,
            "folder": folder,
            "plan": PLAN,
            "program": r.SEAL,
            "runner": r.sha(source),
            "catalog": CATALOG,
            "station_ids": ids.tolist(),
            "gauges": gauges.tolist(),
            "station_pixels": pixels.tolist(),
            "input_index": pin,
            "code": r.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--practice", action="store_true")
    LOG.info("Schedule %s", make(**vars(p.parse_args())))
