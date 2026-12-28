"""Separate daily observation values from the post-forecast list of sample locations."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.daily_reports import FIELDS
from scripts.fart_agent import files as f
from scripts.fart_astra import archive, verify
from scripts.fart_astra import daily_extract as ex
from scripts.fart_astra import runner as r
from scripts.fart_moisture.rain_calendar import adjusted

LOG = logging.getLogger(__name__)
TABLE = Path("data/plains/conus/snow_archive/daily-2026.npy")
PIN = "4d578725206429f078eb8eb5ef2c60a6328c9b6f971aa342ab52863b5e56d1d3"


def observations() -> np.ndarray:
    if f.hash_file(TABLE) != PIN:
        raise ValueError("Daily table changed")
    d = np.load(TABLE, allow_pickle=False, mmap_mode="r")
    if d.ndim != 1 or d.dtype != FIELDS or np.any(np.diff(d["valid"]) < 0):
        raise ValueError("Daily table changed format")
    return d


def select(rows: np.ndarray, t: int) -> np.ndarray:
    a, b = np.searchsorted(rows["valid"], [t + 24, t + 61])
    x = rows[a:b]
    if not len(x) or len(x) != len(np.unique(x[["id", "valid"]])):
        raise ValueError("Missing or duplicated interval")
    if (
        not np.isfinite(x["water"]).all()
        or np.isinf(x["snow"]).any()
        or np.any(x["water"] < 0)
        or np.any(x["snow"] < 0)
    ):
        raise ValueError("Invalid gauge")
    return x


def coordinates(x: np.ndarray, t: int) -> dict:
    y, c = adjusted(x)
    lead = x["valid"] - t
    if min(lead) < 24 or max(lead) > 60:
        raise ValueError("Outside verification interval")
    return {
        "lead": lead.astype("i2"),
        "pixel": np.ravel_multi_index((y, c), r.SHAPE).astype("i4"),
    }


def plan(j: Path) -> str:
    root, rec, work = verify.locked(j, ex.ARCHIVE)
    dest = root / "daily"
    where = dest / "locations"
    where.mkdir(exist_ok=True, parents=True)
    rows = observations()
    dates = {}
    for t in archive.CALENDAR:
        key = str(t)
        if key not in work["issues"] or key not in rec["records"]:
            raise ValueError("Issue mismatch")
        if t + 24 > rows["valid"][-1]:
            dates[key] = {"n": 0, "reason": "archive ended before F24"}
            continue
        samples = select(rows, t)
        sig = f.arrays(where / f"{t}.npz", coordinates(samples, t))
        original = rec["records"][key]
        dates[key] = {
            "locations": sig,
            "n": len(samples),
            "decision": original["decision"],
            **{m: original[m]["receipt"] for m in ex.MODES},
        }
    return f.record(
        dest / "plan.json",
        {
            "table": PIN,
            "archive": ex.ARCHIVE,
            "spec": rec["spec"],
            "calendar": f.hash_file(Path(__file__)),
            "extract": f.hash_file(Path(ex.__file__)),
            "issues": dates,
        },
    )


def load(j: Path, sig: str) -> tuple:
    root, rec, work = verify.locked(j, ex.ARCHIVE)
    home = root / "daily"
    task = f.check(home / "plan.json", sig)
    if (
        task["table"] != PIN
        or task["archive"] != ex.ARCHIVE
        or task["spec"] != rec["spec"]
        or task["calendar"] != f.hash_file(Path(__file__))
        or task["extract"] != f.hash_file(Path(ex.__file__))
        or tuple(sorted(map(int, task["issues"]))) != archive.CALENDAR
    ):
        raise ValueError("Changed daily evaluation")
    return home, task, work


def positions(home: Path, task: dict, t: int) -> tuple:
    path = home / "locations" / f"{t}.npz"
    point = task["issues"][str(t)]
    if f.hash_file(path) != point["locations"]:
        raise ValueError("Wrong locations")
    a, b = ex.positions(path, r.SHAPE)
    if len(a) != point["n"]:
        raise ValueError("Wrong report count")
    return a, b


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Calendar %s", plan(p.parse_args().root))
