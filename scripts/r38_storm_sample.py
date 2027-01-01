"""Supplement *training only* with observed wet Pacific storm starts.

The evaluation calendar stays unchanged. Selection is by the raw radar
mosaic already present at launch, before reading a single target scan.
Use separate rankings for the California and Northwest sectors so a
few long Northwest storm sequences cannot monopolize the sample.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains.archive import ROOT
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
YEARS = (2021, 2022, 2023, 2024)


def select(root: Path, year: int, n: int = 72) -> list[dict]:
    """Do not select a storm within 24 hours of another training launch."""
    if year not in YEARS:
        raise ValueError("Extra starts are restricted to 2021–24")
    known = json.loads((root / "obs" / f"origins-{year}.json").read_text())
    claimed = [issue_hour(k["stamp"]) for k in known]
    times, scores = score_launch(year, offtime=False)
    with np.load(ROOT / "goes_v2" / f"goes_v2_{year}_12h.npz") as f:
        present = np.isin(times, f["hours"])
    return pick(times, scores, present, claimed, n)


def score_launch(year: int, *, offtime: bool) -> tuple[np.ndarray, np.ndarray]:
    """A launch-time radar screen, independent of all later measurements."""
    if year not in YEARS:
        raise ValueError("Only training seasons")
    lat, lon = NeuralAtmosV2Grid().latlon()
    coast = np.interp(
        lat,
        [29, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 45, 48, 50],
        [
            -114.8,
            -116.8,
            -117.4,
            -118.7,
            -120.7,
            -121.7,
            -122.2,
            -123,
            -123.7,
            -124.1,
            -124.1,
            -124.4,
            -124,
            -124.5,
            -125,
        ],
    )
    ocean = (lon >= coast - 1.9) & (lon < coast - 0.10) & (lat > 31.0) & (lat < 49.0)
    zones = [ocean & (lat < 39.5), ocean & (lat >= 39.5)]
    with np.load(ROOT / "f00_refl_v2" / f"f00_refl_v2_{year}_6h.npz") as f:
        times = f["hours"]
        start = issue_hour(f"{year}010100")
        stop = issue_hour(f"{year + 1}010100")
        ok = (
            (times % 12 == (6 if offtime else 0))
            & (times >= start + 48)
            & (times + 18 < stop)
        )
        times = times[ok]
        dbz = (f["data"][ok, 0].astype("f") - 1) * float(f["dbz_step"]) + float(
            f["dbz_min"]
        )
    scores = []
    for mask in zones:
        rain = dbz[:, mask]
        # Rank by area first with an extra weight on stronger returns.
        scores.append((rain >= 20).sum(1) + 3 * (rain >= 35).sum(1))
    return times, np.array(scores)


def pick(
    times: np.ndarray,
    scores: np.ndarray,
    present: np.ndarray,
    claimed: list[int],
    n: int,
) -> list[dict]:
    """Alternate sectors in descending order of observed coverage."""
    order = np.argsort(-scores, axis=1, kind="stable")
    result = []
    for rank in range(len(times)):
        for j in (0, 1):
            k = order[j, rank]
            t = int(times[k])
            if (
                not present[k]
                or scores[j, k] < 4
                or any(abs(t - prev) < 24 for prev in claimed)
            ):
                continue
            stamp = datetime.fromtimestamp(t * 3600, UTC)
            result.append(
                {
                    "stamp": f"{stamp:%Y%m%d%H}",
                    "sector": ("south", "north")[j],
                    "score": int(scores[j, k]),
                }
            )
            claimed.append(t)
            if len(result) >= n:
                return result
    return result


def prepare(root: Path) -> None:
    dest = root / "storms" / "obs"
    dest.mkdir(exist_ok=True, parents=True)
    for year in YEARS:
        rows = select(root, year)
        path = dest / f"origins-{year}.json"
        if path.exists() and json.loads(path.read_text()) != rows:
            raise ValueError("Another supplementary dataset exists here")
        path.write_text(json.dumps(rows, indent=2))
        LOG.info(
            "%s starts %d southern %d highest %s",
            year,
            len(rows),
            sum(x["sector"] == "south" for x in rows),
            rows[:2],
        )
        shutil.copyfile(
            root / "obs" / f"moorings-{year}.npz", dest / f"moorings-{year}.npz"
        )
    shutil.copyfile(root / "obs/cyclone-low.pt", dest / "cyclone-low.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    prepare(parser.parse_args().root)
