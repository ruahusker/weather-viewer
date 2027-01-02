"""Pair an already issued FART forecast with completed NCR scans near F01.

The launcher uses a separate fixed radar packet. This verification step
reads only after issuance and labels any early comparison as preliminary.
No change to the training samples, gate results or forecast fields.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from scripts.r38_case_score import frame, observed, score
from scripts.r38_loop import DEFAULT_SHAPE, Maps
from scripts.r38_windows import CENTERS, at_launch, issue_hour

LOG = logging.getLogger(__name__)


def sources(root: Path, stamp: str, asof: int) -> dict:
    issue = issue_hour(stamp)
    valid = (issue + 1) * 3600
    radar = at_launch(root, stamp)
    with np.load(root / "current" / stamp / "launch.npz") as launch:
        if int(launch["issue"]) != issue:
            raise ValueError("Incorrect launch")
        np.testing.assert_array_equal(launch["seconds"], radar.times)
        np.testing.assert_array_equal(launch["radar"], radar.dbz)
    scans = {}
    for site in CENTERS:
        with np.load(root / "ncr" / stamp / f"{site}.npz") as a:
            start, end = int(a["starts"][2]), int(a["ends"][2])
            if not (
                int(a["leads"][2]) == 1
                and valid - 1200 <= start <= end <= min(asof, valid)
            ):
                raise ValueError(f"Missing or mistimed F01 observation at {site}")
            scans[site] = {"start": start, "end": end, "key": str(a["keys"][2])}
    return {"asof": asof, "preliminary": asof < valid, "valid": valid, "scans": scans}


def save(root: Path, stamp: str, case: str, second: str) -> None:
    details = sources(root, stamp, int(datetime.now(UTC).timestamp()))
    reports = []
    for name in (case, second):
        folder = root / "case" / name
        for h in (0, 1):
            with np.load(folder / f"f{h:02}.npz") as data:
                if int(data["issue"]) != issue_hour(stamp) or int(data["hour"]) != h:
                    raise ValueError("Wrong issue")
                if name == second:
                    with np.load(root / "case" / case / f"f{h:02}.npz") as other:
                        np.testing.assert_array_equal(other["dbz"], data["dbz"])
        reports.append(score(root, name, 1, stamp=stamp))
    if reports[0]["box"] != reports[1]["box"]:
        raise ValueError("The F01 methods should be identical")
    folder = root / "case" / case
    dest = root / "motion" / ("observed" + stamp[-2:])
    dest.mkdir(exist_ok=True, parents=True)
    projection = Maps(folder, DEFAULT_SHAPE)
    obs, index, _ = observed(root, folder, 1, stamp=stamp)
    obs.dbz[:, (obs.distance < 24) | (obs.distance > 135)] = -128
    for h in (0, 1):
        z = frame(obs, index, projection.cells, h)
        if not np.isfinite(z).any():
            raise ValueError("No coverage")
        projection.panel(z).save(dest / f"observed-{h:02}.png", compress_level=3)
    (dest / "timing.json").write_text(json.dumps(details, indent=2) + "\n")
    LOG.info(
        "As of %s, %d sites, preliminary %s",
        details["asof"],
        len(details["scans"]),
        details["preliminary"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stamp")
    parser.add_argument("case")
    parser.add_argument("second")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO)
    save(args.root, args.stamp, args.case, args.second)
