"""Locate continental forecast revisions by launch coverage and geography.

This summarizes forecast behavior only on saved leads. The original land mask
and launch measurement support are never consulted to revise or limit a map.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run

LOG = logging.getLogger(__name__)
KEYS = ("inside_covered", "inside_uncovered", "outside_covered", "outside_uncovered")
METRICS = (
    "cells",
    "old5",
    "new5",
    "old20",
    "new20",
    "add20",
    "drop20",
    "old35",
    "new35",
    "add5",
    "drop5",
)


def groups(area: np.ndarray, land: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    """Codes one through four are disjoint. Zero is out of domain."""
    if (
        any(z.dtype != bool or z.shape != area.shape for z in (area, land, coverage))
        or (land & ~area).any()
    ):
        raise ValueError("Invalid footprint")
    return np.where(area, 1 + 2 * (~land) + (~coverage), 0).astype("u1")


def tally(old: np.ndarray, new: np.ndarray, g: np.ndarray) -> np.ndarray:
    if (
        old.shape != g.shape
        or new.shape != g.shape
        or g.dtype != np.uint8
        or g.max() > len(KEYS)
        or not np.isfinite(old).all()
        or not np.isfinite(new).all()
    ):
        raise ValueError("Invalid regional inputs")
    a, b = old >= 20, new >= 20
    c, d = old >= 5, new >= 5
    events = (g > 0, c, d, a, b, b & ~a, a & ~b, old >= 35, new >= 35, d & ~c, c & ~d)
    table = np.stack(
        [np.bincount(g[use], minlength=len(KEYS) + 1) for use in events], axis=1
    )
    if (
        table[0].any()
        or np.any((old >= 35) != (new >= 35))
        or np.any(old[old >= 35] != new[old >= 35])
    ):
        raise ValueError("Core values or coverage changed")
    return table[1:]


def run_report(root: Path, pin: str) -> str:
    cv2.setNumThreads(1)
    folder, item, rows = report.load(root, pin)
    report.check_rows(rows)
    area = np.zeros(ci.SIZE, bool)
    area[ci.EDGE] = ci.grid.mask()
    land = np.zeros_like(area)
    land[ci.EDGE][ci.grid.INNER] = ci.grid.core.mask()
    radar, setup = run.radar.build(root, run.RADAR)
    if any(item["launch"][k] != v for k, v in setup.items()):
        raise ValueError("Launch sensor coverage changed")
    coverage = (radar[..., 0] > 0).repeat(ci.STEP, 0).repeat(ci.STEP, 1)
    codes = groups(area, land, coverage)
    if set(np.unique(codes)) != {0, 1, 2, 3, 4}:
        raise ValueError("Missing continental subregion")
    output = {
        "receipt": pin,
        "code": digest(Path(__file__)),
        "regions": list(KEYS),
        "zones": run.fingerprint(codes),
        "measures": list(METRICS),
        "results": {},
    }
    for h in run.EXAMPLE:
        maps = report.example(folder, item["method"], h, rows[h], area)
        baseline = maps["original"]
        table = {}
        for k, x in maps.items():
            counts = tally(baseline, x, codes)
            ref = rows[h]["maps"][k]
            total = dict(zip(METRICS, counts.sum(0), strict=True))
            if (
                total["new20"] != ref["frames"]["20"]["area"]
                or total["new5"] != ref["frames"]["5"]["area"]
                or total["add20"] != ref["up20"]
                or total["add20"] + total["drop20"] != ref["changed20"]
                or total["add5"] != ref["new5"]
            ):
                raise ValueError("Regional and complete forecasts disagree")
            table[k] = counts.tolist()
        output["results"][str(h)] = table
        del maps, x, baseline
    return freeze(folder / "regions.json", output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    args = p.parse_args()
    LOG.info("Footprints %s", run_report(args.root, args.pin))
