"""Locate sharp interior boundaries and trace successive steps on saved forecasts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run

LOG = logging.getLogger(__name__)
CUTS = (8, 12, 16)
METHODS = (*run.FORECASTS, "constant")


def stretches(wet: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Rows give length, orientation, wet side, boundary index and first cell.

    Orientation 0 separates neighboring rows. Orientation 1 separates columns.
    The boundary index points to the upper or left cell, wet if side equals 1.
    Runs that touch a domain boundary include only pairs valid on both sides.
    """
    if (
        wet.ndim != 2
        or valid.shape != wet.shape
        or any(v.dtype != bool for v in (wet, valid))
    ):
        raise ValueError("Inconsistent grid")
    pieces = []
    for axis, (x, m) in enumerate(((wet, valid), (wet.T, valid.T))):
        edges = m[:-1] & m[1:] & (x[1:] != x[:-1])
        for side in (0, 1):
            keep = edges & (x[:-1] == side)
            diff = np.diff(
                keep.view("i1"), axis=1, prepend=np.int8(0), append=np.int8(0)
            )
            y, start = np.nonzero(diff == 1)
            end = np.nonzero(diff == -1)[1]
            pieces.append(
                np.column_stack(
                    (
                        end - start,
                        np.full_like(y, axis),
                        np.full_like(y, side),
                        y,
                        start,
                    )
                )
            )
    return np.concatenate(pieces)


def sample(x: np.ndarray, entry: np.ndarray, threshold: int) -> dict:
    n, axis, side, i, j = map(int, entry)
    if (
        axis not in (0, 1)
        or side not in (0, 1)
        or n < 1
        or min(i, j) < 0
        or x.ndim != 2
    ):
        raise ValueError("Unknown line")
    values = (x.T if axis else x)[i : i + 2, j : j + n]
    if values.shape != (2, n) or not np.all(np.isfinite(values)):
        raise ValueError("Boundary outside forecast")
    wet = values[1 - side]
    dry = values[side]
    return {
        "matching": int(np.sum((wet >= threshold) & (dry < threshold))),
        "wet": np.quantile(wet, [0, 0.5, 1]).tolist(),
        "dry": np.quantile(dry, [0, 0.5, 1]).tolist(),
        "jump": np.quantile(wet - dry, [0, 0.5, 1]).tolist(),
    }


def trace(maps: dict, valid: np.ndarray, threshold: int, checks: dict) -> dict:
    out = {}
    for k, x in maps.items():
        v = stretches(x >= threshold, valid)
        measured = [int(v[v[:, 1] == a, 0].max(initial=0)) for a in (0, 1)]
        if measured != checks[k]["frames"][str(threshold)]["axis"]:
            raise ValueError("Saved map and earlier edge lengths differ")
        out[k] = {
            "maximum": max(measured),
            "runs": [int((v[:, 0] >= n).sum()) for n in CUTS],
            "all_crossings": int(v[:, 0].sum()),
        }
        if k != "constant" or not len(v):
            continue
        line = v[v[:, 0].argmax()]
        n, axis, _, idx, start = map(int, line)
        a, b = idx + 1, start + n / 2
        r, c = (b, a) if axis else (a, b)
        lon, lat = ci.grid.transform().transform(
            ci.grid.LEFT + c * ci.grid.SPACING,
            ci.grid.TOP - r * ci.grid.SPACING,
            direction="INVERSE",
        )
        out[k]["line"] = {
            "geometry": line.tolist(),
            "center_lonlat": [lon, lat],
            "comparisons": {s: sample(t, line, threshold) for s, t in maps.items()},
        }
    return out


def process(root: Path, pin: str, trial: str) -> str:
    cv2.setNumThreads(1)
    home, reg, rows = report.load(root, pin)
    report.check_rows(rows)
    case = home.parent / "survival-constant"
    check = archive.read(case / "audit.json", trial)
    valid = np.zeros(ci.SIZE, bool)
    valid[ci.EDGE] = ci.grid.mask()
    records = {}
    for h in run.EXAMPLE:
        maps = report.example(home, reg["method"], h, rows[h], valid)
        source = case / f"{h:02d}.npz"
        row = check["hours"][str(h)]
        if digest(source) != row["example"]:
            raise ValueError("Changed forecast archive")
        extra = np.full(ci.SIZE, run.draw.gen.CLEAR_DBZ, dtype="f")
        with np.load(source, allow_pickle=False) as z:
            if (
                str(z["method"]) != check["method"]
                or int(z["lead"]) != h
                or z["constant"].shape != valid[ci.EDGE].shape
                or z["constant"].dtype != run.grids.TYPE
            ):
                raise ValueError("Unexpected forecast")
            extra[ci.EDGE] = run.grids.unpack("reflectivity", z["constant"])
        if run.fingerprint(extra) != row["maps"]["constant"]["sha"]:
            raise ValueError("Inconsistent decoded grid")
        maps["constant"] = extra
        checks = {**rows[h]["maps"], "constant": row["maps"]["constant"]}
        records[h] = {k: trace(maps, valid, k, checks) for k in (5, 20)}
        LOG.info("Traced F%02d", h)
    return freeze(
        case / "boundaries.json",
        {
            "method": digest(Path(__file__)),
            "parent": pin,
            "candidate": trial,
            "cuts": list(CUTS),
            "results": records,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("parent")
    p.add_argument("trial")
    a = p.parse_args()
    LOG.info("Boundary report %s", process(a.root, a.parent, a.trial))
