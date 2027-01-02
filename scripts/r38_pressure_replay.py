"""Extract display-only ocean isobars from saved FART pressure fields.

There is no inference from the appearance of the rain. A low is eligible
only when the one hPa rise around it closes entirely over valid water.
No forecast or observation files are changed. Screen coordinates use the
identical 520 x 496 projection as the reflectivity panel.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import contourpy
import cv2
import numpy as np
from scipy import ndimage as ndi

from scripts.r38_case_score import check_time
from scripts.r38_loop import CITIES, DEFAULT_SHAPE, SIZE, Maps, pixel

LOG = logging.getLogger(__name__)
SPACING = 2
# Display smoothing only. Roughly 12 km in the California replay.
SIGMA = 6.5
# Require a closed component larger than about 800 square km.
MIN_PIXELS = 250


def pressure_surface(values: np.ndarray, ocean: np.ndarray) -> np.ndarray:
    if values.shape != ocean.shape or ocean.dtype != bool or values.ndim != 2:
        raise ValueError("Wrong map extent")
    valid = ocean & np.isfinite(values)
    if not valid.any() or values[valid].min() < 850 or values[valid].max() > 1100:
        raise ValueError("Expected mean sea level pressure in hPa")
    numer = ndi.gaussian_filter(
        np.where(valid, values, 0).astype(float), SIGMA, mode="constant"
    )
    norm = ndi.gaussian_filter(valid.astype(float), SIGMA, mode="constant")
    return np.divide(
        numer, norm, where=valid & (norm > 0.2), out=np.full_like(numer, np.nan)
    )


def closed_low(p: np.ndarray) -> list | None:
    """Require an observed grid of forecast pressures around the depression."""
    ok = np.isfinite(p)
    work = np.where(ok, p, np.inf)
    local = ok & (work == ndi.minimum_filter(work, size=39))
    # Treat contiguous flat plateaus as a single candidate.
    regions, count = ndi.label(local)
    if not count:
        return None
    starts = ndi.minimum_position(work, regions, range(1, count + 1))
    edge = ~ndi.binary_erosion(ok, structure=np.ones((3, 3), bool), border_value=0)
    for y, x in sorted(starts, key=lambda i: work[i]):
        val = work[y, x]
        area, _ = ndi.label(work < val + 1, structure=np.ones((3, 3), bool))
        component = area == area[y, x]
        if component.sum() < MIN_PIXELS or (edge & component).any():
            continue
        return [int(x), int(y), round(float(val), 1)]
    return None


def line_label(
    vertices: np.ndarray, taken: list[tuple], sea: np.ndarray
) -> list | None:
    """Protect the pressure marker, coast, map edges and existing city labels."""
    if len(vertices) < 65:
        return None
    h, w = sea.shape
    for j in (0.47, 0.64, 0.29, 0.82, 0.16, 0.06, 0.93):
        i = int(j * len(vertices))
        x, y = vertices[i].round().astype(int)
        if x < 27 or x >= w - 27 or y < 16 or y >= h - 16:
            continue
        if not sea[y - 10 : y + 11, x - 23 : x + 24].all():
            continue
        if any(abs(x - a) < 62 and abs(y - b) < 37 for a, b in taken):
            continue
        taken.append((x, y))
        return [int(x), int(y)]
    return None


def contours(p: np.ndarray) -> dict:
    low = closed_low(p)
    taken = [pixel(x, y) for x, y, _ in CITIES]
    if low is not None:
        x, y, _ = low
        taken.extend(((x, y), (x, y + 21)))
    domain = np.isfinite(p)
    generator = contourpy.contour_generator(
        z=np.ma.masked_invalid(p), corner_mask=False
    )
    lines = []
    start = SPACING * int(np.ceil(np.nanmin(p) / SPACING))
    for level in range(start, int(np.nanmax(p)) + 1, SPACING):
        segments = sorted(generator.lines(level), key=len, reverse=True)
        marked = False
        for pts in segments:
            if len(pts) < 18:
                continue
            label = None if marked else line_label(pts, taken, domain)
            marked |= label is not None
            # Preserve curvature with sub-pixel simplification.
            path = cv2.approxPolyDP(pts.astype("f"), 0.38, False).reshape(-1, 2)
            lines.append(
                [level, label, (path * 10).round().astype(int).ravel().tolist()]
            )
    return {"low": low, "lines": lines}


def build(root: Path, dest: Path, stamp: str, cases: list[str]) -> None:
    """Confirm that every displayed r38 variant used the same surface pressure."""
    if not cases:
        raise ValueError("Missing pressure inputs")
    records = []
    source = None
    last = -1
    for name in cases:
        meta = json.loads((root / "motion" / name / "case.json").read_text())
        origin = datetime.fromisoformat(meta["issue"])
        if (
            origin.utcoffset() is None
            or origin.utcoffset().total_seconds()
            or origin.strftime("%Y%m%d%H%M%S") != stamp + "0000"
            or not 1 <= meta["last"] <= 18
        ):
            raise ValueError("Wrong launch")
        folder = root / "case" / meta["candidate"]
        with np.load(folder / "domain.npz") as z:
            xy = np.stack([z["x"], z["y"]])
        if records:
            np.testing.assert_array_equal(xy, source)
            if meta["last"] != last:
                raise ValueError("Unequal leads")
        else:
            source = xy
            last = meta["last"]
        records.append(folder)
    projection = Maps(records[0], DEFAULT_SHAPE)
    wet = projection.inner & ~projection.land
    frames = []
    for h in range(last + 1):
        base = None
        for i, folder in enumerate(records):
            with np.load(folder / f"f{h:02}.npz") as data:
                check_time(data, stamp, h)
                pressure = data["pressure"]
            if i:
                np.testing.assert_array_equal(pressure, base)
            else:
                base = pressure
        if base is None or base.shape != (projection.cells,):
            raise ValueError("Misaligned pressure")
        p = pressure_surface(base[projection.k], wet)
        frames.append(contours(p))
    dest.mkdir(exist_ok=True, parents=True)
    out = {
        "issue": stamp,
        "size": list(SIZE),
        "spacing": SPACING,
        "frames": frames,
        "folders": cases,
    }
    path = dest / (stamp + ".json")
    path.write_text(json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    LOG.info(
        "%s verified %d variants and %d frames. Closed lows at leads %s",
        stamp,
        len(cases),
        len(frames),
        [h for h, f in enumerate(frames) if f["low"]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cv2.setNumThreads(1)
    for key, target in (
        ("replays", "2027010108"),
        ("current", "2027010123"),
        ("midnight", "2027010200"),
        ("one", "2027010201"),
    ):
        groups = json.loads((args.root / "browser" / (key + ".json")).read_text())
        if isinstance(groups, dict):
            groups = groups["experiments"]
        build(args.root, args.out, target, [entry["folder"] for entry in groups])
