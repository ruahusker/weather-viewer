"""Verify short-lived extrapolations with later, independently measured scans.

Assess the same locations for both the motion forecast and a stationary
image. Aggregate over valid pairs and exclude the outer part of each isolated
radar tile, where observing a later storm says little about a local motion
estimate without an upwind radar. Report the actual common coverage.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely
from pyproj import Geod

from .cloud_cases import DIRECTORY, MOMENTS
from .coverage import NATIONAL
from .domain import footprint, mask
from .motion import Nowcast, Scene, projected, velocity
from .radar_history import HALF, STEP, TILES
from .sensors import CORE

LOG = logging.getLogger(__name__)
THRESHOLDS = (20, 35)
LEADS = (1, 2, 3)
TEST_AREA = "the Lower 48" if NATIONAL else "Nebraska, Iowa, Kansas and Missouri"


@lru_cache(maxsize=32)
def reach(lon: float, lat: float) -> np.ndarray:
    """Distance from radar 15–141 km, intersected with the actual state polygons."""
    x = np.arange(-HALF, HALF) + 0.5
    east, north = np.meshgrid(x, -x)
    radius = np.hypot(east, north)
    azimuth = np.degrees(np.arctan2(east, north))
    x, y, _ = Geod(ellps="WGS84").fwd(
        np.full_like(radius, lon), np.full_like(radius, lat), azimuth, radius * STEP * 1000
    )
    return (radius > 5) & (radius < 47) & shapely.intersects_xy(footprint(), x, y)


def radar_cases(first: int, end: int) -> Iterator[tuple]:
    for path in sorted(TILES.glob("*.npz")):
        day = int(datetime.strptime(path.name[:8], "%Y%m%d").replace(tzinfo=UTC).timestamp())
        if day >= end or day + 86400 < first:
            continue
        with np.load(path, allow_pickle=False) as src:
            t = src["times"]
            if len(t) < 3:
                continue
            if np.any(t[:, 2] > t[:, 0]) or np.any(t[:, 1] > t[:, 2]) or np.any(t[:, 0] - t[:, 1] > 900):
                raise ValueError(f"Invalid scan times in {path.name}")
            observed = src["dbz"].astype(np.float32)
            inside = reach(*src["coords"])
            by_time = dict(zip(t[:, 0], observed))
            for j in range(1, len(t) - 1):
                init = t[j, 0]
                span = (t[j, 1] - t[j - 1, 1]) / 60
                if t[j - 1, 0] != init - 1200 or not 10 <= span <= 32 or init < first or init >= end:
                    continue
                truth = {
                    h: by_time[init + h * 3600]
                    for h in LEADS
                    if init + h * 3600 in by_time and init + h * 3600 < end
                }
                if truth and inside.any():
                    yield observed[j - 1], observed[j], span, truth, inside


def cloud_cases(first: int, end: int) -> Iterator[tuple[Scene, Scene, np.ndarray]]:
    for path in sorted(DIRECTORY.glob("*.npz")):
        init = int(datetime.strptime(path.stem, "%Y%m%d%H").replace(tzinfo=UTC).timestamp())
        if init < first or init + 10800 >= end:
            continue
        with np.load(path, allow_pickle=False) as src:
            stamps = src["stamps"]
            age = init + np.array([m * 60 for m, _ in MOMENTS]) - stamps
            if int(src["nominal"]) != init or np.any(age < 0) or np.any(age > 1200):
                raise ValueError(f"Invalid ABI time in {path.name}")
            abi = src["data"].astype(np.float32)
            pair = []
            for i in (0, 2):
                meta = {
                    "time": datetime.fromtimestamp(init, UTC).isoformat(),
                    "coverage": 0.0,
                    "goes": {"end": datetime.fromtimestamp(stamps[i], UTC).isoformat()},
                }
                pair.append(Scene(np.empty(0), abi[i : i + 2], meta))
            yield pair[0], pair[1], abi[4:]


def echo_counts(forecast: np.ndarray, observation: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Matched pixel hits and unions plus 33 km neighborhood fraction totals."""
    out = []
    for threshold in THRESHOLDS:
        a = (forecast >= threshold) & eligible
        b = (observation >= threshold) & eligible
        x = cv2.blur(a.astype(np.float32), (11, 11))
        y = cv2.blur(b.astype(np.float32), (11, 11))
        out.append(
            [
                (a & b).sum(),
                (a | b).sum(),
                a.sum(),
                b.sum(),
                2 * (x * y)[eligible].sum(),
                (x * x + y * y)[eligible].sum(),
            ]
        )
    return np.array(out)


def ratio(a: float, b: float) -> float | None:
    return round(float(a / b), 5) if b > 0 else None


def echo_scores(counts: np.ndarray) -> dict:
    result = {}
    for threshold, row in zip(THRESHOLDS, counts):
        hits, union, issued, observed, product, magnitude = row
        result[str(threshold)] = {
            "csi": ratio(hits, union),
            "fss": ratio(product, magnitude),
            "events": int(observed),
            "forecast_frequency_ratio": ratio(issued, observed),
        }
    return result


def radar(first: int, end: int, tracking: Path | None = None, selection: bool = False) -> dict:
    """Use individual radar scans so no multi-sensor adjustment can enter the test."""
    from .release import digest
    from .tracking import EchoState, Refinement

    tracker = Refinement.load(tracking) if tracking else None
    if tracker is not None:
        if first < stamp(f"{max(tracker.info['years']) + 1}-01-01"):
            raise ValueError("NEXRAD verification overlaps echo training")
        if not selection and first < stamp(tracker.info["windows"]["selection"][1]):
            raise ValueError("NEXRAD verification overlaps echo selection")
    selected = (LEADS if selection else tracker.info["selected"]) if tracker else []
    scores = np.zeros((3, 3, len(THRESHOLDS), 6), np.float64)
    tally = np.zeros((3, 4), np.int64)
    for previous, current, span, observations, inside in radar_cases(first, end):
        flow = velocity(previous, current, True, span, width=45, smoothing=11.0)
        scene = EchoState(previous, current, flow, span) if selected else None
        for h, actual in observations.items():
            raw = projected(current, flow, h)
            new = tracker.predict(scene, h) if h in selected else raw
            possible = inside & np.isfinite(current) & np.isfinite(actual)
            covered = possible & np.isfinite(raw)
            valid = covered & np.isfinite(new)
            tally[h - 1] += [1, valid.sum(), possible.sum(), covered.sum()]
            for i, f in enumerate((new, current, raw)):
                scores[h - 1, i] += echo_counts(f, actual, valid)
    if not tally[:, 0].min():
        raise ValueError("Missing radar cases")
    return {
        "method": f"Single-site NEXRAD low sweeps at cells in {TEST_AREA}, 15–141 km from a sampled radar. "
        "CSI for a 3 km cell, FSS for 11 by 11 cells. Stationary and motion-only comparisons on matched cells.",
        "model": digest(tracking) if tracking else None,
        "selection": selection,
        "hours": list(selected),
        "by_hour": {
            str(h): {
                "scans": int(n),
                "pairs": int(v),
                "coverage": ratio(v, m),
                "matched_motion": ratio(v, c),
                "movement": echo_scores(scores[h - 1, 0]),
                "stationary": echo_scores(scores[h - 1, 1]),
                "motion_only": echo_scores(scores[h - 1, 2]),
            }
            for h, (n, v, m, c) in zip(LEADS, tally)
        },
    }


def cloud(first: int, end: int, correction: Path | None = None, selection: bool = False) -> dict:
    from .cloud import CloudState, Correction
    from .release import digest

    model = Correction.load(correction) if correction else None
    if model is not None and not selection and first < stamp(model.info["windows"]["selection"][1]):
        raise ValueError("Independent satellite period overlaps cloud selection")
    tally = np.zeros((3, 9), np.float64)
    for old, new, future in cloud_cases(first, end):
        motion = Nowcast(old, new)
        state = CloudState(motion) if model and motion.cloud is not None else None
        stationary = new.abi[0][CORE][mask()]
        for h, actual in zip(LEADS, future):
            fields = motion.fields(h)
            field = fields.get("cloud_ir")
            if field is None:
                continue
            moved = field.copy()
            if model:
                model.apply(fields, state, h)
            a = actual[CORE][mask()]
            eligible = np.isfinite(a) & np.isfinite(stationary)
            valid = eligible & np.isfinite(field)
            cold = valid & (a <= -25.0)
            tally[h - 1] += [
                1,
                valid.sum(),
                eligible.sum(),
                np.abs(field[valid] - a[valid]).sum(dtype=np.float64),
                np.abs(stationary[valid] - a[valid]).sum(dtype=np.float64),
                np.abs(moved[valid] - a[valid]).sum(dtype=np.float64),
                cold.sum(),
                np.abs(moved[cold] - a[cold]).sum(dtype=np.float64),
                np.abs(field[cold] - a[cold]).sum(dtype=np.float64),
            ]
    if not tally[:, 0].min():
        raise ValueError("Missing satellite cases")
    return {
        "method": f"GOES-East C13 brightness temperature at matched 3 km cells in {TEST_AREA}. "
        "Cold scenes verify at or below -25 C.",
        "model": digest(correction) if correction else None,
        "selection": selection,
        "by_hour": {
            str(h): {
                "scans": int(n),
                "pairs": int(v),
                "coverage": ratio(v, m),
                "mae_c": ratio(moving, v),
                "stationary_mae_c": ratio(fixed, v),
                "motion_only_mae_c": ratio(raw, v),
                "cold_mae_c": ratio(updated, count),
                "cold_motion_only_mae_c": ratio(before, count),
            }
            for h, (n, v, m, moving, fixed, raw, count, before, updated) in zip(LEADS, tally)
        },
    }


def stamp(date: str) -> int:
    return int(datetime.strptime(date, "%Y-%m-%d").replace(tzinfo=UTC).timestamp())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", choices=["cloud", "radar"])
    parser.add_argument("--cloud", type=Path, help="Optional measured-IR correction")
    parser.add_argument("--tracking", type=Path, help="Optional measured echo correction")
    parser.add_argument("--selection", action="store_true")
    args = parser.parse_args()
    report = {"first": args.start, "end_exclusive": args.end}
    for name, verify in (("cloud", cloud), ("radar", radar)):
        if not args.only or args.only == name:
            model = args.cloud if name == "cloud" else args.tracking
            item = verify(stamp(args.start), stamp(args.end), model, args.selection)
            report[name] = item
            LOG.info("%s %s", name, item["by_hour"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False))
