"""Disaggregate the two-hour test on fixed verification cases.

Count all final hits, additions and removals by intervening forecast intensity.
This verifier cannot issue forecasts or select any model settings.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import daily, satellite, timing_paths, window_maps

LOG = logging.getLogger(__name__)
LIMITS = (5.0, 15.0, 20.0, 25.0)
NAMES = ("eligible", "baseline", "forecast", "added", "lost", "net")
ORIGIN = ("common", "baseline_only", "additional")
LABELS = ("stale", "retained")


def table(y: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    if (
        y.shape != b.shape
        or c.shape != b.shape
        or b.ndim != 3
        or len(y) != 3
        or np.isinf(y).any()
    ):
        raise ValueError("Three observed frames and two forecast sequences required")
    old = np.isfinite(y[0]) & (y[0] >= 20) & np.isfinite(y[2])
    hit = old & ((b[0] >= 20) | (c[0] >= 20))
    if not np.isfinite(b[:, hit]).all() or not np.isfinite(c[:, hit]).all():
        raise ValueError("Missing simulated history")
    origin = np.where(b[0, hit] < 20, 2, (c[0, hit] < 20).astype(int))
    truth = (y[2, hit] >= 20).astype(int)
    a = np.searchsorted(LIMITS, b[1, hit], side="right")
    d = np.searchsorted(LIMITS, c[1, hit], side="right")
    radar = np.where(np.isfinite(y[1, hit]), 1 + (y[1, hit] >= 20).astype(int), 0)
    x = b[2, hit] >= 20
    z = c[2, hit] >= 20
    dims = (len(ORIGIN), 2, len(LIMITS) + 1, len(LIMITS) + 1, 3, 2, 2)
    index = np.ravel_multi_index(
        (origin, truth, a, d, radar, x.astype(int), z.astype(int)), dims
    )
    return np.bincount(index, minlength=int(np.prod(dims))).reshape(dims)


def summary(a: np.ndarray) -> np.ndarray:
    if a.shape[-2:] != (2, 2) or (a < 0).any():
        raise ValueError("Invalid joint counts")
    hit = a[..., 1, :].sum(-1)
    alt = a[..., :, 1].sum(-1)
    return np.stack(
        (a.sum((-2, -1)), hit, alt, a[..., 0, 1], a[..., 1, 0], alt - hit), -1
    )


def verify(t: np.ndarray, card: dict) -> dict:
    for i, label in enumerate(LABELS):
        row = summary(t[0, i].sum((0, 1, 2)))
        known = card["late"]["two_hour20"][label]
        if (
            row[0] != known["eligible"]
            or abs(row[-1] / max(1, row[0]) - known["change"]) > 1e-9
        ):
            raise ValueError("Official sample disagrees")
    return {
        "table": t.tolist(),
        "r29a_middle": summary(t.sum((3, 4))).tolist(),
        "forecast_middle": summary(t.sum((2, 4))).tolist(),
        "observed_middle": summary(t.sum((2, 3))).tolist(),
    }


def run(root: Path, g: str, name: str, pin: str, scored: str) -> None:
    where = window_maps.folder(root, g, name)
    rec = archive.read(where / "receipt.json", pin)
    is_daily = g == "triplets"
    report = archive.read(
        (where / "timing" if is_daily else where) / "report.json", scored
    )
    if set(report["files"]) != set(rec["files"]):
        raise ValueError("Recheck issues")
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    totals = {
        k: np.zeros((3, 2, 5, 5, 3, 2, 2), "i8")
        for k in (["all", "separated"] if is_daily else ["all"])
    }
    sources = (
        timing_paths.daily_rows
        if is_daily
        else lambda j, r, w: timing_paths.national(j, g, r, w)
    )
    for t, h, y, b, c in sources(root, rec, where):
        if len(h) % 3 or not np.all(np.diff(h.reshape(-1, 3), axis=1) == 1):
            raise ValueError("Sequence mismatch")
        far = daily.distant(t + h, ref).reshape(-1, 3).all(1)
        for i in range(0, len(h), 3):
            if h[i + 2] < 36:
                continue
            sel = slice(i, i + 3)
            a = table(y[sel], b[sel], c[sel])
            totals["all"] += a
            if is_daily and far[i // 3]:
                totals["separated"] += a
    result = {
        "columns": list(NAMES),
        "origins": list(ORIGIN),
        "outcomes": list(LABELS),
        "cuts": list(LIMITS),
        "middle_radar": ["unknown", "clear", "wet"],
        "group": g,
        "name": name,
        "maps": pin,
        "report": scored,
        "code": digest(Path(__file__)),
        "reader": digest(Path(timing_paths.__file__)),
    }
    for k, val in totals.items():
        result[k] = verify(val, report if k == "all" else report["separate"])
    dest = root / "unified" / "timing-paths"
    dest.mkdir(exist_ok=True)
    LOG.info("Reentry %s %s", g, freeze(dest / f"middle-{name}-{g}.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=timing_paths.CENTER)
    parser.add_argument("name")
    parser.add_argument("maps")
    parser.add_argument("report")
    args = parser.parse_args()
    run(args.root, args.group, args.name, args.maps, args.report)
