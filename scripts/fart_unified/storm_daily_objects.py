"""Measure F36–60 placement on daily and separated 2025 timing frames.

Use the same observed area, component rules, peak and area ranking, assignment
distances, and sensitivity to missing edges as on the 24-launch sample.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import score
from scripts.fart_unified import dry_diagnosis, polar_daily
from scripts.fart_unified import storm_daily_frames as daily
from scripts.fart_unified import storm_objects as obj
from scripts.fart_unified import storm_shortlist as count

LOG = logging.getLogger(__name__)


def report(values: np.ndarray, counts: np.ndarray, dates: np.ndarray) -> dict:
    """Summarize equal-area and equal-count comparisons separately."""
    if (
        values.shape != counts.shape
        or values.shape != (len(dates), 2, 2, 2, 2, 2, 3)
        or not np.array_equal(values[:, :, :, 0, :, :, 0], counts[:, :, :, 0, :, :, 0])
        or not np.array_equal(counts[..., 0, :2], counts[..., 1, :2])
    ):
        raise ValueError("Inconsistent radar or numbers of forecasts")
    out = {"frames": len(dates), "times": len(np.unique(dates)), "results": {}}
    for kind, data, names in (
        ("issued", values, obj.SECTIONS),
        ("same_count", counts, count.RANKS),
    ):
        for k, j, s, i in np.ndindex(data.shape[1:5]):
            key = (
                f"{obj.MINIMUM[k]}-{obj.NAMES[j]}-{kind}-{names[s]}-{obj.DISTANCES[i]}"
            )
            out["results"][key] = obj.summarize(data[:, k, j, s, i], dates)
    return out


def run(root: Path, other: list | None) -> str:
    name = dry_diagnosis.CONTROL
    maps = dry_diagnosis.PINS["triplets"]
    previous = polar_daily.ORIGINAL
    if other:
        name = polar_daily.ARMS[1]
        maps, previous = other
    folder = root / "unified/objects" / ("daily-" + name)
    folder.mkdir(parents=True, exist_ok=True)
    sig = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "modules": {
                m.__name__: digest(Path(m.__file__))
                for m in (daily, obj, obj.displacement, count, polar_daily)
            },
            "trial": name,
            "forecast": maps,
            "scores": previous,
            "bands": [36, 60],
            "distance": obj.DISTANCES,
            "minimum": obj.MINIMUM,
            "resamples": obj.DRAWS,
        },
    )
    dates = []
    regular = []
    same = []
    apart = []
    for f in daily.frames(root, name, maps, previous):
        if f.lead < 36:
            continue
        use = np.isfinite(f.y)
        grid = obj.displacement.projection(daily.trio_score.center(f.site))
        a, _ = obj.frame(f.y, f.maps, use, grid)
        b = count.matched(f.y, f.maps, use, grid)
        regular.append(a)
        same.append(b)
        dates.append(f.endpoint)
        apart.append(f.separate)
    x = np.stack(regular)
    y = np.stack(same)
    t = np.asarray(dates)
    sub = np.asarray(apart)
    return freeze(
        folder / "report.json",
        {
            "method": sig,
            "all": report(x, y, t),
            "separate": report(x[sub], y[sub], t[sub]),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--other", nargs=2)
    a = p.parse_args()
    LOG.info("Daily placement %s", run(a.root, a.other))
