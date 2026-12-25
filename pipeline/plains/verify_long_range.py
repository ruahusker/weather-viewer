"""Test the extra day against measurements, using a same-clock FART baseline.

This comparison never uses another forecast model. For a launch, FART's
own hours 37 to 60 serve as the old day-ahead values for hours 61 to 84.
The reference is a diagnostic and never becomes the published forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .archive import catalog
from .calibration import Calibration
from .coverage import EXTENDED, HORIZON, NATIONAL, ROOT
from .domain import pixel
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .long_range import LAST, OVERLAP
from .observations import LEVELS
from .records import UPPER_STEPS, History, gauge_targets, target_ids
from .release import digest
from .training import TrainingBudget, parse_date
from .verification import station_pixels

LOG = logging.getLogger(__name__)
STORE = ROOT / "training" / "long84"
PARENT = ROOT / "releases" / "fart-conus-v2a"
SKILL_KEYS = (
    ("temperature_F", 0),
    ("dewpoint_F", 1),
    ("speed_mph", 4),
    ("gust_mph", 5),
    ("mslp_hPa", 6),
)


def issue_times(development: bool) -> tuple[int, int, np.ndarray]:
    start = parse_date("2025-01-01" if development else "2026-01-01")
    end = parse_date("2026-01-01" if development else "2026-12-20")
    return start, end, np.arange(start + 48, end - LAST - 24, 37)


def rollout(development: bool, limit: int = 0) -> Path:
    if not NATIONAL or EXTENDED or HORIZON not in (OVERLAP, LAST):
        raise ValueError("Unexpected verification geometry")
    earlier = HORIZON == OVERLAP
    first, last, times = issue_times(development)
    if limit:
        times = times[:limit]
    leads = np.arange(HORIZON - 24, HORIZON + 1)
    tag = ("smoke-" if limit else "") + ("dev" if development else "test")
    target = STORE / f"{tag}-{HORIZON}"
    target.mkdir(parents=True, exist_ok=True)
    folder = PARENT if earlier else STORE / "bundle"
    paths = [folder / f"member-{i}.pt" for i in (1, 2, 3)]
    model = Forecaster(paths)
    correction = Calibration.load(folder / "calibration.npz")
    if (
        any(m["split"] > first for m in model.meta)
        or not development
        and max(correction.cutoff + 1, *(m["end"] for m in model.meta)) > first
    ):
        raise ValueError("Verification periods overlap")
    terrain = np.load(folder / "terrain.npy")
    inventory = catalog()
    local = target_ids(inventory["surface"], in_state=True)
    analysis = Analysis(
        model.ids, station_pixels(inventory["surface"], local), upper=False
    )
    if correction.spatial is not None:
        analysis.layout.prepare(correction.spatial)
    balloons = inventory["balloons"]
    ids = np.array([i for i, p in enumerate(balloons) if pixel(p["lat"], p["lon"])])
    projection = Analysis(model.ids, station_pixels(balloons, ids)).aloft.toarray()
    series = History.load(first, last - 1)
    gauge = gauge_targets(series.surface, first)
    budget = TrainingBudget()
    shape = (len(times), 25, len(local))

    def make(name: str, shape: tuple[int, ...]) -> np.memmap:
        return np.lib.format.open_memmap(
            target / f"{name}.npy", mode="w+", dtype="f", shape=shape
        )

    surface = make("weather", (*shape, 18))
    air = make("air", (len(times), 2, len(ids), len(LEVELS), 5))
    if not earlier:
        obs = make("obs", (*shape, 9))
        radios = make("balloons", air.shape)
    for i in range(0, len(times), 4):
        budget.yield_capacity()
        a = slice(i, min(i + 4, len(times)))
        issues = times[a]
        window = series.inputs(issues)
        raw, anchors = model.predict(window, leads)
        valid = issues[:, None] + leads
        grid = analysis.surface(raw.reshape(-1, *raw.shape[2:]), valid.ravel(), terrain)
        f = constrain(grid.reshape(len(issues), len(leads), len(local), -1))
        surface[a] = correction.apply(f, leads, valid, analysis.layout)
        when = issues[:, None] - window.age[:, None] + 12 * UPPER_STEPS
        which = (when > issues[:, None] + HORIZON - 24) & (
            when <= issues[:, None] + HORIZON
        )
        if not (which.sum(1) == 2).all():
            raise ValueError("Expected two measured balloon launches per extra day")
        air[a] = np.einsum("ij,bjlc->bilc", projection, anchors[which]).reshape(
            air[a].shape
        )
        if not earlier:
            values = series.surface[(valid - first)[..., None], local, :9].astype("f")
            valid_gauge = gauge[(valid - first)[..., None], local]
            values[..., 8] = np.where(valid_gauge, values[..., 8], np.nan)
            obs[a] = values
            radios[a] = series.upper[
                (when[which].reshape(len(issues), 2) // 12 - first // 12)[..., None],
                ids,
            ]
        if not i % 64:
            LOG.info("%s through F%d, %d/%d launches", tag, HORIZON, a.stop, len(times))
    for array in (surface, air):
        if not np.isfinite(array).all():
            raise ValueError("Invalid forecast")
        array.flush()
    if not earlier:
        obs.flush()
        radios.flush()
    header = {
        "times": times.tolist(),
        "ids": local.tolist(),
        "air_ids": ids.tolist(),
        "leads": leads.tolist(),
        "development": development,
        "members": [digest(p) for p in paths],
        "calibration": digest(folder / "calibration.npz"),
        "terrain": digest(folder / "terrain.npy"),
    }
    (target / "ready.json").write_text(json.dumps(header))
    return target


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    rollout(**vars(parser.parse_args()))
