"""Scoreable replays of the snow network at independent CoCoRaHS report sites.

CoCoRaHS measurements only select the target cell and valid time. Snow
initialization uses the separate delayed COOP observation stream. Save both
full and sparse station coverage forecasts for the same station reports.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from . import ground
from .calibration import Calibration
from .coverage import HORIZON
from .domain import grid
from .forecast import Forecaster, interpolate_profiles
from .interpolation import Analysis
from .observations import instant
from .records import History
from .release import digest
from .snow_cases import BLOCK, pair
from .snowpack import Layout, Snow
from .training import TrainingBudget, parse_date
from .water_samples import DIRECTORY, ROWS

LOG = logging.getLogger(__name__)
OUTPUT = np.dtype(ROWS.descr + [("lead", "u1"), ("sparse", "<f4"), ("full", "<f4")])


def replay(
    destination: Path,
    members: list[Path],
    calibration: Path,
    terrain: Path,
    snow: Path,
    start: int,
    end: int,
    stride: int = 17,
) -> None:
    """Compute candidate forecasts without reading verification targets into inputs."""
    forecaster = Forecaster(members)
    correction = Calibration.load(calibration)
    net = Snow.load(snow)
    coefs = np.load(terrain, allow_pickle=False)
    cutoff = max([correction.cutoff + 1, *(m["end"] for m in forecaster.meta)])
    if start < max(cutoff, parse_date("2026-01-01")) or stride < 1 or stride > HORIZON:
        raise ValueError("Snow verification must use held-out dates")
    sources = [
        DIRECTORY / f"pairs-{year}.npy"
        for year in range(instant(start).year, instant(end - 1).year + 1)
    ]
    obs = np.concatenate([np.load(f, allow_pickle=False) for f in sources])
    obs = obs[(obs["valid"] >= start) & (obs["valid"] < end)]
    obs.sort(order="valid")
    _, first, sites = np.unique(obs["id"], return_index=True, return_inverse=True)
    index = (obs["y"][first], obs["x"][first])
    if not len(first) or len(first) > 32767:
        raise ValueError("Invalid target inventory")
    target = np.empty(len(obs), ground.FORMAT)
    target["time"], target["site"] = obs["valid"], sites
    # pair() carries these labels separately. Do not expose either snow target.
    target["depth"] = target["water"] = np.nan
    layout = Layout(np.column_stack([v[index] for v in grid()]))
    analysis = Analysis(forecaster.ids, index, softness=0.40)
    if correction.spatial:
        _ = analysis.layout
    budget = TrainingBudget()
    result = []
    for left in range(start + 48, end - HORIZON, BLOCK):
        right = min(left + BLOCK, end - HORIZON)
        stamps = np.arange(left + (start + 48 - left) % stride, right, stride)
        if not len(stamps):
            continue
        history = History.load(left - 48, right - 1)
        measurements = ground.fetch_hours(stamps)
        for offset in range(0, len(stamps), 6):
            now = stamps[offset : offset + 6]
            window = history.inputs(now)
            data, upper = forecaster.predict(window)
            profiles = interpolate_profiles(window, upper)
            for j, stamp in enumerate(now):
                budget.yield_capacity()
                lo, hi = np.searchsorted(obs["valid"], [stamp, stamp + HORIZON + 1])
                if lo == hi:
                    continue
                rows = np.empty(hi - lo, OUTPUT)
                for key in ROWS.names:
                    rows[key] = obs[key][lo:hi]
                rows["lead"] = rows["valid"] - stamp
                for mode in ("sparse", "full"):
                    depth = ground.thin(measurements[offset + j], stamp, mode)
                    seed = layout.initial(depth, window.surface[j], int(stamp))
                    values = pair(
                        int(stamp),
                        target[lo:hi],
                        analysis,
                        data[j],
                        profiles[j],
                        seed,
                        correction,
                        coefs,
                    )
                    if not np.array_equal(values["lead"], rows["lead"]):
                        raise ValueError("Snow verification hour mismatch")
                    rows[mode] = net.predict(values["x"])[:, 0]
                result.append(rows)
        LOG.info("%s %d issue times", instant(left).date(), len(result))
    rows = np.concatenate(result)
    if not np.isfinite(rows["full"] + rows["sparse"]).all():
        raise ValueError("Non-finite snow verification")
    if destination.suffix != ".npy":
        raise ValueError("Expected a replay .npy filename")
    np.save(destination, rows, allow_pickle=False)
    manifest = {
        "start": start,
        "end": end,
        "stride": stride,
        "issues": len(result),
        "reports": len(rows),
        "members": [digest(m) for m in members],
        "terrain": digest(terrain),
        "calibration": digest(calibration),
        "snow": digest(snow),
        "observations": [digest(f) for f in sources],
        "replay": digest(destination),
    }
    destination.with_suffix(".json").write_text(json.dumps(manifest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("members", nargs="+", type=Path)
    parser.add_argument("--terrain", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--snow", required=True, type=Path)
    parser.add_argument("--start", required=True, type=parse_date)
    parser.add_argument("--end", required=True, type=parse_date)
    parser.add_argument("--stride", type=int, default=17)
    replay(**vars(parser.parse_args()))
