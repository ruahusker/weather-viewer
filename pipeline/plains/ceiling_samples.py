"""Join sampled surface forecasts to independent ASOS ceiling and snow reports.

Each forecast uses one issue-time network output. Observation columns are
retained separately as verification targets and a persistence benchmark.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .coverage import HORIZON
from .local_bias import locations
from .network import FIELDS
from .observations import SURFACE
from .records import surface_history
from .reforecast import HOURS, Replay
from .training import TrainingBudget, site_signature

LOG = logging.getLogger(__name__)
TARGET = ("ceil", "inch", "wet", "snow", "ice")
ROWS = np.dtype(
    [
        ("valid", "<i4"),
        ("lead", "u1"),
        ("site", "<i2"),
        ("elevation", "<f4"),
        ("base", "<f2", len(FIELDS)),
        ("initial", "<f2"),
        ("truth", "<f2", len(TARGET)),
    ]
)


def collect(
    folder: Path, destination: Path, selection: bool = False, per_lead: int = 4
) -> None:
    """Sample unique sites per initialization and keep valid times in their original split."""
    replay = Replay(folder, independent=not selection)
    ids, locations_xyz = locations()
    if (
        not np.array_equal(ids, replay.ids)
        or bool(replay.meta["selection"]) != selection
    ):
        raise ValueError("Inconsistent ceiling replay")
    per_hour = per_lead * len(HOURS)
    if not 1 <= per_hour <= len(ids) or not replay.end - replay.start > HORIZON:
        raise ValueError("Invalid ceiling sample size")
    if not np.all(np.isfinite(locations_xyz)):
        raise ValueError("Invalid station coordinates")
    rng = np.random.default_rng(882514)
    budget = TrainingBudget()
    columns = [SURFACE.index(k) for k in TARGET]
    samples = []
    for start, end, block in replay.blocks():
        budget.yield_capacity()
        issues = np.arange(start, min(end, replay.end - HORIZON))
        if not len(issues):
            continue
        choice = np.argpartition(
            rng.random((len(issues), len(ids))), per_hour - 1, axis=1
        )
        station = choice[:, :per_hour].ravel()
        starts = np.repeat(issues, per_hour)
        hours = np.tile(np.repeat(np.arange(len(HOURS)), per_lead), len(issues))
        valid = starts + HOURS[hours]
        rows = np.empty(len(valid), dtype=ROWS)
        rows["lead"] = HOURS[hours]
        rows["valid"] = valid
        rows["base"] = block[starts - start, hours, station]
        rows["site"] = ids[station]
        rows["elevation"] = locations_xyz[station, 2]
        obs = surface_history(start, int(valid.max()))
        rows["truth"] = obs[valid - start, rows["site"]][:, columns]
        rows["initial"] = obs[starts - start, rows["site"], columns[0]]
        if not np.isfinite(rows["base"]).all() or np.any(valid >= replay.end):
            raise ValueError("Invalid forecast cases")
        samples.append(rows)
    rows = np.concatenate(samples)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix != ".npy":
        raise ValueError("Expected a .npy sample path")
    meta = {
        "version": 1,
        "source": replay.meta,
        "targets": TARGET,
        "fields": FIELDS,
        "count": len(rows),
        "seed": 882514,
        "per_lead": per_lead,
        "inventory": site_signature(),
    }
    tmp = destination.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.save(file, rows, allow_pickle=False)
    tmp.replace(destination)
    destination.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False))
    LOG.info(
        "Joined %d ASOS samples across %d sites, %d usable ceilings",
        len(rows),
        len(ids),
        np.isfinite(rows["truth"][:, 0]).sum(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--selection", action="store_true")
    args = parser.parse_args()
    collect(args.folder, args.destination, args.selection)
