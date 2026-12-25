"""Match archived issue-time fields to observed weather for interval training."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .coverage import HORIZON
from .interpolation import SURFACE_PROJECTION
from .local_bias import locations
from .ranges import COLUMNS, SAMPLES, VERSION
from .records import GAUGE_QC, surface_history
from .reforecast import HOURS, Replay
from .training import TrainingBudget, site_signature

LOG = logging.getLogger(__name__)


def gather(folder: Path, output: Path, selection: bool = False, per_hour: int = 56) -> None:
    """Sample distinct cell/lead combinations. Do not cross the chronological cutoff."""
    replay = Replay(folder, independent=not selection)
    ids, points = locations()
    if not np.array_equal(ids, replay.ids) or bool(replay.meta["selection"]) != selection:
        raise ValueError("Incorrect station order or replay role")
    if replay.end - replay.start <= HORIZON or not 1 <= per_hour <= len(ids):
        raise ValueError("Invalid prediction interval sample size")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(207259)
    budget = TrainingBudget()
    samples = []
    for start, end, block in replay.blocks():
        budget.yield_capacity()
        issues = np.arange(start, min(end, replay.end - HORIZON))
        if not len(issues):
            continue
        # A uniform station sample without replacement per issue avoids repeated targets.
        # Vary lead independently and retain only triples with all measurements.
        stations = np.argpartition(rng.random((len(issues), len(ids))), per_hour - 1, axis=1)
        station = stations[:, :per_hour].ravel()
        starts = np.repeat(issues, per_hour)
        hours = rng.integers(1, len(HOURS), size=len(starts))
        valid = starts + HOURS[hours]
        data = np.empty(len(starts), SAMPLES)
        data["valid"] = valid
        data["lead"] = HOURS[hours]
        data["site"] = ids[station]
        data["where"] = points[station]
        data["base"] = block[starts - start, hours, station]
        data["early"] = block[starts - start, 0, station, :9]
        obs = surface_history(start, int(valid.max()))
        data["truth"] = obs[valid - start, data["site"]][:, COLUMNS]
        samples.append(data[np.isfinite(data["truth"]).all(axis=-1)])
    rows = np.concatenate(samples)
    if not len(rows):
        raise ValueError("No complete surface observations for forecast ranges")
    tmp = output.with_suffix(".partial")
    with tmp.open("wb") as stream:
        np.save(stream, rows, allow_pickle=False)
    tmp.replace(output)
    tmp.write_text(json.dumps({"version": VERSION, "rows": len(rows), "replay": replay.meta}))
    tmp.replace(output.with_suffix(".json"))
    LOG.info("Matched %d surface observations for %s", len(rows), output)


def load(path: Path, selection: bool) -> tuple[np.ndarray, dict]:
    """Fail closed on a changed split, sentinel, grid convention or observation set."""
    info = json.loads(path.with_suffix(".json").read_text())
    meta = info["replay"]
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        info["version"] != VERSION
        or rows.dtype != SAMPLES
        or rows.ndim != 1
        or len(rows) != info["rows"]
        or not len(rows)
        or meta["inventory"] != site_signature()
        or meta["projection"] != SURFACE_PROJECTION
        or meta["gauge_qc"] != [GAUGE_QC] * len(meta["members"])
        or bool(meta["selection"]) != selection
        or (not selection and meta["trained_until"] > meta["start"])
    ):
        raise ValueError("Incompatible forecast interval examples")
    for i in range(0, len(rows), 32768):
        part = rows[i : i + 32768]
        if (
            not np.isin(part["lead"], HOURS[1:]).all()
            or (part["valid"] - part["lead"] < meta["start"]).any()
            or (part["valid"] >= meta["end"]).any()
            or not all(np.isfinite(part[k]).all() for k in ("base", "early", "where", "truth"))
        ):
            raise ValueError("Out-of-window or missing prediction interval data")
    return rows, meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection", action="store_true")
    parser.add_argument("--per-hour", type=int, default=56)
    gather(**vars(parser.parse_args()))
