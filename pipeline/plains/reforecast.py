"""Time-separated PlainsNet forecasts for learning and testing sensor fusion.

Replay only the cells used for verification. For sensor training, both the
network and its calibration must be older than the earliest forecast. An
explicit development mode permits model selection in the calibration season.
The archive records this so it cannot be used as independent test data.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .archive import catalog
from .calibration import Calibration
from .forecast import Forecaster, constrain
from .interpolation import SURFACE_PROJECTION, Analysis
from .network import FIELDS
from .observations import instant
from .records import History, target_ids
from .release import digest
from .training import TrainingBudget, parse_date, site_signature
from .verification import DEFAULT_LEADS, station_pixels

LOG = logging.getLogger(__name__)
HOURS = np.r_[0, DEFAULT_LEADS]
BLOCK = 24 * 28


class Replay:
    """Read fixed-size slabs without loading a multi-year archive into RAM."""

    def __init__(self, path: Path, independent: bool = True) -> None:
        self.path = path
        self.meta = json.loads((path / "replay.json").read_text())
        self.start, self.end = (int(self.meta[k]) for k in ("start", "end"))
        self.ids = np.array(self.meta["ids"], dtype=np.int64)
        if self.meta["inventory"] != site_signature() or self.meta["hours"] != HOURS.tolist():
            raise ValueError("Incompatible forecast archive")
        if independent and (self.meta["selection"] or self.start < self.meta["trained_until"]):
            raise ValueError("Development cases are ineligible for training or testing")
        self.index = np.full(len(catalog()["surface"]), -1, dtype=np.int32)
        self.index[self.ids] = np.arange(len(self.ids))

    def blocks(self):
        for offset in range(self.start, self.end, BLOCK):
            first = offset
            last = min(offset + BLOCK, self.end)
            path = self.path / f"{first}.npy"
            data = np.load(path, allow_pickle=False, mmap_mode="r")
            if data.shape != (last - first, len(HOURS), len(self.ids), len(FIELDS)):
                raise ValueError("Truncated replay block")
            yield first, last, data


def generate(
    folder: Path,
    members: list[Path],
    calibration: Path,
    terrain: Path,
    start: int,
    end: int,
    softness: float = 0.40,
    selection: bool = False,
) -> None:
    if end <= start:
        raise ValueError("Invalid forecast interval")
    model = Forecaster(members)
    correction = Calibration.load(calibration)
    trained_until = max([correction.cutoff + 1, *(m["end"] for m in model.meta)])
    if (not selection and start < trained_until) or any(m["split"] > start for m in model.meta):
        raise ValueError("The network must precede the replay period")
    if any(m["split"] > correction.first for m in model.meta):
        raise ValueError("The forecast calibration overlaps network training")
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    shape = station_pixels(sites, ids)
    grid = Analysis(model.ids, shape, upper=False, softness=softness)
    elevation = np.load(terrain, allow_pickle=False)
    folder.mkdir(exist_ok=True, parents=True)
    meta = {
        "hours": HOURS.tolist(),
        "ids": ids.tolist(),
        "start": start,
        "end": end,
        "inventory": site_signature(),
        "members": [digest(p) for p in members],
        "calibration": digest(calibration),
        "terrain": digest(terrain),
        "selection": selection,
        "softness": softness,
        "projection": SURFACE_PROJECTION,
        "trained_until": trained_until,
        "gauge_qc": [m.get("gauge_qc") for m in model.meta],
    }
    manifest = folder / "replay.json"
    if manifest.exists() and meta != json.loads(manifest.read_text()):
        raise ValueError("Forecast weights or periods differ from existing replay")
    manifest.write_text(json.dumps(meta))
    budget = TrainingBudget()
    for offset in range(start, end, BLOCK):
        path = folder / f"{offset}.npy"
        if path.exists():
            continue
        stop = min(offset + BLOCK, end)
        # The end is exclusive. Only the input history is loaded.
        observations = History.load(offset - 48, stop - 1)
        block = np.empty((stop - offset, len(HOURS), len(ids), len(FIELDS)), np.float16)
        for i in range(offset, stop, 8):
            budget.yield_capacity()
            times = np.arange(i, min(i + 8, stop))
            state = observations.inputs(times)
            f, _ = model.predict(state, HOURS)
            case = grid.surface(f.reshape(-1, *f.shape[2:]), (times[:, None] + HOURS).ravel(), elevation)
            base = constrain(case.reshape(len(times), len(HOURS), len(ids), -1))
            block[i - offset : i - offset + len(times)] = correction.apply(
                base, HOURS, times[:, None] + HOURS, grid.layout
            )
        if not np.isfinite(block).all():
            raise ValueError("Incomplete forecast cells")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.save(file, block)
        tmp.replace(path)
        LOG.info("%s (%d/%d starts)", instant(offset).date(), stop - start, end - start)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("members", nargs="+", type=Path)
    ap.add_argument("--calibration", type=Path, required=True)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--softness", type=float, default=0.40)
    ap.add_argument("--start", type=parse_date, required=True)
    ap.add_argument("--end", type=parse_date, required=True)
    ap.add_argument("--selection", action="store_true")
    generate(**vars(ap.parse_args()))
