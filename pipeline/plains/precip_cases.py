"""Time-matched cases for the precipitation specialist, with an explicit cutoff."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .archive import catalog
from .forecast import Forecaster, interpolate_profiles
from .interpolation import SURFACE_PROJECTION, Analysis
from .observations import instant
from .precip import NAMES, PRIOR, VERSION, Environment, project
from .records import History
from .reforecast import HOURS, Replay
from .release import digest
from .training import TrainingBudget, event6, site_signature
from .verification import station_pixels

LOG = logging.getLogger(__name__)
LEADS = HOURS[1:]
WIDTH = 87
DTYPE = np.dtype(
    [
        ("start", "<i4"),
        ("lead", "<i2"),
        ("x", "<f2", WIDTH),
        ("prior", "<f2", len(PRIOR)),
        ("y", "<f2", len(NAMES)),
    ]
)


def labels(surface: np.ndarray, six: np.ndarray) -> np.ndarray:
    """Keep missing gauges distinct from dry reports and from trace amounts."""
    # Archived amounts are stored in float16. Restore gauge hundredths,
    # including 0.10 which rounds a little below the threshold in float16.
    rain = np.round(surface[..., 8].astype(np.float32), 2)

    def at_least(threshold: float) -> np.ndarray:
        return np.where(np.isfinite(rain), rain >= threshold, np.nan)

    return np.stack(
        (
            at_least(0.01),
            six,
            surface[..., 13],
            surface[..., 15],
            rain,
            surface[..., 14],
            at_least(0.10),
            at_least(0.50),
        ),
        -1,
    )


def make(
    data: Replay,
    network: Forecaster,
    analysis: Analysis,
    context: Environment,
    history: History,
    times: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    window = history.inputs(times)
    _, profile = network.predict(window, LEADS[:1])
    sampled = interpolate_profiles(window, profile)[:, LEADS]
    n, h, count = len(times), len(LEADS), len(data.ids)
    aloft = project(analysis.aloft, sampled.reshape(n * h, sampled.shape[2], -1))
    valid = times[:, None] + LEADS
    initial = context.initial(window.surface[:, 0])
    forecasts = values[:, 1:].astype(np.float32)
    features = context.features(
        valid.ravel(),
        np.tile(LEADS, n),
        forecasts.reshape(n * h, count, -1),
        aloft.reshape(n * h, count, 8, 5),
        initial.repeat(h, 0),
    )
    if not np.isfinite(features).all() or np.abs(features).max() > 65504:
        raise ValueError("Invalid precipitation features")
    # Labels are accessed only after all predictors have been prepared.
    if valid.max() >= data.end or valid.min() < data.start:
        raise ValueError("Valid time beyond the evaluation period")
    observed = history.surface[valid[:, :, None] - history.start, data.ids].astype(np.float32)
    wet6 = event6(history, times, LEADS[None], data.ids)
    out = np.empty((n, h, count), dtype=DTYPE)
    out["start"] = times[:, None, None]
    out["lead"] = LEADS[:, None]
    out["prior"] = forecasts[..., PRIOR]
    out["x"] = features.reshape(n, h, count, WIDTH)
    out["y"] = labels(observed, wet6)
    return out.ravel()


class Cases:
    def __init__(self, path: Path, selection: bool = False) -> None:
        self.meta = json.loads((path / "cases.json").read_text())
        self.source = self.meta["source"]
        if (
            self.source["inventory"] != site_signature()
            or self.source["projection"] != SURFACE_PROJECTION
            or self.meta["version"] != VERSION
            or self.source["selection"] != selection
            or (not selection and self.source["start"] < self.source["trained_until"])
        ):
            raise ValueError("Incompatible precipitation examples")
        self.rows = np.load(path / "cases.npy", mmap_mode="r", allow_pickle=False)
        if self.rows.dtype != DTYPE or self.rows.shape != (self.meta["count"],):
            raise ValueError("Unexpected precipitation sample layout")


def build(source: Path, destination: Path, members: list[Path], stride: int, selection: bool) -> None:
    data = Replay(source, independent=not selection)
    if data.meta["members"] != [digest(path) for path in members] or data.meta["selection"] != selection:
        raise ValueError("Surface and upper-air networks or replay periods differ")
    if data.meta["projection"] != SURFACE_PROJECTION or stride < 1:
        raise ValueError("Unexpected replay geometry or stride")
    network = Forecaster(members)
    grid = Analysis(network.ids, station_pixels(catalog()["surface"], data.ids))
    context = Environment(grid.layout.points)
    starts = np.arange(data.start, data.end - LEADS[-1], stride)
    count = len(starts) * len(LEADS) * len(data.ids)
    if not count:
        raise ValueError("No complete precipitation cases")
    destination.mkdir(exist_ok=True, parents=True)
    info = {"source": data.meta, "stride": stride, "count": count, "version": VERSION}
    metadata = destination / "cases.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != info:
            raise ValueError("Mismatched precipitation metadata")
        Cases(destination, selection)
        return
    tmp = destination / "cases.partial"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=DTYPE, shape=(count,))
    budget = TrainingBudget()
    cursor = 0
    for first, last, block in data.blocks():
        sample = starts[(starts >= first) & (starts < last)]
        if not len(sample):
            continue
        history = History.load(first - 48, int(sample[-1] + LEADS[-1]))
        for i in range(0, len(sample), 8):
            budget.yield_capacity()
            times = sample[i : i + 8]
            rows = make(data, network, grid, context, history, times, block[times - first])
            out[cursor : cursor + len(rows)] = rows
            cursor += len(rows)
        LOG.info("%s prepared %d/%d cases", instant(first).date(), cursor, count)
    if cursor != count:
        raise ValueError("Missing precipitation cases")
    out.flush()
    del out
    tmp.replace(destination / "cases.npy")
    metadata.write_text(json.dumps(info))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("members", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--selection", action="store_true")
    build(**vars(parser.parse_args()))
