"""Fill six-hour wind lookbacks for the daily 3 km generator training replay.

Daily weather already contains Fh and its three previous forecasts. The
texture spin-up also requires F(h-6), produced by the same station model
and the same pre-issue data. Keep every existing trajectory immutable.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.coverage import HORIZON
from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.forecasts import PINS, Frozen
from scripts.fart_unified import arrays, atmosphere, calendar, inputs, stations

LOG = logging.getLogger(__name__)


def missing(t: int, leads: np.ndarray, times: np.ndarray) -> np.ndarray:
    use = (leads >= 13) & arrays.same_year(t, leads)
    if (
        np.any(leads < 1)
        or np.any(leads > 60)
        or not len(times)
        or np.any(np.diff(times) <= 0)
        or times[0] != 0
        or not np.isin(leads, times).all()
    ):
        raise ValueError("Wrong station schedule")
    return np.setdiff1d(leads[use] - 6, times)


def schedule(root: Path) -> dict:
    table = defaultdict(dict)
    folder = root / "unified" / "stations"
    old = inputs.record(folder, inputs.STATIONS)
    for t, rows in calendar.proposals().items():
        p = folder / f"{t}.npz"
        if digest(p) != old["files"][str(t)]:
            raise ValueError("Changed source trajectory")
        with np.load(p, allow_pickle=False) as f:
            v = missing(t, np.array([r.lead for r in rows]), f["times"])
            if len(v):
                table[instant(t).year][t] = np.r_[0, v]
    return table


def run(root: Path) -> None:
    if HORIZON != 60 or not torch.backends.mps.is_available():
        raise RuntimeError("Expected 60-hour M5 station replay")
    torch.set_num_threads(1)
    dest = root / "unified" / "wind-lookback"
    dest.mkdir(exist_ok=True)
    table = schedule(root)
    if set(table) - set(range(2020, 2026)):
        raise ValueError("Incorrect forecast years")
    method = freeze(
        dest / "method.json",
        {
            "code": digest(Path(__file__)),
            "stations": digest(Path(stations.__file__)),
            "original": inputs.STATIONS,
            "core": {x.name: p for x, p in PINS.items()},
            "times": {
                str(t): v.tolist() for group in table.values() for t, v in group.items()
            },
        },
    )
    files = {}
    model = Frozen("mps")
    for year in sorted(table, reverse=True):
        need = table[year]
        if shutil.disk_usage(root).free < 30 * 2**30:
            raise RuntimeError("Storage budget")
        stations.forward(np.array(sorted(need)), dest, need, model, 8)
        for t, v in need.items():
            p = dest / f"{t}.npz"
            with np.load(p, allow_pickle=False) as f:
                if int(f["t"]) != t or not np.array_equal(f["times"], v):
                    raise ValueError("Mismatched lookback")
            files[str(t)] = digest(p)
        LOG.info("Ready %d %d", year, len(need))
    LOG.info(
        "Spin-up %s", freeze(dest / "receipt.json", {"method": method, "files": files})
    )


def assemble(d: atmosphere.Driver, extra: dict) -> atmosphere.Driver:
    if (
        int(extra["t"]) != d.t
        or int(extra["sonde"]) != (d.t - 2) // 12 * 12
        or not np.array_equal(extra["observed"], d.t - np.array([0, 1, 3, 6]))
        or not np.array_equal(d.obs, extra["obs"][0], equal_nan=True)
    ):
        raise ValueError("Wrong spin-up clock")
    # F00 is required by the frozen station model. It is already present
    # in the original driver, so append only previously unavailable leads.
    if len(extra["times"]) < 2 or extra["times"][0] != 0:
        raise ValueError("Missing launch anchor")
    combined = np.r_[d.times, extra["times"][1:]]
    order = np.argsort(combined)
    if (
        np.any(np.diff(combined[order]) <= 0)
        or combined.min() != 0
        or combined.max() > d.times[-1]
        or np.any(extra["times"][1:] < 7)
    ):
        raise ValueError("Duplicate or unexpected lookback")

    def merge(key: str) -> np.ndarray:
        a = np.concatenate([getattr(d, key), extra[key][1:]], axis=0)
        if len(a) != len(combined) or not np.isfinite(a).all():
            raise ValueError("Incomplete lookback")
        return a[order]

    air = merge("air")
    start, _ = atmosphere.bounds(d.t)
    if d.times[-1] > start:
        # Driver.read already eased the extension. Interpolate new times from
        # the same corrected line using its existing first and last points.
        first = d.air[d.index(start)]
        for j in np.flatnonzero(
            (combined[order] > start) & np.isin(combined[order], extra["times"])
        ):
            frac = (combined[order][j] - start) / (d.times[-1] - start)
            air[j] = first + frac * (d.air[-1] - first)
    return atmosphere.Driver(
        d.t, combined[order], d.obs, merge("surface"), merge("raw"), air
    )


def get(root: Path, t: int, pin: str) -> atmosphere.Driver:
    stations_dir = root / "unified" / "stations"
    reference = inputs.record(stations_dir, inputs.STATIONS)
    if reference["files"][str(t)] != digest(stations_dir / f"{t}.npz"):
        raise ValueError("Different original forecast")
    d = atmosphere.Driver.read(root, t, False)
    if d.times[-1] > atmosphere.bounds(t)[0]:
        folder = root / "unified" / "tail"
        if inputs.record(folder, inputs.CONTINUE)["files"][str(t)] != digest(
            folder / f"{t}.npy"
        ):
            raise ValueError("Different extension")
    folder = root / "unified" / "wind-lookback"
    record = inputs.record(folder, pin)
    if str(t) not in record["files"]:
        return d
    path = folder / f"{t}.npz"
    if record["files"][str(t)] != digest(path):
        raise ValueError("Lookback changed")
    with np.load(path, allow_pickle=False) as z:
        return assemble(d, z)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
