"""Compute only the FART atmospheric trajectories needed by the training calendar.

The 84-hour FART continuation is used at the same boundary as r29a, in its
own process. The 60-hour process also saves actual recent station reports in
catalog order. No radar volumes or future observations are read here.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.coverage import HORIZON
from pipeline.plains.forecast import Forecaster, interpolate_profiles
from pipeline.plains.observations import instant
from pipeline.plains.records import LAGS, History
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.bridge import EXT, PIN, bounds
from scripts.fart_moisture.forecasts import PINS, Frozen, Inputs
from scripts.fart_unified import calendar

LOG = logging.getLogger(__name__)


def hours(t: int, leads: list[int]) -> np.ndarray:
    if not leads or min(leads) < 1 or max(leads) > 60:
        raise ValueError("Forecast leads outside training interval")
    ids = {0}
    for h in leads:
        ids.update(range(max(0, h - 3), h + 1))
    edge, _ = bounds(t)
    if max(leads) > edge:
        ids.add(edge)
    return np.array(sorted(ids), np.int64)


def plan() -> dict[int, dict[int, np.ndarray]]:
    result = defaultdict(dict)
    for t, rows in calendar.proposals().items():
        result[instant(t).year][t] = hours(t, [r.lead for r in rows])
    return dict(result)


def continuation(ts: np.ndarray, dest: Path, model: Forecaster) -> None:
    if not ts.size:
        return
    data = History.load((int(ts.min()) - 72) // 12 * 12, int(ts.max()))
    for i in range(0, len(ts), 6):
        group = ts[i : i + 6]
        if all((dest / f"{h}.npy").is_file() for h in group):
            continue
        w = data.inputs(group)
        _, a = model.predict(w, np.array([60]))
        curves = interpolate_profiles(w, a)
        for j, t in enumerate(group):
            last = curves[j, bounds(int(t))[1]]
            path = dest / f"{t}.npy"
            if not np.isfinite(last).all():
                raise ValueError("Nonfinite extension")
            with path.with_suffix(".part").open("wb") as f:
                np.save(f, last)
            path.with_suffix(".part").replace(path)


def forward(
    ts: np.ndarray, dest: Path, need: dict[int, np.ndarray], model: Frozen, batch: int
) -> None:
    data = Inputs(int(ts.min()), int(ts.max()))
    before = time.monotonic()
    for i in range(0, len(ts), batch):
        chunk = ts[i : i + batch]
        if all((dest / f"{h}.npz").is_file() for h in chunk):
            continue
        subset = np.unique(np.concatenate([need[t] for t in chunk]))
        w = data.hist.inputs(chunk)
        if not np.array_equal(LAGS[:4], [0, 1, 3, 6]) or not np.array_equal(
            w.hours, chunk
        ):
            raise ValueError("Different observation lag")
        surface, raw, profiles = model.predict(data, chunk, subset)
        raw = interpolate_profiles(w, raw)
        air = interpolate_profiles(w, profiles)
        for j, hour in enumerate(chunk):
            t = int(hour)
            ids = need[t]
            path = dest / f"{t}.npz"
            packed = surface[j, np.searchsorted(subset, ids)]
            if not all(np.isfinite(x).all() for x in (packed, raw[j], air[j])):
                raise ValueError("Invalid predictions")
            with path.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    t=t,
                    times=ids,
                    obs=w.surface[j, :4],
                    observed=t - LAGS[:4],
                    recent=w.upper[j, 0],
                    sonde=t - w.age[j],
                    surface=packed,
                    raw=raw[j, ids],
                    air=air[j, ids],
                )
            path.with_suffix(".part").replace(path)
        if i % (batch * 8) == 0 or i + batch >= len(ts):
            LOG.info(
                "%s %d/%d launches %.1fs",
                instant(int(chunk[0])).year,
                i + len(chunk),
                len(ts),
                time.monotonic() - before,
            )


def run(root: Path, batch: int, limit: int) -> None:
    torch.set_num_threads(1)
    folder = root / "unified" / ("tail" if HORIZON == 84 else "stations")
    folder.mkdir(exist_ok=True, parents=True)
    tables = plan()
    if HORIZON == 84:
        if digest(EXT / "manifest.json") != PIN:
            raise ValueError("Unexpected continuation")
        for k, v in json.loads((EXT / "manifest.json").read_bytes())["files"].items():
            if digest(EXT / k) != v:
                raise ValueError("Unauthenticated extension")
        model = Forecaster([EXT / f"member-{j}.pt" for j in (1, 2, 3)])
    elif HORIZON == 60:
        model = Frozen("mps")
    else:
        raise ValueError("Core horizon")
    method = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "dates": digest(Path(calendar.__file__)),
            "torch": str(torch.__version__),
            "batch": batch,
            "extension": PIN,
            "core": {x.name: p for x, p in PINS.items()},
            "horizon": HORIZON,
            "hours": {
                str(t): v.tolist() for need in tables.values() for t, v in need.items()
            },
        },
    )
    receipts = {}
    for year in sorted(tables, reverse=True):
        need = tables[year]
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Disk budget")
        hours = np.array(sorted(need))
        if HORIZON == 84:
            hours = np.array([t for t in hours if need[t][-1] > bounds(t)[0]])
            continuation(hours[: limit or None], folder, model)
        else:
            forward(hours[: limit or None], folder, need, model, batch)
        if limit:
            return
        ext = ".npy" if HORIZON == 84 else ".npz"
        receipts.update({str(t): digest(folder / f"{t}{ext}") for t in hours})
        LOG.info("%s ready, %d cases", year, len(hours))
    LOG.info(
        "Station archive %s",
        freeze(folder / "receipt.json", {"method": method, "files": receipts}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    run(a.root, a.batch, a.limit)
