"""Reconstruct the frozen historical FART liquid and snow fields on the M5.

No later measurements are read here. The station sample checks the match to
the previously scored hourly water pathway on another machine.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import columns, products, winter
from pipeline.plains.columns import Interpolator
from pipeline.plains.products import temperatures
from pipeline.plains.winter import SnowWindows, warmest_k
from scripts.fart_analysis import drivers
from scripts.fart_astra import daily_extract as ex
from scripts.fart_astra import runner as r
from scripts.fart_moisture import environment, points
from scripts.fart_moisture.forecasts import BASE

LOG = logging.getLogger(__name__)
DRIVERS = "40fcc35a3ced34e70deead7968140b6bfe6b6ba7be19adf51525028d08666e12"


def source() -> dict:
    return {
        m.__name__: r.sha(Path(m.__file__))
        for m in (columns, products, winter, drivers, ex, r, environment, points)
    } | {"control": r.sha(Path(__file__)), "vertical": r.sha(BASE / "vertical.npz")}


@lru_cache(maxsize=1)
def networks() -> tuple:
    torch.set_num_threads(1)
    return points.Weights(), Interpolator.load(BASE / "vertical.npz")


def retrieve(j: Path, t: int):
    meta = r.read(j / "storm/reserve/stations-receipt.json", DRIVERS)["files"][str(t)]
    if r.sha(drivers.archive(j, t)) != meta["driver"] or (
        meta["extension"] and r.sha(j / "bridge" / f"{t}.npy") != meta["extension"]
    ):
        raise ValueError("Historical forecast inputs changed")
    return drivers.Driver.load(j, t)


def compute(
    j: Path, t: int, lead: np.ndarray, pixel: np.ndarray, stations: np.ndarray
) -> tuple:
    if len(stations) != r.SITES or len(pixel) != len(lead):
        raise ValueError("Wrong station or gauge count")
    d = retrieve(j, t)
    weights, profile = networks()
    unique, inverse = np.unique(np.concatenate((pixel, stations)), return_inverse=True)
    inverse = inverse.ravel()
    loc, sensor = inverse[: len(pixel)], inverse[len(pixel) :]
    y, x = np.unravel_index(unique, r.SHAPE)
    grid = points.SiteGrid(weights, {"rows": y.tolist(), "cols": x.tolist()})
    w0 = grid.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)
    n = grid.n
    terrain = grid.patch.elev[:n]
    wet = temperatures(grid.core(d.surface[0], 0, t)[:n], terrain)["wet_bulb_2m"]
    windows = SnowWindows(n)
    precip = np.zeros((60, n), "f")
    target = np.full((len(pixel), 3), np.nan, "d")
    for h in range(1, 61):
        s, u, (fields, liquid, _) = grid.prepare(
            w0, t, h, d.surface[h], d.raw[h], d.air[h], True
        )
        precip[h - 1] = np.clip(liquid, 0, 8)
        levels = profile.profile(s, u, np.full(n, t + h))
        inputs = {
            "wet_bulb_2m": temperatures(fields, terrain)["wet_bulb_2m"],
            "precip": precip[h - 1],
            "precip_12h": precip[max(0, h - 12) : h].sum(0),
        }
        windows.update(h, inputs, wet, warmest_k(s, levels))
        wet = inputs["wet_bulb_2m"]
        if h >= 24:
            ids = np.flatnonzero(lead == h)
            if len(ids):
                k = loc[ids]
                target[ids, 0] = precip[h - 24 : h, k].sum(0, dtype=np.float64)
                target[ids, 1] = inputs["snow_10to1_24hr"][k]
                target[ids, 2] = inputs["kuchera_24hr"][k]
    if (
        not np.isfinite(target).all()
        or target.min() < 0
        or not np.isfinite(precip).all()
    ):
        raise ValueError("Missing or invalid computed amount")
    return target, precip[:, sensor] * 25.4


def issue(j: Path, sig: str, key: str) -> str:
    start = time.monotonic()
    root = j / "unified/qc/astra/batch"
    folder = root / "daily"
    task = r.read(folder / "plan.json", sig)
    if task["archive"] != ex.ARCHIVE or task["extract"] != r.sha(Path(ex.__file__)):
        raise ValueError("Changed request")
    spec = task["spec"]
    plan = r.read(root / (spec + ".json"), spec)
    stations = np.array(plan["station_pixels"])
    out = folder / "control"
    out.mkdir(exist_ok=True, parents=True)
    where = folder / "locations" / f"{key}.npz"
    item = task["issues"][key]
    if r.sha(where) != item["locations"] or not item["n"]:
        raise ValueError("Invalid sampling list")
    lead, pixel = ex.positions(where, r.SHAPE)
    name = out / f"{key}.npy"
    compare = out / f"asos-{key}.npy"
    marker = out / f"{key}.json"
    header = {
        "issue": key,
        "spec": sig,
        "inputs": DRIVERS,
        "n": len(lead),
        "code": source(),
    }
    if marker.exists():
        import json

        prev = json.loads(marker.read_bytes())
        if (
            any(prev[k] != v for k, v in header.items())
            or prev["file"] != r.sha(name)
            or prev["asos"] != r.sha(compare)
        ):
            raise ValueError("Different archive control")
        return r.sha(marker)
    amounts, measure = compute(j, int(key), lead, pixel, stations)
    ex.save(name, amounts)
    ex.save(compare, measure)
    return r.save(
        marker,
        {
            **header,
            "file": r.sha(name),
            "asos": r.sha(compare),
            "elapsed": time.monotonic() - start,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("plan")
    p.add_argument("--first", action="store_true")
    p.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    args = p.parse_args()
    folder = args.j / "unified/qc/astra/batch/daily"
    cfg = r.read(folder / "plan.json", args.plan)
    keys = sorted(k for k, v in cfg["issues"].items() if v["n"])
    if args.first:
        keys = keys[:1]
    receipts = {}
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = [workers.submit(issue, args.j, args.plan, k) for k in keys]
        for i, (key, job) in enumerate(zip(keys, jobs, strict=True)):
            receipts[key] = job.result()
            LOG.info("Recovered %d/%d %s", i + 1, len(keys), key)
    path = folder / "control" / ("first.json" if args.first else "all.json")
    LOG.info(
        "Archive reference %s", r.save(path, {"spec": args.plan, "records": receipts})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
