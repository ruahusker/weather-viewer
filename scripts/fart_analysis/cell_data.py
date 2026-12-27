"""Recover the forecast environment for each F04-12 preblend patch.

This code reads only FART station forecasts and the two saved forecasts
for the cell study. Radar measurements are in separate directories.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import columns, thermo
from pipeline.plains.kinematics import KNOT
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture.environment import TILE, Grid, Weights

LOG = logging.getLogger(__name__)
FORECASTS = {
    "development": "5de422e978ecbfe24eda3bedc4ff290ef8f272a8c4638311cfb555dcb0e036db",
    "v2a": "c97b9980219495dac8613e5583745f0874030b96290e48643fc67e35e244ad3d",
    "v2b": "9e031ecc8bef64a5516475cdb86fd8634b15452baf3cdd2a2cbfe6d0736ef172",
}
CHANNELS = (
    "temperature",
    "dew",
    "wetbulb",
    "pressure",
    "cape",
    "cin",
    "lcl_m",
    "lifted",
    "pwat",
    "u10",
    "v10",
    "usteer",
    "vsteer",
    "thunder",
    "dx",
    "dy",
    "ex",
    "ey",
)
STATE = None


def roster(d: Path) -> tuple:
    folder = d / "sharpen-2574"
    if digest(folder / "receipt.json") != FORECASTS[d.name]:
        raise ValueError("Unknown archived predictions")
    rec = read(folder / "receipt.json")
    config = read(folder / "config.json")
    station = d / "stations/weather.json"
    tracking = d / "tracked/forecasts.json"
    if (
        digest(folder / "config.json") != rec["config"]
        or digest(station) != config["weather"]
        or digest(tracking) != config["radar"]
    ):
        raise ValueError("Mismatched forecast weather")
    return rec["files"], read(station)["files"], dict(read(tracking)["files"])


def settings(work: Path) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    release = Weights()
    cache = lru_cache(maxsize=5)(lambda xy: Grid(release, xy, TILE, 1))
    STATE = (work, cache)


def parcel(ground: np.ndarray, air: np.ndarray) -> tuple:
    p, t, d, u, v, z = ground.T
    dew = np.minimum(t, d)
    tw = thermo.wet_bulb(t, dew, p)
    levels, _ = columns.linear(ground, air)
    a = thermo.lift(p, t + 273.15, dew + 273.15, levels, ground_z=z)
    # Mass-weight the middle-tropospheric steering wind. Terrain can
    # exclude the lower or even the middle level. Never use the map fill.
    valid = (np.array([850, 700, 500])[None, :] < p[:, None]) & (
        air[:, 1:4, 4] > z[:, None]
    )
    weights = valid * np.array([0.25, 0.5, 0.25], "f")
    total = weights.sum(-1, keepdims=True)
    upper = (air[:, 1:4, 2:4] * weights[..., None]).sum(1) / np.maximum(0.01, total)
    uv = np.where(total > 0, upper, ground[:, 3:5]) * KNOT
    return (
        t,
        dew,
        tw,
        p,
        a["cape"],
        a["cin"],
        a["lcl"] * 0.3048,
        a["lifted_index"],
        a["pwat"],
        u * KNOT,
        v * KNOT,
        uv[:, 0],
        uv[:, 1],
    )


def prepare(g: Grid, path: Path, t: int, h: int, row: dict) -> np.ndarray:
    with np.load(path, allow_pickle=False) as x:
        if int(x["issue"]) != t or int(x["lead"]) != h:
            raise ValueError("Wrong issue")
        flags = x["wet"]
        obs = np.full((1, len(flags), 16), np.nan, "f")
        obs[0, :, 12:16] = flags
        ground, air, (w, rate, _) = g.prepare(
            g.env.initial(obs), t, h, x["surface"], x["raw"], x["air"], True
        )
    i, j = row["i"], row["j"]
    if not g.mask[i, j].all():
        raise ValueError("Outside forecast")
    ids = (np.cumsum(g.mask).reshape(g.mask.shape) - 1)[i, j]
    if (
        np.max(abs(w[ids, 10] - row["pop"])) > 0.003
        or np.max(abs(rate[ids] - row["rate"])) > 0.003
    ):
        raise ValueError("Archived atmosphere not reproduced")
    geo = g.geometry
    vectors = [
        k[i, j] * 3000
        for k in (geo.col_east, geo.row_east, geo.col_north, geo.row_north)
    ]
    x = np.column_stack((*parcel(ground[ids], air[ids]), w[ids, 13], *vectors)).astype(
        "f"
    )
    if x.shape != (len(i), len(CHANNELS)) or not np.isfinite(x).all():
        raise ValueError("Incomplete weather")
    return x


def process(args: tuple) -> tuple:
    work, cache = STATE
    cohort, name, sha, weather, sig = args
    folder = work / cohort
    key = folder / "sharpen-2574" / name
    if digest(key) != sha:
        raise ValueError("Changed weather")
    dest = work / "columns" / cohort / name
    with np.load(key, allow_pickle=False) as z:
        row = {
            k: z[k]
            for k in ("at", "day", "issue", "lead", "site", "i", "j", "pop", "rate")
        }
    day = int(row["day"])
    stamp = folder / "stations" / f"{day}.npz"
    if name != f"{day}-{row['site']}.npz" or digest(stamp) != weather:
        raise ValueError("Shifted case")
    if not dest.exists():
        x = prepare(
            cache(tuple(row["at"])), stamp, int(row["issue"]), int(row["lead"]), row
        )
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, fields=x, pin=sig, source=sha, weather=weather)
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as f:
        if (
            str(f["pin"]) != sig
            or str(f["source"]) != sha
            or str(f["weather"]) != weather
            or f["fields"].shape != (len(row["i"]), len(CHANNELS))
        ):
            raise ValueError("Stale forecast")
    return cohort, name, digest(dest)


def run(root: Path, workers: int) -> None:
    work = root / "early"
    output = work / "columns"
    output.mkdir(exist_ok=True)
    sig = freeze(
        output / "method.json",
        {
            "code": digest(Path(__file__)),
            "inputs": FORECASTS,
            "thermo": digest(Path(thermo.__file__)),
            "columns": digest(Path(columns.__file__)),
            "channels": CHANNELS,
        },
    )
    tasks = []
    expected = {}
    files = {}
    for cohort in FORECASTS:
        inputs, stations, _ = roster(work / cohort)
        files[cohort] = {}
        expected[cohort] = len(inputs)
        (output / cohort).mkdir(exist_ok=True)
        for name, h in sorted(inputs.items(), key=lambda x: x[0][9:]):
            tasks.append((cohort, name, h, stations[name[:8] + ".npz"], sig))
    begin = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=settings, initargs=(work,)
    ) as pool:
        for i, (sample, name, s) in enumerate(pool.map(process, tasks), 1):
            files[sample][name] = s
            if i == 1 or i % 160 == 0 or i == len(tasks):
                LOG.info(
                    "%d/%d %s %.1fs", i, len(tasks), sample, time.monotonic() - begin
                )
            if len(files[sample]) == expected[sample]:
                LOG.info(
                    "Air %s %s",
                    sample,
                    freeze(
                        output / sample / "receipt.json",
                        {"method": sig, "files": files[sample]},
                    ),
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 8))
    a = p.parse_args()
    run(a.root, a.workers)
