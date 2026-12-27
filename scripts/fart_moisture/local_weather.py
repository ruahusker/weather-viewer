"""Make station forecasts for learning terrain and surface weather errors.

The station manifest uses observation times, positions and heights alone.
The separate label code can later reject reports failing sensor quality tests.
It cannot replace stations according to the outcome or rank by forecast error.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from pipeline.plains import cwop, precip
from pipeline.plains import extended_grid as grid
from pipeline.plains.archive import catalog
from pipeline.plains.forecast import constrain, interpolate_profiles
from pipeline.plains.interpolation import xy
from pipeline.plains.records import coordinates
from pipeline.plains.train_terrain_physics_v2 import _parse_cwop_hour
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import Frozen, Inputs, sha
from scripts.fart_moisture.points import SiteGrid
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.terrain_fit import TERRAIN_SHA
from scripts.fart_moisture.terrain_trials import LOCATIONS

LOG = logging.getLogger(__name__)
SIZE = 2048
VERSION = 1


def station_positions(rows: np.ndarray, valid: int) -> tuple:
    # Match the half-kilometer duplicate rule in the existing CWOP screener,
    # then choose one representative report per 3 km forecast cell.
    loc = np.column_stack([rows[k] for k in ("lon", "lat", "height")])
    bucket = np.floor(cwop.projected(loc)[:, :2] / 0.5).astype(np.int32)
    recent = np.argsort(-rows["time"], kind="stable")
    _, u = np.unique(bucket[recent], axis=0, return_index=True)
    take = recent[u]
    x, y = grid.transform().transform(*loc[take, :2].astype(float).T)
    r = np.floor((grid.TOP - y) / grid.SPACING).astype(int)
    c = np.floor((x - grid.LEFT) / grid.SPACING).astype(int)
    ix = np.flatnonzero((r >= 0) & (r < grid.HEIGHT) & (c >= 0) & (c < grid.WIDTH))
    ix = ix[grid.mask()[r[ix], c[ix]]]
    rng = np.random.default_rng(valid + 308161)
    order = rng.permutation(ix)
    _, unique = np.unique(r[order] * grid.WIDTH + c[order], return_index=True)
    subset = order[unique]
    selection = np.sort(rng.choice(subset, size=min(SIZE, len(subset)), replace=False))
    if not len(selection):
        raise ValueError("Missing private sensors")
    return r[selection], c[selection], take[selection], selection


def leads(valid: int) -> np.ndarray:
    rng = np.random.default_rng(63597 + valid)
    return np.array(
        [
            rng.integers(low, high + 1)
            for low, high in [(1, 5), (6, 13), (14, 30), (31, 60)]
        ],
        int,
    )


def dates(folder: Path, year: int) -> list:
    files = sorted(folder.glob(f"{year}*.npy"))
    dates = [(_parse_cwop_hour(f), f) for f in files]
    return [
        (v, f)
        for v, f in dates
        if timestamp(year) + 96 <= v < timestamp(year + 1) - 24 * 12
    ]


def assess(
    target: SiteGrid,
    anchor: np.ndarray,
    core: np.ndarray,
    h: int,
    valid: int,
    initial: np.ndarray,
) -> np.ndarray:
    w = target.release
    n = target.n
    features = target.env.features(
        np.array([valid]), np.array([h]), core[None], anchor[None], initial
    )[0]
    prior = core[:n, precip.PRIOR]
    response = w.response.apply(h, core[:n], features)
    return w.rain.update(h, response, w.rain.predict(features, prior))[0]


def predict(
    target: SiteGrid,
    valid: int,
    hs: np.ndarray,
    x: Inputs,
    model: Frozen,
    compare: bool,
) -> tuple:
    w = target.release
    issues = valid - hs
    surface, air, _ = model.predict(x, issues, np.r_[0, hs])
    window = x.hist.inputs(issues)
    raw = interpolate_profiles(window, air)
    states, release, dropped = [], [], []
    for j, h in enumerate(hs):
        h = int(h)
        initial = target.env.initial(window.surface[j : j + 1, 0])
        surf = surface[j, j + 1]
        point = target.patch.surface(surf[None], np.array([valid]), w.terrain)[0]
        core = w.cal.apply(constrain(point), h, valid, target.patch.layout)
        adjusted = target.terrain.apply(core.copy(), valid)
        upper = target.profile(raw[j, h])
        base = assess(target, upper, adjusted, h, valid, initial)
        plain = assess(target, upper, core, h, valid, initial)
        if compare:
            _, _, (original, _, _) = target.prepare(
                initial, int(issues[j]), h, surf, raw[j, h], raw[j, h], True
            )
            np.testing.assert_array_equal(original, base)
        states.append(core[: target.n])
        release.append(base)
        dropped.append(plain)
    return tuple(np.stack(a) for a in (states, release, dropped))


def forecast(root: Path, folder: Path, year: int, device: str, pilot: bool) -> None:
    if (
        sha(root / "positions.json") != LOCATIONS
        or sha(root / "terrain.npy") != TERRAIN_SHA
    ):
        raise ValueError("Unexpected station inventory or raster")
    start = time.monotonic()
    sites = json.loads((root / "positions.json").read_bytes())
    raster = np.load(root / "terrain.npy", mmap_mode="r", allow_pickle=False)
    roster = dates(folder, year)
    if not roster:
        raise ValueError("No station dates")
    stamp = sha(Path(__file__))
    dest = root / ("test-cells" if pilot else "cells") / str(year)
    dest.mkdir(exist_ok=True, parents=True)
    archive = Inputs(roster[0][0] - 60, roster[-1][0])
    weights = Weights()
    model = Frozen(device)
    near = cKDTree(xy(coordinates(catalog()["surface"])[weights.ids]))
    if pilot:
        roster = roster[:2]
    for i, (valid, file) in enumerate(roster):
        filename = dest / f"{valid}.npz"
        if filename.exists():
            with np.load(filename, allow_pickle=False) as f:
                if (
                    str(f["code"]) != stamp
                    or str(f["sites"]) != sha(file)
                    or int(f["valid"]) != valid
                    or not np.array_equal(f["leads"], leads(valid))
                ):
                    raise ValueError("Old forecasts differ")
            continue
        if shutil.disk_usage(dest).free < 12 * 2**30:
            raise OSError("Preserve reserve")
        data = np.load(file, allow_pickle=False, mmap_mode="r")
        r, c, indices, chosen = station_positions(data, valid)
        a, b = np.r_[sites["rows"], r], np.r_[sites["cols"], c]
        target = SiteGrid(weights, {"rows": a.tolist(), "cols": b.tolist()})
        hs = leads(valid)
        state, old, plain = predict(target, valid, hs, archive, model, pilot or i == 0)
        points = target.patch.layout.points[: target.n]
        static = raster[a, b]
        dist = near.query(xy(points[:, :3]))[0].astype("f")
        if not all(
            np.isfinite(x).all() for x in (state, old, plain, points, dist, static)
        ):
            raise ValueError("Missing local predictions")
        with filename.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f,
                code=stamp,
                sites=sha(file),
                valid=valid,
                leads=hs,
                points=points,
                static=static,
                distance=dist,
                indices=indices,
                chosen=chosen,
                core=state,
                release=old,
                plain=plain,
                version=VERSION,
            )
        filename.with_suffix(".part").replace(filename)
        if not i or (i + 1) % 10 == 0 or i + 1 == len(roster):
            LOG.info(
                "Station forecasts %s %d/%s %.1fs",
                year,
                i + 1,
                len(roster),
                time.monotonic() - start,
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cwop", type=Path)
    p.add_argument("year", type=int, choices=[2024, 2025, 2026])
    p.add_argument("--device", default="mps", choices=["mps", "cpu"])
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    forecast(a.root, a.cwop, a.year, a.device, a.pilot)
