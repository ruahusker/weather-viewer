"""Paired FART forecast replays with the published, omitted and aligned terrain terms.

This script needs only the CRN sites' geographic metadata. The thermometer
readings are joined in an independent verifier after forecast completion.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from pipeline.plains import precip
from pipeline.plains.archive import catalog
from pipeline.plains.conditions import TerrainPhysicsV2bCompanion
from pipeline.plains.forecast import constrain, interpolate_profiles
from pipeline.plains.interpolation import xy
from pipeline.plains.records import coordinates
from scripts.fart_moisture import terrain_static
from scripts.fart_moisture.environment import Weights
from scripts.fart_moisture.forecasts import Frozen, Inputs, sha
from scripts.fart_moisture.points import SiteGrid
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.terrain_fit import TERRAIN_SHA
from scripts.fart_moisture.terrain_transfer import LOCK

LOG = logging.getLogger(__name__)
LOCATIONS = "5f4f77f8b2b2e00c7a08f23b62ce609e4627f632af1b3c0cf019e42a3c8c60ca"
LEADS = (1, 3, 6, 12, 18, 24, 36, 48, 60)
ARMS = ("r28a", "omitted", "registered")
COLUMNS = ("temperature", "dew_point", "pop", "amount", "core_temperature")


def calendar() -> np.ndarray:
    """Two issues per day, 12 hours apart. Vary UTC hour across the year."""
    d = np.arange(timestamp(2026) // 24 + 5, timestamp(2027) // 24 - 19)
    t = 24 * d + np.random.default_rng(270142).integers(0, 12, len(d))
    return np.column_stack((t, t + 12)).ravel()


class Registered(TerrainPhysicsV2bCompanion):
    """Run the same temperature calculation on the correct grid, with refitted weights."""

    def __init__(self, folder: Path, points: np.ndarray, ids: np.ndarray) -> None:
        if (
            sha(folder / "candidate.json") != LOCK
            or sha(folder / "terrain.npy") != TERRAIN_SHA
        ):
            raise ValueError("Unknown temperature coefficients or grid")
        model = json.loads((folder / "candidate.json").read_bytes())
        p = model["aligned"]["settings"]
        self.coef_t = np.asarray(model["aligned"]["coef"], "f")
        self.clamp_f = float(model["clamp"])
        self.d0_km = float(p["d0"])
        self.s_km = float(p["s"])
        stations = xy(coordinates(catalog()["surface"])[ids])
        self.distance = cKDTree(stations).query(xy(points[:, :3]))[0].astype("f")
        taper = np.exp(-((np.maximum(self.distance - self.d0_km, 0) / self.s_km) ** 2))
        self.keep = np.flatnonzero(taper > 1.0e-4)
        self.taper = taper[self.keep]
        self.lons = points[self.keep, 0].astype("f")
        y = points[self.keep, 1].astype("f")
        features = np.load(folder / "terrain.npy", mmap_mode="r", allow_pickle=False)
        d = terrain_static.sample(features, self.lons, y)
        self.tpi6 = np.clip(d["tpi_6km"], -150.0, 150.0) / 100.0
        self.tpi24 = np.clip(d["tpi_24km"], -200.0, 200.0) / 100.0
        self.rough = np.clip(d["rough_9km"], 0.0, 300.0) / 150.0
        self.sx = np.clip(d["slope_x"], -0.15, 0.15) / 0.10
        self.sy = np.clip(d["slope_y"], -0.15, 0.15) / 0.10
        self.coast = np.exp(-np.clip(d["coast_km"], 0.0, 400.0) / 40.0)


def forecast(
    grid: SiteGrid,
    initial: np.ndarray,
    surface: np.ndarray,
    anchor: np.ndarray,
    valid: int,
    h: int,
    updated: Registered,
    compare: bool = False,
) -> np.ndarray:
    """Carry each independent terrain branch through the atmospheric response."""
    n = grid.n
    w = grid.release
    raw = grid.patch.surface(surface[None], np.array([valid]), w.terrain)[0]
    raw = w.cal.apply(constrain(raw), h, valid, grid.patch.layout)
    original = grid.terrain.apply(raw.copy(), valid)
    new = updated.apply(raw.copy(), valid)
    if (
        not np.array_equal(original[:, 2:], new[:, 2:])
        or np.any(new[:, 1] > new[:, 0])
        or np.max(abs(new[:, 0] - raw[:, 0])) > updated.clamp_f + 1.0e-4
    ):
        raise ValueError("Terrain correction violated physical limits")
    aloft = grid.profile(anchor)
    results = []
    for core in (original, raw, new):
        features = grid.env.features(
            np.array([valid]), np.array([h]), core[None], aloft[None], initial
        )[0]
        prior = core[:n, precip.PRIOR]
        f = w.response.apply(h, core[:n], features)
        corrected, _ = w.rain.update(h, f, w.rain.predict(features, prior))
        amount = w.qpf.predict(features, prior)
        results.append(
            np.column_stack((corrected[:, :2], corrected[:, 10], amount, core[:n, 0]))
        )
    if compare:
        _, _, (f, rate, _) = grid.prepare(
            initial, valid - h, h, surface, anchor, anchor, True
        )
        np.testing.assert_array_equal(
            results[0][:, :4], np.column_stack((f[:, :2], f[:, 10], rate))
        )
    return np.stack(results)


def run(folder: Path, batch: int, limit: int, device: str) -> None:
    started = time.monotonic()
    path = folder / "positions.json"
    dest = folder / ("pilot.npz" if limit else "predictions.npz")
    if dest.exists() or sha(path) != LOCATIONS:
        raise ValueError("Existing predictions or mismatched sites")
    sites = json.loads(path.read_bytes())
    target = SiteGrid(Weights(), sites)
    predictor = Registered(folder, target.patch.layout.points, target.release.ids)
    t = calendar()
    if limit:
        t = t[:limit]
    x = Inputs(int(t[0]), int(t[-1]))
    model = Frozen(device)
    leads = np.array([0, *LEADS])
    out = np.empty((len(t), len(LEADS), len(ARMS), target.n, len(COLUMNS)), "f")
    for j in range(0, len(t), batch):
        issue = t[j : j + batch]
        surface, air, _ = model.predict(x, issue, leads)
        window = x.hist.inputs(issue)
        raw = interpolate_profiles(window, air)
        for b, init in enumerate(issue):
            initial = target.env.initial(window.surface[b : b + 1, 0])
            for k, h in enumerate(LEADS):
                out[j + b, k] = forecast(
                    target,
                    initial,
                    surface[b, k + 1],
                    raw[b, h],
                    int(init) + h,
                    h,
                    predictor,
                    compare=(j == 0 and b == 0),
                )
        if not j or (j + batch) % (batch * 10) == 0 or j + batch >= len(t):
            LOG.info(
                "%d/%d %.1f s",
                min(len(t), j + batch),
                len(t),
                time.monotonic() - started,
            )
    if not np.isfinite(out).all() or np.any(out[..., 1] > out[..., 0] + 0.001):
        raise ValueError("Invalid prediction")
    tmp = dest.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            forecast=out,
            t=t,
            leads=LEADS,
            columns=COLUMNS,
            arms=ARMS,
            distance=predictor.distance[: target.n],
            lock=LOCK,
            locations=LOCATIONS,
            device=device,
            code=sha(Path(__file__)),
            pilot=bool(limit),
        )
    tmp.replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--batch", type=int, choices=range(1, 9), default=4)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.directory, a.batch, a.limit, a.device)
