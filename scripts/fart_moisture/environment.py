"""Project FART launches onto fixed 3 km radar tiles and a wider pressure grid.

This is a retrospective replay. Use the same terrain, interpolation, spatial
calibration, precipitation, QPF, surface response and upper-air reconciliation
as the release. Transient live adaptations are absent. No forecast depends on
the verifying radar data. The grid center only depends on the radar location.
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

from pipeline.plains import extended_grid as grid
from pipeline.plains import precip
from pipeline.plains.archive import catalog
from pipeline.plains.calibration import Calibration
from pipeline.plains.columns import limit_pressure, surface_anchor
from pipeline.plains.conditions import (
    QPFFastCompanion,
    SurfaceResponseFastCompanion,
    TerrainPhysicsV2bCompanion,
)
from pipeline.plains.forecast import constrain, interpolate_profiles
from pipeline.plains.fusion import Module
from pipeline.plains.interpolation import Analysis
from pipeline.plains.kinematics import Geometry
from pipeline.plains.layer_calibration import LayerCalibration
from pipeline.plains.products import rh
from pipeline.plains.records import target_ids
from pipeline.plains.verification import station_pixels
from scripts.fart_moisture.archive import DESIGN, RADAR, leads
from scripts.fart_moisture.bridge import bounds, bridging
from scripts.fart_moisture.forecasts import BASE, GRID_PINS, check
from scripts.fart_moisture.inputs import restore

LOG = logging.getLogger(__name__)
TILE, WIDTH, STRIDE = 128, 51, 5
OFFSETS = np.array([-11, -9, -6, -3, -1, 0])
GRID_VERSION = 1
# Temperature in °F at the surface, °C aloft. u10/v10 in mph, shear in kt.
FIELDS = (
    "pop",
    "rate",
    "thunder",
    "temp",
    "dew",
    "u10",
    "v10",
    "t850",
    "t500",
    "shear",
    "rh700",
    "omega700",
    "p20",
    "p35",
)


def center(site: dict) -> tuple[int, int]:
    """Align the forcing grid with the same cells in every national cycle."""
    with np.load(RADAR / site["path"], allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))["initial"]
    x, y = grid.transform().transform(meta["lon"], meta["lat"])
    return tuple(
        int(t / grid.SPACING) // STRIDE * STRIDE + STRIDE // 2
        for t in (grid.TOP - y, x - grid.LEFT)
    )


def axes(at: tuple[int, int], size: int, stride: int) -> tuple[np.ndarray, np.ndarray]:
    d = (np.arange(size) - size // 2) * stride
    return tuple(np.meshgrid(at[0] + d, at[1] + d, indexing="ij"))


def inside(index: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    r, c = index
    active = (r >= 0) & (r < grid.HEIGHT) & (c >= 0) & (c < grid.WIDTH)
    active[active] = grid.mask()[r[active], c[active]]
    return active


def geometry(index: tuple[np.ndarray, np.ndarray], mask: np.ndarray) -> Geometry:
    r, c = index
    lon, lat = grid.transform().transform(
        grid.LEFT + grid.SPACING * (c + 0.5),
        grid.TOP - grid.SPACING * (r + 0.5),
        direction="INVERSE",
    )
    return Geometry.from_centers(lon, lat, mask)


class Weights:
    def __init__(self) -> None:
        self.softness = check(BASE)["softness"]
        for release in GRID_PINS:
            check(release)
        self.ids = target_ids(catalog()["surface"])
        self.ref = station_pixels(
            catalog()["surface"], target_ids(catalog()["surface"], in_state=True)
        )
        self.cal = Calibration.load(BASE / "calibration.npz")
        self.terrain = np.load(BASE / "terrain.npy")
        self.layers = LayerCalibration.load(BASE / "layers.npz")
        self.rain = precip.Precipitation.load(BASE / "precip.pt")
        self.response = SurfaceResponseFastCompanion(
            BASE.parent / "fart-response-fast-v1", {}, {}
        )
        self.qpf = QPFFastCompanion(BASE.parent / "fart-qpf-fast-v1", {}, {})
        self.echo = Module.load(BASE / "echo.pt", "echo")


class Grid:
    def __init__(self, release: Weights, at: tuple[int, int], size: int, step: int):
        self.setup(release, axes(at, size, step))

    @classmethod
    def strip(cls, release: Weights, rows: slice, cols: slice) -> Grid:
        part = cls.__new__(cls)
        index = np.meshgrid(
            np.arange(grid.HEIGHT)[rows], np.arange(grid.WIDTH)[cols], indexing="ij"
        )
        part.setup(release, tuple(index))
        return part

    def setup(self, release: Weights, raster: tuple[np.ndarray, np.ndarray]) -> None:
        self.release = release
        self.mask = inside(raster)
        self.geometry = geometry(raster, self.mask) if self.mask.ndim == 2 else None
        self.n = int(self.mask.sum())
        self.transition = None
        idx = tuple(
            np.r_[raw[self.mask], extra] for raw, extra in zip(raster, release.ref)
        )
        self.patch = Analysis(release.ids, idx, softness=release.softness)
        points = self.patch.layout.points
        self.terrain = TerrainPhysicsV2bCompanion(
            BASE.parent / "fart-terrain-v2b", {}, {}, points, release.ids
        )
        self.env = precip.Environment(
            points, np.arange(self.n, len(points)), selection=slice(0, self.n)
        )

    def core(self, surface: np.ndarray, h: int, valid: int) -> np.ndarray:
        w = self.release
        field = self.patch.surface(surface[None], np.array([valid]), w.terrain)[0]
        field = w.cal.apply(constrain(field), h, valid, self.patch.layout)
        return self.terrain.apply(field, valid)

    def profile(self, air: np.ndarray) -> np.ndarray:
        return (self.patch.aloft @ air.reshape(len(air), -1)).reshape(-1, 8, 5)

    def prepare(
        self,
        w0: np.ndarray,
        init: int,
        h: int,
        surface: np.ndarray,
        anchors: np.ndarray,
        air: np.ndarray,
        fine: bool,
    ) -> tuple:
        w = self.release
        valid = init + h
        core = self.core(surface, h, valid)
        x = self.env.features(
            np.array([valid]),
            np.array([h]),
            core[None],
            self.profile(anchors)[None],
            w0,
        )[0]
        p = core[: self.n, precip.PRIOR]
        fields = w.response.apply(h, core[: self.n], x)
        extra = ()
        if fine:
            cond = w.rain.predict(x, p)
            fields, _ = w.rain.update(h, fields, cond)
            rate = w.qpf.predict(x, p)
            _, echo = w.echo.predict(h, init, core[: self.n], np.empty(0), None)
            echo[:, 1] = np.minimum(echo[:, 0], echo[:, 1])
            extra = (fields, rate, echo)
        upper = self.profile(air)[: self.n]
        ground = surface_anchor(fields, self.patch.elev[: self.n], upper)
        if self.transition is not None and h > self.transition[0]:
            start, end, delta = self.transition
            upper += delta * ((end - h) / (end - start))
            limit_pressure(ground, upper)
        else:
            w.layers.reconcile(
                ground, upper, np.full(self.n, valid), np.full(self.n, h)
            )
        return ground, upper, extra

    def begin(
        self,
        observed: np.ndarray,
        init: int,
        times: np.ndarray,
        surface: np.ndarray,
        anchors: np.ndarray,
        air: np.ndarray,
    ) -> np.ndarray:
        """Ease the last layer correction identically to the publication path."""
        self.transition = None
        w0 = self.env.initial(observed)
        start, end = bounds(init)
        if times[-1] > start:
            i = int(np.flatnonzero(times == start)[0])
            _, corrected, _ = self.prepare(
                w0, init, start, surface[i], anchors[i], air[i], False
            )
            self.transition = (start, end, corrected - self.profile(air[i])[: self.n])
        return w0

    def scatter(self, data: np.ndarray) -> np.ndarray:
        packed = np.full((*self.mask.shape, data.shape[-1]), np.nan, np.float16)
        packed[self.mask] = data
        return packed


def station_launch(root: Path, job: dict) -> tuple:
    """Restore the same ensemble anchors for a raster or scattered locations."""
    st = restore(root, job["issue"])
    with np.load(root / "stations" / f"{job['key']}.npz") as f:
        times = f["times"]
        if (
            int(f["issue"]) != job["issue"]
            or int(f["design"]) != DESIGN
            or not np.array_equal(times, leads(job["lead"]))
        ):
            raise ValueError("Incorrect station record")
        raw = interpolate_profiles(st, f["anchors"][None])[0, times]
        air = interpolate_profiles(st, f["air"][None])[0, times]
        surface = f["surface"]
    init = int(st.hours[0])
    if bridging(job):
        start, end = bounds(init)
        later = np.load(root / "bridge" / f"{init}.npy")
        base = air[int(np.flatnonzero(times == start)[0])]
        for i in np.flatnonzero(times > start):
            weight = (int(times[i]) - start) / (end - start)
            air[i] = base * (1 - weight) + later * weight
    return st, init, times, surface, raw, air


class Area:
    def __init__(self, weights: Weights, at: tuple[int, int]) -> None:
        self.at = at
        self.image = Grid(weights, at, TILE, 1)
        self.air = Grid(weights, at, WIDTH, STRIDE)

    def forecast(self, root: Path, job: dict) -> dict:
        st, init, times, surface, raw, air = station_launch(root, job)
        coarse = self.air
        c0 = coarse.begin(st.surface[:, 0], init, times, surface, raw, air)
        history = []
        for i in OFFSETS - 1:
            ground, upper, _ = coarse.prepare(
                c0, init, int(times[i]), surface[i], raw[i], air[i], False
            )
            # Store pressure as an anomaly for finer float16 precision.
            ground[:, 0] -= 925.0
            history.append(
                coarse.scatter(
                    np.column_stack((ground, upper[:, :5].reshape(coarse.n, -1)))
                )
            )
        area = self.image
        w0 = area.begin(st.surface[:, 0], init, times, surface, raw, air)
        last, _up, _ = area.prepare(
            w0, init, int(times[-2]), surface[-2], raw[-2], air[-2], False
        )
        s, u, (weather, rate, echo) = area.prepare(
            w0, init, int(times[-1]), surface[-1], raw[-1], air[-1], True
        )
        omega = area.geometry.pressure_motion(s, u, last[:, 0])
        humidity = np.where(u[:, 2, 4] > s[:, 5], rh(u[:, 2, 0], u[:, 2, 1]), np.nan)
        shear = np.hypot(*(u[:, 3, 2:4] - u[:, 1, 2:4]).T)
        # These are the original SharpNet conditioning channels. Buried
        # levels are separately excluded when building the moisture state.
        fields = np.column_stack(
            (
                weather[:, 10],
                rate,
                weather[:, 13],
                weather[:, :4],
                u[:, 1, 0],
                u[:, 3, 0],
                shear,
                humidity,
                omega,
                echo,
            )
        )
        if (
            fields.shape != (area.n, len(FIELDS))
            or not np.isfinite(fields[:, :10]).all()
        ):
            raise ValueError("Invalid echo input")
        return {
            "grid_version": GRID_VERSION,
            "init": init,
            "times": times[OFFSETS - 1],
            "at": self.at,
            "levels": np.stack(history),
            "fine": area.scatter(fields),
        }


def work(root: Path, years: list[int], group: str) -> dict:
    result = defaultdict(list)
    plan = json.loads((root / f"{group}.json").read_bytes())
    if plan["version"] != DESIGN:
        raise ValueError("Incorrect archive version")
    for j in plan["cases"]:
        if j["year"] in years:
            for s in j["sites"]:
                result[s["site"]].append((j, s))
    return dict(sorted(result.items()))


def environment_file(root: Path, name: str, job: dict) -> Path:
    return (
        root
        / ("environment-joined" if bridging(job) else "environment")
        / name
        / f"{job['key']}.npz"
    )


def generate(
    root: Path,
    years: list[int],
    group: str,
    shard: int,
    shards: int,
    limit: int,
    bridge_only: bool = False,
) -> None:
    model = Weights()
    start = time.monotonic()
    total = 0
    for i, (name, items) in enumerate(work(root, years, group).items()):
        if i % shards != shard:
            continue
        missing = [
            (j, s)
            for j, s in items
            if (not bridge_only or bridging(j))
            and not environment_file(root, name, j).exists()
        ]
        if not missing:
            continue
        if shutil.disk_usage(root).free < 16 * 1024**3:
            raise OSError("Reserve 16 GiB for Mac weather work")
        at = center(missing[0][1])
        area = Area(model, at)
        for k, (j, s) in enumerate(missing):
            if max(abs(x - y) for x, y in zip(at, center(s))) > STRIDE:
                raise ValueError("Radar location changed")
            bundle = area.forecast(root, j)
            dest = environment_file(root, name, j)
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(f, **bundle)
            dest.with_suffix(".part").replace(dest)
            total += 1
            if total <= 3 or total % 60 == 0 or k + 1 == len(missing):
                elapsed = time.monotonic() - start
                LOG.info(
                    "%s %s %d/%d %d grids %.2fs, %.3fs each, %.2f MB",
                    name,
                    j["key"],
                    k + 1,
                    len(missing),
                    total,
                    elapsed,
                    elapsed / total,
                    dest.stat().st_size / 1e6,
                )
            if limit and total >= limit:
                return
        del area


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--group", choices=["main", "replication"], default="main")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--bridge-only", action="store_true")
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("Invalid shard")
    torch.set_num_threads(1)
    generate(a.root, a.years, a.group, a.shard, a.shards, a.limit, a.bridge_only)


if __name__ == "__main__":
    main()
