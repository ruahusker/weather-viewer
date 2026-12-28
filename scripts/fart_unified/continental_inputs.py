"""Forecast-only 12 km inputs for private tests on the full 3 km domain.

Use one issued FART grid, archived launch-time station snapshots and two
paired ABI observations. Reconstruct the original feature definitions on
a continuous lattice, without a tile ID or a verification coverage mask.
The surface fields have publication precision. This estimates engineering
cost and edge behaviour, not accuracy. No new output goes to the viewer.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import csr_matrix

from pipeline.plains import extended_grid as grid
from pipeline.plains.observations import LEVELS, instant
from pipeline.plains.products import rh
from scripts.fart_analysis.calendar import digest
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.national import public_weather
from scripts.fart_storm import archive
from scripts.fart_unified import features as f
from scripts.fart_unified import local, satellite

STAMP = "2026122810"
ISSUE = 499570
OBS = "8212307b2d5a6aa55c31103c8786404025d732c937d3d4fa4ffa739750b1f737"
CLOUD = "72fe0f9507fe7a75723e04ccb520476d849a5019e691f78739c4ec0115ff1348"
STEP = f.STEP
# Divisible by 32 native cells for the 96 km area head.
SIZE = tuple(((n + 31) // 32) * 32 for n in (grid.HEIGHT, grid.WIDTH))
EDGE = np.s_[: grid.HEIGHT, : grid.WIDTH]


def directory(root: Path) -> Path:
    return root / "unified" / "continental" / STAMP


def load_launch(root: Path) -> tuple:
    folder = directory(root)
    meta = archive.read(folder / "stations.json", OBS)
    if (
        meta["stamp"] != STAMP
        or not ISSUE * 3600 <= meta["anchor"] < ISSUE * 3600 + 2400
    ):
        raise ValueError("Different launch")
    rows = []
    for d in (0, 1, 3, 6):
        stamp = instant(ISSUE - d).strftime("%Y%m%d%H")
        t, pin = meta["files"][stamp]
        path = folder / (stamp + ".npy")
        if t >= meta["anchor"] or path.is_symlink() or digest(path) != pin:
            raise ValueError("Late or modified station data")
        rows.append(np.load(path, allow_pickle=False))
    fp = folder / f"{ISSUE}.npz"
    if fp.is_symlink() or digest(fp) != CLOUD:
        raise ValueError("Different cloud data")
    with np.load(fp, allow_pickle=False) as z:
        raw = satellite.check(z, ISSUE)
        seconds = float(z["stamps"][0] - z["stamps"][2])
    return f.station_signals(np.stack(rows)), f.Satellite(raw, seconds)


def coords(at: tuple[int, int] = (0, 0), size: tuple[int, int] = SIZE) -> f.Location:
    if any(s % STEP or s < 12 for s in size):
        raise ValueError("Unaligned weather footprint")
    axes = [z + np.arange(f.OFFSET, n, STEP) for z, n in zip(at, size, strict=True)]
    i, j = np.meshgrid(*axes, indexing="ij")
    lon, lat = grid.transform().transform(
        grid.LEFT + (j + 0.5) * grid.SPACING,
        grid.TOP - (i + 0.5) * grid.SPACING,
        direction="INVERSE",
    )
    basis = f.Geometry.from_centers(lon, lat, np.ones(i.shape, bool))
    p = np.stack(
        (basis.col_east, basis.row_east, basis.col_north, basis.row_north), axis=-1
    ) * (3600 * f.KNOT * STEP)
    area = tuple(
        slice(k + f.abi.PAD, k + f.abi.PAD + s) for k, s in zip(at, size, strict=True)
    )
    return f.Location(i, j, lon.astype("f"), lat.astype("f"), p, area)


def station_field(loc: f.Location, values: np.ndarray) -> np.ndarray:
    xy = np.column_stack(
        (
            grid.LEFT + (loc.col.ravel() + 0.5) * grid.SPACING,
            grid.TOP - (loc.row.ravel() + 0.5) * grid.SPACING,
        )
    )
    m, ids = f.tree().query(xy, k=12)
    km = m / 1000
    weight = np.exp(-0.5 * (km / 63) ** 2) / (1 + (km / 50) ** 2)
    weight[km > 180] = 0
    op = csr_matrix(
        (weight.ravel().astype("f"), ids.ravel(), np.arange(0, ids.size + 1, 12)),
        shape=(len(xy), f.tree().n),
    )
    strength = op @ np.isfinite(values).astype("f")
    v = (op @ np.nan_to_num(values)) / np.maximum(0.05, strength)
    q = np.minimum(1, strength[:, (0, 6)])
    return (
        np.column_stack((v, q))
        .reshape(*loc.lon.shape, len(f.SURF))
        .clip(-6, 6)
        .astype("f")
    )


def cloud_field(loc: f.Location, scene: f.Satellite) -> np.ndarray:
    """Reduce the four channels once. Leave missing cloud pixels unobserved."""
    r, c = loc.index
    h, w = loc.lon.shape
    if scene.raw is None or scene.raw[:, r, c].shape != (4, h * STEP, w * STEP):
        raise ValueError("No paired data for this grid")
    raw = scene.raw[:, r, c]
    factor = 1200 / scene.period
    result = np.empty((h, w, 9), "f")
    for i in range(0, h, 48):
        clip = raw[:, i * STEP : (i + 48) * STEP]
        x, v, y, u = clip.astype("f")
        ok = (clip != f.abi.MISSING).all(0)
        values = [
            -(x + 10) / 35,
            -(v + 35) / 18,
            (v - x + 25) / 22,
            (y - x) * (factor / 10),
            (u - v) * (factor / 6),
            x <= -30,
            x <= -50,
            (x <= -30).astype("f") - (y <= -30),
            ok,
        ]
        data = np.where(ok[..., None], np.stack(values, -1), 0).astype("f")
        result[i : i + 48] = data.reshape(-1, STEP, w, STEP, 9).mean((1, 3))
    result[..., :-1] /= np.maximum(0.25, result[..., -1:])
    return result


def weather(loc: f.Location, states: np.ndarray, t: int, h: int) -> tuple:
    """Same transforms as features.forecast at any rectangular extent."""
    if states.shape != (2, *loc.lon.shape, len(f.FIELDS)) or not 1 <= h <= 60:
        raise ValueError("Two weather snapshots required")
    x = states.astype("f")
    src = x[1]
    v = f.velocity(src, loc.projection)
    valid = np.isfinite(src[..., 0])
    a = (x - f.SHIFT) / f.SCALE
    for b, k in ((0, 20), (1, 250), (2, 100), (12, 20), (13, 100)):
        a[..., b] = np.log1p(np.maximum(0, x[..., b]) * k)
    a[..., 11] = np.arcsinh(-a[..., 11] * 3)
    change = (a[1] - a[0])[..., f.TRENDS]
    gain = np.array([2, 1, 1, 5, 6, 4, 1, 2, 40, 4, 4], "f")
    clock = (t + h + loc.lon / 15) * (np.pi / 12)
    season = (t + h) * (2 * np.pi / (24 * 365.2425))
    one = np.ones_like(src[..., 0])
    data = np.concatenate(
        [
            a[1],
            ((src[..., 3] - src[..., 4] - 10) / 12)[..., None],
            ((src[..., 7] - src[..., 8] - 21) / 6)[..., None],
            v / 22,
            valid[..., None],
            np.isfinite(src[..., (7, 20, 8)]),
            change * gain,
            np.stack(
                [
                    one * (h / 60),
                    one * np.sqrt(h / 60),
                    np.sin(clock),
                    np.cos(clock),
                    one * np.sin(season),
                    one * np.cos(season),
                    (loc.lat - 38) / 12,
                    (loc.lon + 95) / 24,
                ],
                -1,
            ),
        ],
        -1,
    )
    if data.shape != (*loc.lon.shape, len(f.WX)) or np.isinf(data).any():
        raise ValueError("Wrong weather layout")
    return np.nan_to_num(data, nan=0).clip(-6, 6).astype("f"), v


def snapshot(ground: np.ndarray, upper: np.ndarray, raw: np.ndarray) -> np.ndarray:
    n = len(raw)
    if raw.shape != (n, 14) or upper.shape != (n, 8, 5) or ground.shape != (n, 6):
        raise ValueError("Column and surface lengths differ")
    ok = (ground[:, 0, None] > np.asarray(LEVELS)[None]) & (
        upper[..., 4] > ground[:, 5, None]
    )
    air = np.where(ok[..., None], upper, np.nan)
    out = np.column_stack(
        [
            raw,
            ground[:, 0],
            ground[:, 5],
            rh(air[:, 1, 0], air[:, 1, 1]),
            rh(air[:, 3, 0], air[:, 3, 1]),
            air[:, 2, 2:4],
            air[:, 2, 0],
            air[:, 3, 4],
            air[:, 1, 2:4],
            air[:, 3, 2:4],
        ]
    )
    for ix, k in [([7, 9], 1), ([10, 11], 2), ([8, 9], 3)]:
        out[np.ix_(~ok[:, k], ix)] = np.nan
    if np.isinf(out).any() or not np.isfinite(out[:, 0]).all():
        raise ValueError("Bad atmosphere")
    return out.astype("f2")


class CoarseRows:
    """Expose only the FART fields needed for issued weather reconstruction."""

    KEYS = frozenset(
        {"pop_1h", "precip", "thunder_1h", "omega_700mb", "echo_20dbz", "echo_35dbz"}
    )

    def __init__(self, src: Columns) -> None:
        self.src = src

    def _row(self, key: str, h: int) -> np.ndarray:
        if key not in self.KEYS or not 1 <= h <= 60:
            raise ValueError("Unknown FART field")
        return self.src.reader._row(key, h)[self.src.cells]


class Inputs:
    def __init__(self, root: Path, issued: Path) -> None:
        self.loc = loc = coords()
        raw, scene = load_launch(root)
        self.area = np.zeros(SIZE, bool)
        self.area[EDGE] = grid.mask()
        self.station = station_field(loc, raw)
        self.sky = scene
        self.cloud = cloud_field(loc, scene)
        idx = np.full(SIZE, -1, "i")
        idx[EDGE] = grid.indices()
        self.ok = idx[loc.row, loc.col] >= 0
        cells = idx[loc.row, loc.col][self.ok]
        self.src = Columns(issued, STAMP, cells)
        if self.src.init != ISSUE:
            raise ValueError("Different issue")
        self.frames = {}

    def state(self, h: int) -> np.ndarray:
        if not 1 <= h <= 60:
            raise ValueError("Missing forecast")
        if h not in self.frames:
            s, v = self.src.profile(h)
            if h in (11, 13, 36, 48, 60):
                self.src.verify(h, s, v)
            a = public_weather(CoarseRows(self.src), h, s, v)
            out = np.full((*self.ok.shape, len(f.FIELDS)), np.nan, "f2")
            out[self.ok] = snapshot(s, v, a)
            self.frames[h] = out
        return self.frames[h]

    def features(self, h: int, radar: np.ndarray | None = None) -> np.ndarray:
        if not 13 <= h <= 60:
            raise ValueError("Only F13–60")
        loc = self.loc
        frames = np.stack([self.state(h - 2), self.state(h)])
        self.frames = {k: x for k, x in self.frames.items() if h - 1 <= k <= h}
        wx, wind = weather(loc, frames, ISSUE, h)
        v = cv2.GaussianBlur(wind, (0, 0), 2.5)
        sky = np.concatenate(
            [
                self.cloud,
                self.sky.upstream(loc, v, 0.5 * h),
                self.sky.upstream(loc, v, float(h)),
            ],
            -1,
        ).clip(-6, 6)
        layout = (*loc.lon.shape, len(local.CHANNELS))
        if radar is None:
            radar = np.zeros(layout, "f")
        if radar.shape != layout or not np.isfinite(radar).all():
            raise ValueError("Bad launch radar")
        return np.concatenate((wx, self.station, sky, radar), axis=-1).astype("f2")
