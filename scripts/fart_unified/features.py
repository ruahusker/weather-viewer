"""Forecast columns, direct station tendencies and paired cloud observations.

All predictor transformations are local to one launch. No fitted scaler, target,
verification site mask, or sample-membership flag enters these channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from pipeline.plains import echo_satellite as abi
from pipeline.plains import extended_grid as grid
from pipeline.plains.archive import catalog
from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.observations import SURFACE
from scripts.fart_moisture.following_inputs import center
from scripts.fart_unified.atmosphere import FIELDS, OFFSET, SIDE, STEP

NATIVE = SIDE * STEP
TRENDS = (0, 1, 2, 3, 4, 10, 11, 12, 14, 16, 17)
WX = (
    *FIELDS,
    "depression",
    "unstable",
    "steer_x",
    "steer_y",
    "valid",
    "above850",
    "above700",
    "above500",
    *("change_" + FIELDS[i] for i in TRENDS),
    "lead",
    "sqrt_lead",
    "local_sin",
    "local_cos",
    "year_sin",
    "year_cos",
    "latitude",
    "longitude",
)
SURF = (
    "t",
    "td",
    "depression",
    "u",
    "v",
    "gust",
    "mslp",
    "sky",
    "visibility",
    "low_ceil",
    "wet",
    "thunder",
    "hour_rain",
    "recent_rain",
    "cool_1h",
    "cool_3h",
    "dew_3h",
    "du_3h",
    "dv_3h",
    "fall_1h",
    "fall_3h",
    "fall_6h",
    "coverage",
    "pressure_coverage",
)
ABI = (
    "window",
    "water_vapor",
    "difference",
    "cooling",
    "wv_cooling",
    "cold_cloud",
    "deep_cloud",
    "growth",
    "valid",
    *(
        f"{pos}_{kind}"
        for pos in ("halfway", "upstream")
        for kind in ("window", "wv", "cold", "deep", "cooling", "coverage")
    ),
)
SHIFT = np.array(
    [
        0,
        0,
        0,
        55,
        45,
        0,
        0,
        6,
        -16,
        25,
        60,
        0,
        0,
        0,
        945,
        500,
        60,
        50,
        12,
        0,
        6,
        5600,
        8,
        0,
        22,
        0,
    ],
    "f",
)
SCALE = np.array(
    [
        0.2,
        1,
        0.08,
        30,
        30,
        13,
        13,
        16,
        14,
        20,
        30,
        0.35,
        0.15,
        0.06,
        120,
        1200,
        30,
        30,
        22,
        18,
        16,
        260,
        15,
        15,
        25,
        23,
    ],
    "f",
)


def stack(parts: list | tuple, names: tuple) -> np.ndarray:
    fields = np.concatenate(
        [v[..., None] if v.ndim == 2 else v for v in parts], axis=-1
    )
    if fields.shape != (SIDE, SIDE, len(names)) or np.isinf(fields).any():
        raise ValueError("Invalid channel layout")
    return np.nan_to_num(fields, nan=0.0).clip(-6.0, 6.0).astype("f")


@dataclass
class Location:
    row: np.ndarray
    col: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    projection: np.ndarray
    index: tuple[slice, slice]


@lru_cache(maxsize=128)
def tile(site: str) -> Location:
    r, c = center(site)
    first = r - NATIVE // 2, c - NATIVE // 2
    v = np.arange(SIDE) * STEP + OFFSET
    row, col = np.meshgrid(first[0] + v, first[1] + v, indexing="ij")
    lon, lat = grid.transform().transform(
        grid.LEFT + (col + 0.5) * grid.SPACING,
        grid.TOP - (row + 0.5) * grid.SPACING,
        direction="INVERSE",
    )
    p = Geometry.from_centers(lon, lat, np.ones(row.shape, bool))
    project = np.stack((p.col_east, p.row_east, p.col_north, p.row_north), axis=-1) * (
        3600 * KNOT * STEP
    )
    index = tuple(slice(k + abi.PAD, k + abi.PAD + NATIVE) for k in first)
    return Location(row, col, lon.astype("f"), lat.astype("f"), project, index)


def velocity(current: np.ndarray, p: np.ndarray) -> np.ndarray:
    """One-hour downstream displacement in native 3 km cells. Missing layers get zero weight."""
    components = current[..., (22, 23, 18, 19, 24, 25)].reshape(
        *current.shape[:-1], 3, 2
    )
    weights = np.isfinite(components).all(-1) * np.asarray([0.25, 0.5, 0.25], "f")
    v = (np.nan_to_num(components) * weights[..., None]).sum(-2) / np.maximum(
        0.01, weights.sum(-1, keepdims=True)
    )
    return v[..., :1] * p[..., :2] + v[..., 1:] * p[..., 2:]


def forecast(
    states: np.ndarray, site: str, t: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    if states.shape != (2, SIDE, SIDE, len(FIELDS)) or not 1 <= h <= 60:
        raise ValueError("Two launch forecasts required")
    loc = tile(site)
    x = states.astype("f")
    current = x[1]
    valid = np.isfinite(current[..., 0])
    drift = velocity(current, loc.projection)
    depression = (current[..., 3] - current[..., 4] - 10) / 12
    instability = (current[..., 7] - current[..., 8] - 21) / 6
    scaled = (x - SHIFT) / SCALE
    for b, k in ((0, 20), (1, 250), (2, 100), (12, 20), (13, 100)):
        scaled[..., b] = np.log1p(np.maximum(0, x[..., b]) * k)
    scaled[..., 11] = np.arcsinh(-scaled[..., 11] * 3)
    change = (scaled[1] - scaled[0])[..., TRENDS]
    gain = np.array([2, 1, 1, 5, 6, 4, 1, 2, 40, 4, 4], "f")
    time = (t + h + loc.lon / 15) * (np.pi / 12)
    season = (t + h) * (2 * np.pi / (24 * 365.2425))
    const = np.ones_like(depression)
    out = stack(
        [
            scaled[1],
            depression,
            instability,
            drift / 22,
            valid,
            np.isfinite(current[..., (7, 20, 8)]),
            change * gain,
            const * (h / 60),
            const * np.sqrt(h / 60),
            np.sin(time),
            np.cos(time),
            const * np.sin(season),
            const * np.cos(season),
            (loc.lat - 38) / 12,
            (loc.lon + 95) / 24,
        ],
        WX,
    )
    return out, drift


@lru_cache(maxsize=1)
def tree() -> cKDTree:
    ll = np.array([(s["lon"], s["lat"]) for s in catalog()["surface"]])
    return cKDTree(np.column_stack(grid.transform().transform(*ll.T)))


@lru_cache(maxsize=128)
def interpolation(site: str) -> csr_matrix:
    loc = tile(site)
    xy = np.column_stack(
        [
            (grid.LEFT + (loc.col.ravel() + 0.5) * grid.SPACING),
            (grid.TOP - (loc.row.ravel() + 0.5) * grid.SPACING),
        ]
    )
    km, ids = tree().query(xy, k=12)
    km = km / 1000
    # Instrument separation controls the amount of usable evidence.
    w = np.exp(-0.5 * (km / 63) ** 2) / (1 + (km / 50) ** 2)
    w[km > 180] = 0
    return csr_matrix(
        (w.ravel().astype("f"), ids.ravel(), np.arange(0, ids.size + 1, ids.shape[1])),
        shape=(len(xy), tree().n),
    )


def station_signals(obs: np.ndarray) -> np.ndarray:
    """Station order is the direct catalog, distinct from the forecast's station order."""
    if obs.shape != (4, tree().n, len(SURFACE)) or SURFACE[6:9] != (
        "mslp",
        "alt",
        "inch",
    ):
        raise ValueError("Unexpected historical observation layout")
    a, b, c, d = obs.astype("f")
    before = np.stack((a[:, 8], b[:, 8], c[:, 8]))
    rain = np.where(np.isfinite(before).any(0), np.nan_to_num(before).max(0), np.nan)
    p = a[:, 6]

    def level(x: np.ndarray) -> np.ndarray:
        return np.log1p(50 * x.clip(0, 5))

    return np.column_stack(
        (
            (a[:, 0] - 55) / 30,
            (a[:, 1] - 45) / 30,
            (a[:, 0] - a[:, 1] - 10) / 12,
            a[:, 2:4] / 14,
            a[:, 5] / 22,
            (p - 15) / 12,
            a[:, 9] * 0.01,
            (10 - a[:, 10].clip(0, 10)) * 0.1,
            (12 - a[:, 11].clip(0, 12)) / 12,
            a[:, 12],
            a[:, 15],
            level(a[:, 8]),
            level(rain),
            (b[:, 0] - a[:, 0]) / 4,
            (c[:, 0] - a[:, 0]) / 8,
            (a[:, 1] - c[:, 1]) / 6,
            (a[:, 2:4] - c[:, 2:4]) / 9,
            (b[:, 6] - p) / 1.5,
            (c[:, 6] - p) / 3,
            (d[:, 6] - p) / 5,
        )
    )


def surface(values: np.ndarray, site: str) -> np.ndarray:
    op = interpolation(site)
    strength = op @ np.isfinite(values).astype("f")
    fields = (op @ np.nan_to_num(values)) / np.maximum(0.05, strength)
    quality = np.minimum(1, strength[:, (0, 6)])
    return stack([np.column_stack((fields, quality)).reshape(SIDE, SIDE, -1)], SURF)


def average(x: np.ndarray) -> np.ndarray:
    """Aggregate 4 by 4 native cells without blending across the patch edge."""
    return x.reshape(SIDE, STEP, SIDE, STEP, *x.shape[2:]).mean((1, 3))


class Satellite:
    """GOES channel 13 and 9 plus their tendencies, evaluated upstream and locally."""

    def __init__(self, v: np.ndarray | None, seconds: float = 1200.0) -> None:
        self.raw = v
        self.period = seconds
        if v is None:
            return
        if (
            v.shape != (4, grid.HEIGHT + 2 * abi.PAD, grid.WIDTH + 2 * abi.PAD)
            or not 600 <= seconds <= 1920
        ):
            raise ValueError("Satellite clock or layout")
        # A 24 km context, used only for the long trajectories. Treat missing as missing.
        a, b, c, _ = v
        active = (v != abi.MISSING).all(0)
        size = (round(v.shape[2] / 8), round(v.shape[1] / 8))
        self.scale = np.asarray(size, "f") / np.array(v.shape[1:][::-1], "f")
        fields = [
            -(a.astype("f") + 10) / 35,
            -(b.astype("f") + 35) / 18,
            a <= -30,
            a <= -50,
            np.clip((c.astype("f") - a) * (1200 / seconds / 10), -3, 3),
            active,
        ]
        low = np.stack(
            [
                cv2.resize(
                    np.where(active, arr, 0).astype("f"),
                    size,
                    interpolation=cv2.INTER_AREA,
                )
                for arr in fields
            ],
            -1,
        )
        self.clouds = [
            cv2.GaussianBlur(low, (0, 0), s, borderType=cv2.BORDER_CONSTANT)
            for s in (1.0, 2.5, 5.0)
        ]

    def upstream(self, loc: Location, drift: np.ndarray, h: float) -> np.ndarray:
        v = self.clouds[0 if h < 10 else 1 if h < 26 else 2]
        coords = np.stack((loc.col, loc.row), axis=-1) + abi.PAD - drift * h
        px = ((coords + 0.5) * self.scale - 0.5).astype("f")
        sample = cv2.remap(
            v, px, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        sample[..., :5] /= np.maximum(0.25, sample[..., 5:6])
        return sample

    def make(self, site: str, drift: np.ndarray, h: int) -> np.ndarray:
        if self.raw is None:
            return np.zeros((SIDE, SIDE, len(ABI)), "f")
        loc = tile(site)
        r, c = loc.index
        raw = self.raw[:, r, c].astype("f")
        x, w, y, z = raw
        ok = (raw != abi.MISSING).all(0)
        factor = 1200 / self.period
        fields = [
            -(x + 10) / 35,
            -(w + 35) / 18,
            (w - x + 25) / 22,
            (y - x) * (factor / 10),
            (z - w) * (factor / 6),
            x <= -30,
            x <= -50,
            (x <= -30).astype("f") - (y <= -30),
            ok,
        ]
        small = average(np.where(ok[..., None], np.stack(fields, -1), 0).astype("f"))
        small[..., :-1] /= np.maximum(0.25, small[..., -1:])
        # A spatially averaged wind provides a hypothesis for a learning channel, never a label.
        v = cv2.GaussianBlur(drift, (0, 0), 2.5)
        return stack(
            [small, self.upstream(loc, v, 0.5 * h), self.upstream(loc, v, float(h))],
            ABI,
        )
