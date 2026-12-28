"""Construct a shallow observed atmosphere from station and balloon reports.

Row velocity points south. Distances across a cell are approximated by the
projected 3 km spacing. Missing vertical levels are skipped in column sums.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from pipeline.plains import thermo, winter
from pipeline.weather_indices import snow_ratio
from scripts.fart_agent import files as f


@dataclass
class Air:
    t: np.ndarray
    dew: np.ndarray
    p: np.ndarray
    terrain: np.ndarray
    warm: np.ndarray
    humidity: np.ndarray
    vapor: np.ndarray
    steering: np.ndarray
    low: np.ndarray
    convergence: np.ndarray
    rise: np.ndarray
    trend: np.ndarray
    pressure_change: np.ndarray


def coordinates() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((f.SIZE, f.SIZE), dtype="f")
    return x, y


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a.astype("f", copy=False), (0, 0), sigma)


def field(
    points: np.ndarray, value: np.ndarray, soften: float, neighbours: int
) -> np.ndarray:
    """Smooth inverse distance interpolation. All inputs in grid cells."""
    keep = np.isfinite(value)
    if keep.sum() < 3:
        raise ValueError("Insufficient reports")
    step = 4
    q = np.arange(0, f.SIZE + step, step)
    x, y = np.meshgrid(q, q)
    d, ids = cKDTree(points[keep, :2]).query(
        np.stack((x, y), -1), k=min(neighbours, int(keep.sum()))
    )
    w = 1 / (d * d + soften**2) ** 1.5
    a = np.sum(value[keep][ids] * w, axis=-1) / w.sum(axis=-1)
    x, y = coordinates()
    return cv2.remap(
        a.astype("f"),
        x / step,
        y / step,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def surface(points: np.ndarray, obs: np.ndarray, z: np.ndarray) -> np.ndarray:
    t, dew, u, v, msl = obs.T
    return np.stack(
        (
            field(points, t + 0.0055 * points[:, 2], 8, 8) - 0.0055 * z,
            field(points, dew + 0.0018 * points[:, 2], 8, 8) - 0.0018 * z,
            field(points, u, 10, 9),
            field(points, v, 10, 9),
            field(points, msl, 12, 9),
        )
    )


def specific(dew: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    w = thermo.mixing(dew + 273.15, pressure)
    return w / (1 + w)


def convergence(wind: np.ndarray) -> np.ndarray:
    dx = np.gradient(blur(wind[0], 7), axis=1)
    dy = np.gradient(blur(wind[1], 7), axis=0)
    return -(dx + dy) / f.RES


def column(terrain: np.ndarray, sfc: np.ndarray, aloft: np.ndarray) -> tuple:
    """Hydrostatic integral of water vapor from the surface to 500 hPa, in mm."""
    t, dew, u, v, msl = sfc
    dew = np.minimum(t, dew)
    p = msl * np.exp(-9.80665 * terrain / (287.05 * (273.15 + t + 0.003 * terrain)))
    start = p.copy()
    q, qs = specific(dew, p), specific(t, p)
    mass, cap = np.zeros_like(p), np.zeros_like(p)
    warm = np.full_like(p, -110)
    steering = np.zeros((2, *p.shape), dtype="f")
    steering_weight = np.zeros_like(p)
    low = np.stack((u, v))
    weight = np.ones_like(p)
    for (tc, tdc, uu, vv, z), level, broad, near in zip(
        aloft, f.LEVELS, (0, 0.12, 0.52, 0.36), (0.75, 0.25, 0, 0), strict=True
    ):
        use = (
            (z > terrain)
            & (level < start)
            & np.isfinite(np.stack((z, tc, tdc, uu, vv))).all(0)
        )
        dp = np.where(use, (start - level) * 100 / 9.80665, 0)
        next_q = np.where(use, specific(np.minimum(tdc, tc), level), q)
        next_sat = np.where(use, specific(tc, level), qs)
        mass += dp * (q + next_q) * 0.5
        cap += dp * (qs + next_sat) * 0.5
        warm = np.where(use, np.maximum(warm, tc), warm)
        q, qs = next_q, next_sat
        start = np.where(use, level, start)
        vec = np.where(use[None], np.stack((uu, vv)), 0)
        steering += broad * vec
        steering_weight += broad * use
        low += near * vec
        weight += near * use
    if np.any(start > 500) or np.any(steering_weight <= 0) or np.any(cap <= 0):
        raise ValueError("Missing upper bound of water column")
    return (
        p,
        warm,
        mass,
        mass / cap,
        steering / steering_weight[None],
        low / weight[None],
    )


def analyze(data: dict) -> Air:
    z = data["terrain"].astype("f")
    stations = data["station"]
    now = surface(stations, data["surface"][-1], z)
    old = surface(stations, data["surface"][0], z)
    levels = np.stack(
        [
            np.stack([field(data["sounding"], a, 40, 6) for a in row.T])
            for row in data["levels"].transpose(1, 0, 2)
        ]
    )
    p, warm, mass, humidity, steering, low = column(z, now, levels)
    slope_y, slope_x = np.gradient(blur(z, 4) / f.RES)
    return Air(
        now[0],
        np.minimum(now[1], now[0]),
        p,
        z,
        warm,
        humidity,
        mass,
        steering,
        low,
        convergence(low).clip(-0.35, 0.35),
        (low[0] * slope_x + low[1] * slope_y).clip(-600, 600),
        ((now[:2] - old[:2]) / 2).clip(-1.5, 1.5),
        ((now[-1] - old[-1]) / 2).clip(-4, 4),
    )


def phase(air: Air, h: float) -> dict:
    """Surface water partition with a warm-layer check and hourly Kuchera ratio."""
    t, dew = np.stack((air.t, air.dew)) + air.trend * (1.8 * (1 - np.exp(-h / 1.8)))
    dew = np.minimum(t, dew)
    wet = thermo.wet_bulb(t, dew, air.p)
    warm = np.maximum(t, air.warm)
    snow = winter.snow_fraction(wet) * np.clip(1 - np.maximum(air.warm, 0) / 3, 0, 1)
    return {
        "temp_c": t,
        "dew_c": dew,
        "wet_c": wet,
        "snow_fraction": snow,
        "ratio": snow_ratio(warm + 273.15),
    }
