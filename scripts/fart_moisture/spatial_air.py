"""FART forecast fields for spatial echo calibration, on a 15 km mesh.

Compare a point prediction, horizontal context and one-hour horizontal paths.
Each path ends at its own forecast grid point. It cannot ingest a radar value.
Temperatures and dewpoints in these columns are Celsius, winds are knots.
"""

from __future__ import annotations

from datetime import UTC, datetime

import cv2
import numpy as np

from pipeline.plains.kinematics import KNOT, Geometry

LEVELS = (925, 850, 700, 500, 400)
HEIGHTS = (750.0, 1500.0, 3000.0, 5500.0, 7100.0)
THERMAL = (10.0, 6.0, -2.0, -18.0, -30.0)
CONTEXT = 13
LIMIT = 11.9
SURFACE = (
    "valid",
    "pressure",
    "depth",
    "mslp",
    "temperature",
    "spread",
    "east",
    "north",
    "dp",
    "dt",
    "dd",
    "du",
    "dv",
)
COLUMN = (
    "aloft",
    "temperature",
    "dry",
    "east",
    "north",
    "height",
    "dt",
    "dd",
    "du",
    "dv",
    "dz",
    "trend_valid",
)
PARCEL = (
    "valid",
    "temp_change",
    "dew_change",
    "saturation_gain",
    "excess",
    "speed_change",
)
LOCAL = (
    "ramp",
    "sin_year",
    "cos_year",
    "sin_utc",
    "cos_utc",
    "sun_x",
    "sun_y",
    "pop",
    "rate",
    "thunder",
    "p20",
    "p35",
    "masked_w",
)
PROFILE_COUNT = len(SURFACE) + len(LEVELS) * len(COLUMN)
DRIFT_COUNT = len(PARCEL) * (len(LEVELS) - 1)


def scale(arrays: list[np.ndarray]) -> np.ndarray:
    values = np.stack(arrays, axis=-1).astype(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite feature values")
    return values.clip(-6, 6)


def state(raw: np.ndarray, i: int, domain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Both terrain and pressure must support each level."""
    offset = 6 + i * 5
    p = raw[..., offset : offset + 5]
    ok = (
        domain
        & (raw[..., 0] > LEVELS[i])
        & (p[..., 4] > raw[..., 5])
        & np.isfinite(p).all(-1)
    )
    return np.where(ok[..., None], p, np.float32(0)), ok


def grid_rate(g: Geometry, wind: np.ndarray) -> np.ndarray:
    """Rotate true east and north and convert knots to cells per hour."""
    u = wind[..., 2] * (KNOT * 3600.0)
    v = wind[..., 3] * (KNOT * 3600.0)
    return np.stack(
        (g.col_east * u + g.col_north * v, g.row_east * u + g.row_north * v), axis=-1
    )


def remap(values: np.ndarray, locations: np.ndarray) -> np.ndarray:
    return cv2.remap(
        values,
        locations,
        None,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def pressure_hpa(t: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure over water at a given temperature in C."""
    t = t.clip(-95, 55)
    return 6.112 * np.exp(17.67 * t / (t + 243.5))


def motion(
    g: Geometry,
    origin: np.ndarray,
    now: np.ndarray,
    active: np.ndarray,
    prev: np.ndarray,
    ok: np.ndarray,
) -> list[np.ndarray]:
    """Backtrack one hour by a predictor and trapezoidal correction.

    Forecast changes in a horizontal stream are proxies for moistening and
    cooling. They do not solve the vertical velocity of an air parcel.
    A path extending outside the halo or through masked air has no influence.
    """
    w = grid_rate(g, now)
    pred = origin - w
    buf = np.concatenate((grid_rate(g, prev), ok[..., None].astype("f")), axis=-1)
    initial = remap(buf, pred)
    drift = (initial[..., :2] + w) * 0.5
    sample = remap(
        np.concatenate((prev[..., :4], buf[..., 2:]), axis=-1), origin - drift
    )
    use = active & (initial[..., 2] > 0.9999) & (sample[..., 4] > 0.9999)
    use &= (np.abs(w).max(-1) < LIMIT) & (np.abs(drift).max(-1) < LIMIT)
    t, d, u, v = np.moveaxis(now[..., :4], -1, 0)
    old_t, old_d, old_u, old_v = np.moveaxis(sample[..., :4], -1, 0)
    old_d = np.minimum(old_t, old_d)
    d = np.minimum(t, d)
    ambient = pressure_hpa(t)
    vapor0 = pressure_hpa(old_d)
    relative = pressure_hpa(d) / ambient
    before = vapor0 / pressure_hpa(old_t)
    return [use] + [
        np.where(use, value, np.float32(0))
        for value in (
            (t - old_t) / 2.0,
            (d - old_d) / 3.0,
            (relative - before) * 5.0,
            (vapor0 / ambient - 1.0).clip(-1.0, 2.0) * 2.0,
            (np.hypot(u, v) - np.hypot(old_u, old_v)) / 10.0,
        )
    ]


def fields(
    g: Geometry, old: np.ndarray, previous: np.ndarray, current: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Encode forecast pressure in hPa at three times, h-3, h-1 and h."""
    if not all(
        x.shape == (*g.mask.shape, 31) and x.dtype == np.float32
        for x in (old, previous, current)
    ):
        raise ValueError("Expected contiguous forecast columns on one grid")
    if not all(np.isfinite(a[..., :6][g.mask]).all() for a in (old, previous, current)):
        raise ValueError("Invalid surface anchors")
    valid = g.mask
    p, t, d, u, v, z = np.moveaxis(
        np.where(valid[..., None], current[..., :6], 0), -1, 0
    )
    dp, dt, dd, du, dv = np.moveaxis(
        np.where(valid[..., None], current[..., :5] - old[..., :5], 0), -1, 0
    )
    # Hydrostatic sea level reduction is only an auxiliary estimate.
    mslp = p * np.exp(
        (9.80665 / 287.05) * z / np.maximum(180.0, 273.15 + t + z * 0.00325)
    )
    context = [
        valid,
        (p - 950) / 90,
        z / 1300,
        (mslp - 1013) / 14,
        (t - 12) / 18,
        (t - d) / 10,
        u / 15,
        v / 15,
        dp / 4,
        dt / 5,
        dd / 6,
        du / 10,
        dv / 10,
    ]
    y, x = np.indices(valid.shape, dtype="f")
    origin = np.stack((x, y), axis=-1)
    paths = []
    for i, level in enumerate(LEVELS):
        latest, on = state(current, i, valid)
        prior, was = state(old, i, valid)
        t, d, u, v, h = np.moveaxis(latest, -1, 0)
        context.append(on)
        context.extend(
            np.where(on, a, 0)
            for a in (
                (t - THERMAL[i]) / 15.0,
                (t - d) / 12.0,
                u / 30,
                v / 30,
                (h - HEIGHTS[i]) / 175.0,
            )
        )
        change = on & was
        context.extend(
            np.where(change, b / delta, 0)
            for b, delta in zip(
                np.moveaxis(latest - prior, -1, 0),
                (4.0, 7.0, 12.0, 12.0, 35.0),
                strict=True,
            )
        )
        context.append(change)
        if level >= 500:
            prev, then = state(previous, i, valid)
            paths.extend(motion(g, origin, latest, on, prev, then))
    area = scale(context)
    travel = scale(paths)
    area[~valid] = 0.0
    if area.shape[-1] != PROFILE_COUNT or travel.shape[-1] != DRIFT_COUNT:
        raise ValueError("Incorrect channel count")
    return area, travel


def point(
    fine: np.ndarray, lon: np.ndarray, valid: int, lead: int, active700: np.ndarray
) -> np.ndarray:
    """Use cloud-free core information available identically on live maps."""
    shape = lon.shape
    if fine.shape != (*shape, 14) or active700.shape != shape:
        raise ValueError("Point predictor geometry")
    use = np.isfinite(fine[..., 0])
    dt = datetime.fromtimestamp(valid * 3600, UTC)
    year = 2 * np.pi * (dt.timetuple().tm_yday - 1) / 365.25
    hour = 2 * np.pi * dt.hour / 24.0
    time = [
        np.full(shape, n, "f")
        for n in (
            (lead - 36) / 24.0,
            np.sin(year),
            np.cos(year),
            np.sin(hour),
            np.cos(hour),
        )
    ]
    phase = hour + np.deg2rad(lon.astype("f"))
    pop, rate, thunder, omega, p20, p35 = np.moveaxis(
        np.where(use[..., None], fine[..., [0, 1, 2, 11, 12, 13]], 0), -1, 0
    )
    omega = np.where(active700 & np.isfinite(omega), omega, 0.0)
    values = scale(
        time
        + [
            np.sin(phase),
            np.cos(phase),
            np.sqrt(pop.clip(0, 1)) * 3,
            np.log1p(100 * rate.clip(0)),
            np.log1p(100 * thunder.clip(0)),
            np.sqrt(p20.clip(0, 1)) * 3,
            np.sqrt(p35.clip(0, 1)) * 4,
            np.arcsinh(omega * 3),
        ]
    )
    values[~use] = 0.0
    if values.shape[-1] != len(LOCAL):
        raise ValueError("Invalid local feature labels")
    return values
