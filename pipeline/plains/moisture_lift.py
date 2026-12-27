"""Lift and frontal forcing from two FART profile forecasts three hours apart.

No input here is a verification. The instantaneous atmospheric state and
recent changes are also returned as a control without transport terms.
The adiabatic estimate is a diagnostic, unreliable in a diabatic layer.
Every operation on pressure surfaces requires valid air above the terrain.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .kinematics import KNOT, Geometry

TIMESTEP = 10800.0
# The working grid spacing is approximately 15 km. Area tiles have an
# additional 13-cell margin. Use finite stencils within that margin.
SIGMA = 2.5
STATE = ("temp", "dew", "east", "north", "temp_change", "dew_change")
SURFACES = (850, 700, 500)
POINT = (
    "surface_dp",
    "surface_dt",
    "surface_dtd",
    *(f"{name}_{level}" for level in SURFACES for name in STATE),
)
FORCING = (
    "upslope",
    "low_gradient",
    "low_warm_advection",
    "low_convergence",
    "low_moisture_advection",
    "low_flux_convergence",
    "front_strengthening",
    "thermal_lift",
    "moist_thermal_lift",
    "low_vorticity",
    "mid_vorticity",
    "differential_vorticity_advection",
    "upper_divergence",
    "differential_warm_advection",
    "upper_speed",
    "deep_shear",
)
FEATURES = POINT + FORCING


def blur(field: np.ndarray, sigma: float = SIGMA) -> np.ndarray:
    size = 2 * int(np.ceil(3 * sigma)) + 1
    return cv2.GaussianBlur(
        np.ascontiguousarray(field, dtype=np.float32),
        (size, size),
        sigma,
        borderType=cv2.BORDER_REPLICATE,
    )


@dataclass
class Level:
    pressure: int
    active: np.ndarray
    temperature: np.ndarray
    previous: np.ndarray
    moisture: np.ndarray
    east: np.ndarray
    north: np.ndarray
    gradient: np.ndarray
    warm: np.ndarray
    moist: np.ndarray
    divergence: np.ndarray
    rotation: np.ndarray
    stretching: np.ndarray
    vadv: np.ndarray


def mass_fraction(temperature: np.ndarray, pressure: int) -> np.ndarray:
    """Specific humidity in g/kg from dew point (C) and pressure (hPa)."""
    e = 6.112 * np.exp(17.67 * temperature / (temperature + 243.5))
    return 622.0 * e / (pressure - 0.378 * e)


def smooth(x: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = blur(use.astype(np.float32))
    result = blur(np.where(use[..., None], x, 0.0)) / np.maximum(w[..., None], 0.01)
    return result, use & (w >= 0.68)


def level(
    geom: Geometry, pressure: int, old: np.ndarray, new: np.ndarray, use: np.ndarray
) -> Level:
    """Surface derivatives in physical meters, locally east and north."""
    inputs = np.stack(
        [
            new[..., 0],
            old[..., 0],
            mass_fraction(np.where(use, new[..., 1], 0.0), pressure),
            new[..., 2] * KNOT,
            new[..., 3] * KNOT,
        ],
        axis=-1,
    )
    fields, ok = smooth(inputs, use)
    t, t0, q, u, v = np.moveaxis(fields, -1, 0)
    dx, dy = geom._east, geom._north
    tx, ty = dx(t), dy(t)
    ux, uy = dx(u) - geom.curvature * v, dy(u)
    vx, vy = dx(v) + geom.curvature * u, dy(v)
    divergence = ux + vy
    curl = vx - uy
    mag = np.hypot(tx, ty)
    # Horizontal part of D|grad theta|/Dt at constant pressure, scaled
    # back to temperature. Includes convergence and both deformation terms.
    front = -(tx * tx * ux + tx * ty * (uy + vx) + ty * ty * vy) / np.maximum(
        mag, 1.0e-8
    )
    warm = -(u * tx + v * ty)
    moist = -(u * dx(q) + v * dy(q))
    absolute = curl + geom.coriolis
    vadv = -(u * dx(absolute) + v * dy(absolute))
    return Level(
        pressure, ok, t, t0, q, u, v, mag, warm, moist, divergence, curl, front, vadv
    )


def adiabatic(low: Level, high: Level) -> np.ndarray:
    """Positive ascent in Pa/s using D theta/Dt = 0 and a stable secant.

    Delta pressure is positive downward. Theta increases with altitude.
    A positive warm-advection term with little observed forecast warming
    therefore implies upward motion. Taper away in neutral/unstable air.
    """
    pi_l = (1000.0 / low.pressure) ** 0.2854
    pi_h = (1000.0 / high.pressure) ** 0.2854
    depth = (low.pressure - high.pressure) * 100.0
    stability = (
        (high.temperature + 273.15) * pi_h - (low.temperature + 273.15) * pi_l
    ) / depth
    source = (low.warm - (low.temperature - low.previous) / TIMESTEP) * pi_l
    # Regularized inverse. A stratification of 1.5 K / 100 hPa is the
    # half-response point and the inversion stays finite in neutral air.
    positive = np.maximum(stability, 0.0)
    return np.where(
        low.active & high.active, source * positive / (positive**2 + 1.5e-4**2), 0.0
    )


def surfaces(raw: np.ndarray, k: int) -> np.ndarray:
    return raw[..., 6 + 5 * k : 11 + 5 * k]


def air(raw: np.ndarray, k: int, level: int) -> np.ndarray:
    part = surfaces(raw, k)
    return (
        (raw[..., 0] > level) & (raw[..., 5] < part[..., 4]) & np.isfinite(part).all(-1)
    )


def diagnose(geo: Geometry, previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Provide matched local predictors and mesoscale physical tendencies.

    Inputs are in native_columns order at the current and earlier forecast
    hours with the SAME initialization. Never substitute 850 hPa values
    over a mountain for an atmospheric observation.
    """
    use = geo.mask
    if previous.shape != current.shape or current.shape != (*use.shape, 31):
        raise ValueError("Incorrect pressure-level grid")
    old, new = previous, current
    if not np.isfinite(new[use, :6]).all() or not np.isfinite(old[use, :6]).all():
        raise ValueError("Unusable surface data")
    state = [new[..., i] - old[..., i] for i in range(3)]
    flow = []
    for k, p in zip((1, 2, 3), SURFACES, strict=True):
        mask = use & air(old, k, p) & air(new, k, p)
        a, b = surfaces(old, k), surfaces(new, k)
        # Never perform calculations on values below ground.
        a, b = np.where(mask[..., None], a, 0.0), np.where(mask[..., None], b, 0.0)
        state.extend(
            [
                b[..., 0],
                b[..., 1],
                b[..., 2],
                b[..., 3],
                b[..., 0] - a[..., 0],
                b[..., 1] - a[..., 1],
            ]
        )
        flow.append(level(geo, p, a, b, mask))
    lower, middle, upper = flow
    # A normalized topographic gradient gives the boundary vertical velocity.
    surface, ok = smooth(new[..., 3:6], use)
    u0, v0, z = np.moveaxis(surface, -1, 0)
    upslope = np.where(ok, KNOT * (u0 * geo._east(z) + v0 * geo._north(z)), 0.0)

    def combine(lo: np.ndarray, mid: np.ndarray) -> np.ndarray:
        a, b = lower.active.astype("f"), middle.active.astype("f")
        return (lo * a + mid * b) / np.maximum(1.0, a + b)

    def mix(k: str) -> np.ndarray:
        return combine(getattr(lower, k), getattr(middle, k))

    lift0, lift1 = adiabatic(lower, middle), adiabatic(middle, upper)
    moisture = combine(
        -lower.divergence * lower.moisture, -middle.divergence * middle.moisture
    )
    valid = middle.active & upper.active
    terms = [
        10.0 * upslope,
        mix("gradient") * 100000.0,
        mix("warm") * TIMESTEP,
        -mix("divergence") * 1.0e5,
        mix("moist") * TIMESTEP,
        (moisture + mix("moist")) * TIMESTEP,
        mix("stretching") * 100000.0 * TIMESTEP,
        combine(lift0, lift1) * 5.0,
        combine(lift0 * lower.moisture, lift1 * middle.moisture),
        mix("rotation") * 1.0e5,
        np.where(upper.active, upper.rotation * 1.0e5, 0.0),
        np.where(valid, upper.vadv - middle.vadv, 0.0) * 1.0e9,
        np.where(upper.active, upper.divergence * 1.0e5, 0.0),
        np.where(valid, middle.warm - upper.warm, 0.0) * TIMESTEP,
        np.where(upper.active, np.hypot(upper.east, upper.north) / 20.0, 0.0),
        np.where(
            valid,
            np.hypot(upper.east - mix("east"), upper.north - mix("north")) / 10.0,
            0.0,
        ),
    ]
    x = np.stack([*state, *(np.arcsinh(t) for t in terms)], axis=-1).astype(np.float32)
    x[~use] = 0.0
    if x.shape != (*use.shape, len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Unusable forcing diagnostic")
    return x
