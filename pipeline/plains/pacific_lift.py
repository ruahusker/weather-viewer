"""Moisture budgets along the private Pacific forecast.

Pressure velocity is diagnosed over water from mass continuity, not learned
rain probability. The zero-motion boundary at 250 hPa is an approximation.
These are predictors. In particular, condensate and evaporation capacity are
neither radar estimates nor surface rainfall totals.
"""

from __future__ import annotations

import numpy as np

from . import pacific_transport as tr
from . import thermo
from .neural_atmos_v2 import (
    T2M_OFF,
    T700_OFF,
    T850_OFF,
    T925_OFF,
    TD2M_OFF,
    TD700_OFF,
    TD850_OFF,
    TD925_OFF,
)

VERSION = "pacific-lift-1"
CHANNELS = 8
LEVELS = (925.0, 850.0, 700.0, 500.0, 250.0)
TEMPS = (T2M_OFF, T925_OFF, T850_OFF, T700_OFF)
DEWS = (TD2M_OFF, TD925_OFF, TD850_OFF, TD700_OFF)


def omega(
    pressure: np.ndarray, tendency: np.ndarray, divergence: np.ndarray
) -> np.ndarray:
    """Integrate d(omega)/dp = -div(v) from sea level. Units are hPa/hour.

    Divergence is in inverse hours. Spread residual divergence linearly
    with distance above the surface in pressure coordinates. The correction
    integrates to the full closure error at the top and vanishes below it at
    sea level. This is a limited-level kinematic estimate.
    """
    if (
        pressure.shape != divergence.shape
        or pressure.shape[0] != 6
        or tendency.shape != pressure.shape[1:]
    ):
        raise ValueError("Pressure stack and wind divergence disagree")
    thickness = pressure[:-1] - pressure[1:]
    if np.any(thickness <= 0):
        raise ValueError("Column is not over water or levels are out of order")
    increment = thickness * (divergence[1:] + divergence[:-1]) * 0.5
    w = tendency + np.cumsum(increment, axis=0)
    fraction = (pressure[:1] - pressure[1:]) / (pressure[:1] - pressure[-1:])
    return w - w[-1:] * fraction**2


def reservoir(temp: np.ndarray, dew: np.ndarray, p: np.ndarray, w: np.ndarray) -> tuple:
    """One-hour local lift, uncondensed deficit and vapor capacity, in kg/kg.

    Use dry parcel ascent until saturation, then saturated pseudoadiabatic
    ascent. Allow a 100 hPa maximum excursion to limit the influence of
    unresolved gradients. Warm and dry layers absorb falling condensate.
    """
    dew = np.minimum(temp, dew)
    q = thermo.mixing(dew, p)
    tl, pl = thermo.condensation(temp, dew, p)
    end = p + w.clip(-100.0, 100.0)
    # Below the LCL there is no condensation. Only integrate the saturated leg.
    cloud = end < pl
    parcel = thermo.ascent(tl, pl, np.minimum(end, pl))
    vapor = thermo.mixing(parcel, end)
    condensate = np.where(cloud, (q - vapor).clip(0.0), 0.0)
    capacity = (thermo.mixing(temp, p) - q).clip(0.0)
    return condensate, end - pl, capacity


def project(state: np.ndarray) -> tuple:
    """Sample earth-relative wind and pressure on the same equal-area lattice."""
    _, _, mx, my, _ = tr.grid()
    pressure = tr.sample(state[0], mx, my) + 1013.25
    # Only water is ever eligible. Do not let an unphysical extreme in an
    # unused inland halo reverse the 925 hPa layer.
    pressure = pressure.clip(926.0, 1090.0)
    u = tr.sample(state[[3, 9, 14, 19, 22, 25]], mx, my)
    v = tr.sample(state[[4, 10, 15, 20, 23, 26]], mx, my)
    wind = tr.velocity(u, v) / tr.STRIDE
    return pressure, wind


def fields(now: np.ndarray, old: np.ndarray) -> np.ndarray:
    """Return scalar predictors on a 12 km sampling of the coarse column."""
    if now.shape != (27, 128, 144) or old.shape != now.shape:
        raise ValueError("Invalid one-hour column states")
    col, row, mx, my, _ = tr.grid()
    sea, (u, v) = project(now)
    # The surface pressure boundary is material, not a fixed-point tendency.
    prev = tr.sample(old[0], mx, my) + 1013.25
    dp = sea - tr.sample(prev, col - u[0], row - v[0])
    # Smooth small-scale interpolation noise before taking derivatives.
    div = np.gradient(u, axis=2) + np.gradient(v, axis=1)
    div = np.stack([tr.smooth(a, 1.0) for a in div])
    pressure = np.stack([sea, *(np.full_like(sea, p) for p in LEVELS)])
    w = omega(pressure, dp, div)
    t = tr.sample(now[[1, 7, 12, 17]], mx, my)
    td = tr.sample(now[[2, 8, 13, 18]], mx, my)
    t += np.array(TEMPS, "f")[:, None, None] + thermo.K
    td += np.array(DEWS, "f")[:, None, None] + thermo.K
    cond, distance, capacity = reservoir(
        t, td, pressure[:4], np.concatenate([dp[None], w[:3]])
    )
    # Integrate layer means over pressure (1 hPa/g = 100/g kg per m2).
    mass = (pressure[:3] - pressure[1:4]) * (100.0 / thermo.GRAVITY)
    condensed = ((cond[:-1] + cond[1:]) * mass * 0.5).sum(0)
    absorb = ((capacity[:2] + capacity[1:3]) * mass[:2] * 0.5).sum(0)
    # Follow the 700 hPa layer to estimate recent dry-air intrusion. This
    # measures change since the last step of FART's own forecast.
    back_x, back_y = col - u[3], row - v[3]
    before = tr.sample(tr.sample(old[18], mx, my), back_x, back_y)
    drying = before + TD700_OFF + thermo.K - td[3]
    out = np.stack(
        [
            -w[0] / 5.0,
            -w[1] / 8.0,
            -w[2] / 10.0,
            distance[2] / 60.0,
            distance[3] / 80.0,
            np.log1p(10 * condensed),
            np.log1p(absorb),
            drying / 2.0,
        ]
    ).astype("f")
    if not np.isfinite(out).all():
        raise ValueError("Invalid vapor budget")
    return out


def sample(state: np.ndarray, h: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One shared path for the training windows and the full map."""
    if not 1 <= h <= 18 or state.shape != (19, 27, 128, 144):
        raise ValueError("Outside Pacific atmospheric forecast")
    return tr.sample(fields(state[h], state[h - 1]), x, y)
