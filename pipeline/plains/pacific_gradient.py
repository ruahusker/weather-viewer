"""Hydrostatic pressure and curvature constraint on Pacific rain motion.

Diagnose the geopotential of each pressure level from the evolving marine
pressure and virtual-temperature profile. Recover the wind that balances
the height gradient with Coriolis and centripetal acceleration. Correct
only resolvable rotation. Retain convergence and translation estimated
by the independent rain-transport network.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import pacific_analysis as analysis
from . import pacific_moisture as water
from . import pacific_spin as spin
from . import pacific_transport as tr
from . import thermo
from .neural_atmos_v2 import NeuralAtmosV2Grid
from .pacific_cloud import WEST

VERSION = "pacific-gradient-1"


def hydrostatic(t: np.ndarray, vapor: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Integrate from sea level to the 925, 850 and 700 hPa surfaces."""
    if (
        t.shape != pressure.shape
        or vapor.shape != t.shape
        or t.shape[0] != 4
        or np.any(pressure[1:] >= pressure[:-1])
        or np.min(pressure) <= 0
    ):
        raise ValueError("Need ordered marine pressure surfaces")
    virtual = thermo.virtual(t, vapor)
    thickness = (
        thermo.RD
        * 0.5
        * (virtual[1:] + virtual[:-1])
        * np.log(pressure[:-1] / pressure[1:])
    )
    return np.cumsum(thickness, axis=0)


def gradient_wind(phi: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Normal root of the gradient-wind equation in 12 km cells per hour.

    Curvature is signed positive for cyclonic flow. Near an anticyclonic
    singularity or a stagnation point the steady circular approximation
    is unreliable, so return smoothly to geostrophic balance.
    """
    if (
        phi.ndim != 2
        or f.shape != phi.shape
        or f.min() <= 0
        or not np.isfinite(phi).all()
    ):
        raise ValueError("Invalid geopotential or Coriolis parameter")
    y, x = np.gradient(phi)
    factor = spin.HOUR**2 / (spin.DX**2 * f)
    u, v = y * factor, -x * factor
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    uu = u * ux + v * uy
    vv = u * vx + v * vy
    speed2 = u * u + v * v
    rossby = (v * uu - u * vv) / (f * speed2.clip(1e-5))
    discr = 1.0 + 4 * rossby
    ratio = 2.0 / (1 + np.sqrt(discr.clip(0)))
    weight = (discr / 0.5).clip(0, 1) * (speed2 / 0.35).clip(0, 1)
    return np.stack([u, v]) * (1 + weight * (ratio - 1))


@lru_cache(maxsize=1)
def offshore() -> np.ndarray:
    """Exclude terrain and taper the wind increment at the open boundaries."""
    mx, my = tr.grid()[2:4]
    sea = np.asarray(analysis.ocean_weights(NeuralAtmosV2Grid())[WEST], "f")
    return tr.sample(sea, mx, my, edge=False) * spin.environment()[1]


def correct(state: np.ndarray, winds: np.ndarray) -> np.ndarray:
    if winds.shape != (19, 2, tr.HEIGHT, tr.WIDTH) or state.shape != (19, 27, 128, 144):
        raise ValueError("Wrong steering window")
    f, _ = spin.environment()
    sea = offshore()
    w = tr.smooth(sea, 4.0)
    result = []
    for z, raw in zip(state, winds, strict=True):
        column = water.Column.sample(z)
        geop = hydrostatic(column.t, column.vapor, column.p[:4])
        # Hypsometric heights are meaningful over water. Normalized smoothing
        # avoids introducing the slope of the availability mask as a wind.
        saturation = thermo.mixing(column.t[1:], column.p[1:4])
        humidity = (column.vapor[1:] / saturation.clip(1e-7)).clip(0, 1)
        mass = np.array([75.0, 112.5, 75.0], dtype="f")[:, None, None] * humidity
        g = []
        for layer in geop:
            smoothed = tr.smooth(layer * sea, 4.0) / w.clip(1e-5)
            g.append(gradient_wind(smoothed, f))
        estimate = (mass[:, None] * np.stack(g)).sum(0) / mass.sum(0).clip(1)
        error = tr.bounded(estimate - spin.filter_wind(raw, 3.0), 6.0)
        support = ((w - 0.36) / 0.48).clip(0, 1)
        departure = spin.curl(spin.filter_wind(error, 2.0)) * support
        delta = spin.rotational(departure, 24.0)
        result.append(raw + tr.bounded(delta, 3.0))
    return np.stack(result)
