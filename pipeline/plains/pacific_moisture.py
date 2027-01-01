"""Private Pacific low-level moisture and front evolution.

Four pressure samples span the sea surface to 700 hPa. Advect potential
temperature, water vapor and suspended condensate. Condensation releases
heat. Evaporation of suspended water and falling drops cools subsaturated
layers. Precipitation leaving the column is a diagnostic for the coastal
radar experiment. It never becomes a public accumulation or a rain mask.

The microphysical exchange conserves water and moist enthalpy locally.
Open lateral boundaries, semi-Lagrangian interpolation, coarse vertical
resolution and relaxation to the FART column preclude global conservation.
No upper-level humidity profile is invented above the available levels.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import pacific_lift as lift
from . import pacific_spin as spin
from . import pacific_transport as tr
from . import thermo
from .neural_atmos_v2 import NeuralAtmosV2Grid
from .pacific_cloud import WEST

VERSION = "pacific-water-1"
FIELDS = (
    "lift925",
    "lift850",
    "lift700",
    "balanced_lift",
    "rotational_anomaly",
    "frontal_tendency",
    "moist_frontal_tendency",
    "moist_gradient",
    "instability",
    "deficit_low",
    "deficit_high",
    "drying",
    "condensation",
    "cloud_water",
    "evaporation",
    "throughfall",
    "rain_reaching_surface",
    "humidity925",
    "humidity850",
    "humidity700",
)
CHANNELS = len(FIELDS)
HEAT = thermo.LV / thermo.CP


def adjust(t: np.ndarray, q: np.ndarray, water: np.ndarray, p: np.ndarray) -> tuple:
    """Implicit saturation adjustment with a finite water reservoir.

    Work in K, hPa and kg water per kg dry air. Positive transfer is
    condensation. Cooling by evaporation is included in the saturation
    temperature solved for, even when all the available water evaporates.
    """
    change = np.zeros_like(t)
    for _ in range(4):
        temperature = t + HEAT * change
        sat = thermo.mixing(temperature, p)
        slope = (
            sat
            * (1.0 + sat / thermo.EPSILON)
            * (thermo.LV - thermo.HEAT_DIFFERENCE * (temperature - thermo.TRIPLE))
            / (thermo.RV * temperature**2)
        )
        change += (q - change - sat) / (1.0 + HEAT * slope)
        change = np.minimum(q, np.maximum(-water, change))
    return t + HEAT * change, q - change, water + change, change


def exchange(
    t: np.ndarray,
    q: np.ndarray,
    water: np.ndarray,
    p: np.ndarray,
    *,
    residence: float = 1.0,
) -> tuple:
    """One hour of bottom-up saturation adjustment and top-down fallout.

    Assign half of each pressure interval's air mass to each adjoining
    sample. Drop water is passed to the next layer in kg per square metre.
    Excess falling water crosses that layer in this step. Suspended cloud
    water has an explicit uncertain residence time in hours.
    """
    if (
        residence <= 0
        or not math.isfinite(residence)
        or p.shape[0] < 2
        or t.shape != q.shape
        or q.shape != water.shape
        or p.shape != t.shape
        or np.any(np.diff(p, axis=0) >= 0)
        or np.any(q < 0)
        or np.any(water < 0)
    ):
        raise ValueError("Invalid water column")
    mass = -np.gradient(p, axis=0) * (100.0 / thermo.GRAVITY)
    mass[[0, -1]] *= 0.5
    t, q, water, delta = adjust(t, q, water, p)
    condensed = (delta.clip(0) * mass).sum(0)
    evaporated = ((-delta).clip(0) * mass).sum(0)
    falling = water * (-math.expm1(-1.0 / residence))
    water -= falling
    rain = falling[-1] * mass[-1]
    generated = (falling * mass).sum(0)
    for i in reversed(range(len(p) - 1)):
        # Incoming rain may evaporate, but it cannot cause new condensation.
        temp, vapor, _, delta = adjust(t[i], q[i], rain / mass[i], p[i])
        used = (-delta).clip(0)
        t[i] = np.where(delta < 0, temp, t[i])
        q[i] = np.where(delta < 0, vapor, q[i])
        evaporated += used * mass[i]
        rain = (rain - used * mass[i]).clip(0) + falling[i] * mass[i]
    return t, q, water, condensed, evaporated, generated, rain, mass


@lru_cache(maxsize=1)
def background() -> np.ndarray:
    grid = NeuralAtmosV2Grid()
    heights = grid.background_heights(grid.latlon()[0][WEST])
    return np.stack(heights[1:3])


def q_ascent(z: np.ndarray, t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """First vertical mode of the Q-vector omega equation, hPa per hour.

    Use 850 and 700 hPa heights, temperature and the area mean static
    stability parameter. Smooth before differentiating to limit the effects
    of imbalance. Only a broad ascent diagnostic is justified by this grid.
    A sinusoidal pressure mode spans 500 hPa. Ignore beta and heating in
    this diagnostic. A horizontal cell is the common unit in Q and the
    screened inverse Laplacian, so their two spatial factors cancel.
    """
    if z.shape != t.shape or z.shape != (2, *f.shape) or np.min(f) <= 0:
        raise ValueError("Invalid height/temperature pair")
    sigma = (
        thermo.RD
        * np.mean(t)
        / 77500
        * (np.mean(np.log(t[1] / t[0])) + thermo.KAPPA * math.log(850 / 700))
        / 15000
    ).clip(0.8e-6, 5e-6)
    length = (
        math.sqrt(float(sigma))
        * 50000
        * spin.HOUR
        / (math.pi * float(np.mean(f)) * spin.DX)
    )
    forcing = np.zeros_like(f)
    for height, temp, level in zip(z, t, (85000, 70000), strict=True):
        y, x = np.gradient(tr.smooth(height, 6.0))
        vg = np.stack([y, -x]) * (thermo.GRAVITY * (spin.HOUR / spin.DX) ** 2 / f)
        _, conv = spin.frontogenesis(tr.smooth(temp, 6.0), vg)
        forcing += conv * (thermo.RD / (100 * level * sigma))
    return spin.invert(forcing, length)


@dataclass
class Column:
    p: np.ndarray
    t: np.ndarray
    vapor: np.ndarray
    wind: np.ndarray
    height: np.ndarray

    @classmethod
    def sample(cls, z: np.ndarray) -> Column:
        _, _, x, y, _ = tr.grid()
        sea, wind = lift.project(z)
        p = np.stack([sea, *(np.full_like(sea, h) for h in lift.LEVELS)])
        t = tr.sample(z[[1, 7, 12, 17]], x, y)
        t += np.array(lift.TEMPS, "f")[:, None, None] + thermo.K
        dew = tr.sample(z[[2, 8, 13, 18]], x, y)
        dew += np.array(lift.DEWS, "f")[:, None, None] + thermo.K
        t = t.clip(185, 330)
        q = thermo.mixing(np.minimum(t, dew.clip(170, 330)), p[:4])
        height = tr.sample(background() + z[[11, 16]], x, y)
        return cls(p, t, q, wind, height)


def vertical(a: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Interpolate upstream values for one hour without crossing a level.

    At the upper and lower boundaries, take the boundary value for inflow.
    No extrapolated values below ground or above the measured layer.
    """
    if a.shape[1:] != p.shape or w.shape != p.shape:
        raise ValueError("Incorrect vertical shape")
    dp = p[:-1] - p[1:]
    out = a.copy()
    change = a[:, :-1] - a[:, 1:]
    out[:, 1:] += change * (-w[1:] / dp).clip(0, 1)
    out[:, :-1] -= change * (w[:-1] / dp).clip(0, 1)
    return out


def forecast(state: np.ndarray, anomaly: np.ndarray) -> Iterator[np.ndarray]:
    """Evolve an issued column. Yield one normalized diagnostic at F01 to F18."""
    if (
        state.shape != (19, 27, 128, 144)
        or anomaly.shape != (19, tr.HEIGHT, tr.WIDTH)
        or not np.isfinite(state).all()
        or not np.isfinite(anomaly).all()
    ):
        raise ValueError("Unmatched circulation and moisture")
    x, y = tr.grid()[:2]
    coriolis, weight = spin.environment()
    relaxation = weight * math.exp(-1 / 6)
    prev = Column.sample(state[0])
    t, vapor = prev.t, prev.vapor
    cloud = np.zeros_like(t)
    for h in range(1, len(state)):
        col = Column.sample(state[h])
        mean_wind = 0.5 * (prev.wind + col.wind)
        # Transfer the measured rotation, not apparent cloud-top divergence,
        # to transport within the cloud layer. Retain the marine surface wind.
        zeta = 0.5 * (anomaly[h - 1] + anomaly[h])
        rot = tr.bounded(spin.rotational(zeta, 42.0), 8.0)
        winds = (
            mean_wind[:, :4]
            + rot[:, None]
            * (np.array([0.0, 0.25, 0.55, 1.0], "f")[None, :, None, None])
        )
        old = np.stack([t * (1000 / prev.p[:4]) ** thermo.KAPPA, vapor, cloud])
        for i in range(4):
            dx, dy = spin.back(winds[:, i], steps=2)
            if not i:
                dp = col.p[0] - tr.sample(prev.p[0], x + dx, y + dy)
            old[:, i] = tr.sample(old[:, i], x + dx, y + dy)
        div = np.gradient(mean_wind[0], axis=2) + np.gradient(mean_wind[1], axis=1)
        w = lift.omega(col.p, dp, np.stack([tr.smooth(v, 2.0) for v in div]))
        balanced = q_ascent(col.height, col.t[2:], coriolis)
        # The two estimates share information. Interpolate rather than
        # adding the lift twice. Retain both as separate diagnostics.
        moving = np.concatenate([np.zeros_like(w[:1]), w[:3]])
        moving[1:] += (balanced - w[:3]) * np.array([0.15, 0.30, 0.50], "f")[
            :, None, None
        ]
        theta, q, liquid = vertical(old, col.p[:4], moving.clip(-75, 75))
        dry = theta * (col.p[:4] / 1000) ** thermo.KAPPA
        # Open boundaries return to the water and heat of the larger domain.
        t = col.t + relaxation * (dry - col.t)
        q = col.vapor + relaxation * (q - col.vapor)
        water = exchange(t, q.clip(0), liquid.clip(0) * weight, col.p[:4])
        t, vapor, cloud, cond, evaporated, generated, rain, mass = water
        sat = thermo.mixing(t, col.p[:4])
        deficits = (sat - vapor).clip(0) * mass
        rh = (vapor / sat.clip(1e-7)).clip(0, 1)
        # Linearized moisture contribution to moist enthalpy in kelvin.
        energy = t + HEAT * vapor
        front, _ = spin.frontogenesis(tr.smooth(t[2], 2), winds[:, 2])
        moist = tr.smooth((energy[1] + energy[2]) * 0.5, 2)
        hfront, _ = spin.frontogenesis(moist, winds[:, 2])
        gradient = np.hypot(*np.gradient(moist)) * (100000 / spin.DX)
        instability = (
            energy[2]
            - energy[3]
            + (col.height[0] - col.height[1]) * (thermo.GRAVITY / thermo.CP)
        )
        channels = np.stack(
            [
                -w[0] / 5,
                -w[1] / 8,
                -w[2] / 10,
                -balanced / 5,
                zeta * 5,
                front,
                hfront / 2,
                gradient / 5,
                instability / 6,
                np.log1p(deficits[:2].sum(0)),
                np.log1p(deficits[2:].sum(0)),
                (old[1, 3] - vapor[3]) * 1000,
                np.log1p(20 * cond),
                np.log1p(20 * (cloud * mass).sum(0)),
                np.log1p(20 * evaporated),
                np.log1p(20 * generated),
                np.log1p(20 * rain),
                (rh[1] - 0.8) * 5,
                (rh[2] - 0.8) * 5,
                (rh[3] - 0.8) * 5,
            ]
        ).astype("f")
        if channels.shape[0] != CHANNELS or not np.isfinite(channels).all():
            raise ValueError("Unstable water diagnostics")
        yield channels
        prev = col
