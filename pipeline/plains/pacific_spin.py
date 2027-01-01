"""Limited-area circulation and frontogenesis diagnostics for Pacific echoes.

North is up and the row coordinate increases southward. Wind here is in 12 km
cells per hour, relative vorticity and divergence in inverse hours. Recover a
non-divergent perturbation from forecast vorticity using a screened Poisson
solve. No center, radius, winding direction, band count or rain area is given.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.fft import dstn, idstn

from . import pacific_imagery as geo
from . import pacific_lift as lift
from . import pacific_transport as tr
from .neural_atmos_v2 import NeuralAtmosV2Grid
from .pacific_cloud import WEST

VERSION = "pacific-spin-1"
DX = tr.STRIDE * geo.STEP
HOUR = 3600.0
DAY_OMEGA = 1.45842e-4


def curl(wind: np.ndarray) -> np.ndarray:
    """Cyclonic vorticity in the Northern Hemisphere is positive."""
    return np.gradient(wind[0], axis=0) - np.gradient(wind[1], axis=1)


def divergence(wind: np.ndarray) -> np.ndarray:
    return np.gradient(wind[0], axis=1) + np.gradient(wind[1], axis=0)


def filter_wind(wind: np.ndarray, sigma: float) -> np.ndarray:
    return np.stack([tr.smooth(q, sigma) for q in wind])


@lru_cache(maxsize=12)
def eigen(shape: tuple[int, int], radius: float) -> np.ndarray:
    """Finite-difference Laplacian with zero value on the outer faces."""
    if radius <= 0 or not np.isfinite(radius):
        raise ValueError("Invalid adjustment scale")
    h, w = shape
    a, b = [
        4 * np.sin(np.pi * np.arange(1, n + 1, dtype="f") / (2 * n)) ** 2
        for n in (h, w)
    ]
    return -1.0 / (a[:, None] + b[None, :] + radius**-2)


def invert(x: np.ndarray, radius: float) -> np.ndarray:
    """Solve (Laplacian - radius**-2) field = x with no wrap-around."""
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Invalid circulation forcing")
    return idstn(dstn(x, type=2, workers=1) * eigen(x.shape, radius), type=2, workers=1)


def rotational(zeta: np.ndarray, radius: float) -> np.ndarray:
    psi = invert(zeta, radius)
    uy, ux = np.gradient(psi)
    return np.stack([uy, -ux])


@lru_cache(maxsize=1)
def environment() -> tuple[np.ndarray, np.ndarray]:
    col, row, mx, my, _ = tr.grid()
    lat = tr.sample(NeuralAtmosV2Grid().latlon()[0][WEST], mx, my)
    f = DAY_OMEGA * np.sin(np.radians(lat)) * HOUR
    dist = np.minimum.reduce((col, row, col.max() - col, row.max() - row))
    return f.astype("f"), np.sin(np.pi / 2 * (dist / 18).clip(0, 1)) ** 2


def balanced(p: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Approximate geostrophic wind from large-scale sea-level pressure in hPa."""
    if p.shape != f.shape or np.any(f <= 0):
        raise ValueError("Invalid pressure balance")
    py, px = np.gradient(tr.smooth(p, 8.0))
    return np.stack([py, -px]) * ((100.0 * HOUR**2) / (1.18 * DX**2 * f))


def observed(goes: dict, issue: int) -> tuple[np.ndarray, np.ndarray]:
    """Combine measured C13 cloud and C10 water-vapor motion by local quality."""
    clocks = goes["clocks"]
    cutoff = issue * 3600 - np.array(geo.OFFSETS) * 60
    if (
        int(goes["hours"]) != issue
        or clocks.shape != (6, 2)
        or not np.all(
            (clocks[:, 0] <= cutoff)
            & (clocks[:, 0] >= cutoff - 720)
            & (clocks[:, 0] <= clocks[:, 1])
            & (clocks[:, 1] <= issue * 3600)
        )
    ):
        raise ValueError("Unissued satellite motion")
    data = goes["data"]
    votes = []
    quality = []
    for i in (0, 1):
        now, old = data[i], data[i + 4]
        dt = (clocks[i, 0] - clocks[i + 4, 0]) / HOUR

        # Center the brightness contrast separately for each band. The
        # water-vapor channels have lower contrast than the window channel.
        def kelvin(a: np.ndarray, i: int = i) -> np.ndarray:
            t = 190 + (a.astype("f") - 1) * 0.55
            if i == 1:
                t = (t - 245) * 1.6 + 245
            return np.where(a > 0, t, 255.0)

        motion, q, _ = tr.observed_flow(
            kelvin(old), kelvin(now), ((old > 0) & (now > 0)).astype("f"), dt
        )
        votes.append(motion / tr.STRIDE)
        quality.append(q)
    # A confident measurement may constrain the rotational part of the
    # steering flow. A cloud displacement is not a surface wind observation.
    mass = tr.smooth(quality[0] + quality[1], 3.5)
    wind = filter_wind(votes[0] * quality[0] + votes[1] * quality[1], 3.5) / mass.clip(
        0.02
    )
    return wind, (mass / 0.8).clip(0, 1)


def back(wind: np.ndarray, steps: int = 4) -> np.ndarray:
    """One hour of midpoint trajectories. Sample the original field only once."""
    if wind.shape != (2, tr.HEIGHT, tr.WIDTH) or not 1 <= steps <= 16:
        raise ValueError("Invalid velocity for trajectory")
    pos = np.stack(tr.grid()[:2])
    d = np.zeros_like(pos)
    for _ in range(steps):
        p = pos + d
        halfway = p - tr.sample(wind, *p) * (0.5 / steps)
        d -= tr.sample(wind, *halfway) / steps
    return d


def frontogenesis(t: np.ndarray, wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal thermal-gradient production and cross-front forcing.

    Return kinematic gradient change in K per 100 km per 3 hours and a
    scaled convergence of the deformation vector. This diagnostic uses
    the forecast flow, with no assumption of geostrophic balance in it.
    """
    y, x = np.gradient(t)
    uy, ux = np.gradient(wind[0])
    vy, vx = np.gradient(wind[1])
    qx = -(ux * x + vx * y)
    qy = -(uy * x + vy * y)
    tendency = (x * qx + y * qy) / np.hypot(x, y).clip(0.01)
    force = -divergence(np.stack([qx, qy]))
    return tendency * (3 * 100000 / DX), force


class Circulation:
    """Advect absolute vorticity with convergence and the FART wind boundaries."""

    def __init__(self, state: np.ndarray, goes: dict, issue: int) -> None:
        if state.shape != (19, 27, 128, 144) or not np.isfinite(state).all():
            raise ValueError("Invalid Pacific column")
        self.f, self.weight = environment()
        self.x, self.y = tr.grid()[:2]
        self.obs, self.conf = observed(goes, issue)
        self.state = state

    def background(self, h: int) -> tuple:
        p, all_wind = lift.project(self.state[h])
        env = filter_wind(0.45 * all_wind[:, 2] + 0.55 * all_wind[:, 3], 2.5)
        pg = balanced(p, self.f)
        # Ground pressure informs the rotational component. Eliminate the
        # pressure wind's broad translation and limit imbalance near terrain.
        surface = filter_wind(all_wind[:, 0], 8.0)
        delta = tr.bounded(pg - surface, 4.0)
        env += rotational(curl(filter_wind(delta, 4.0)) * self.weight, 22.0) * 0.5
        return env, curl(env), tr.smooth(divergence(env), 4.0).clip(-0.09, 0.09)

    def integrate(self) -> tuple[np.ndarray, np.ndarray]:
        """Return projected steering winds and vorticity relative to the environment."""
        f, w = self.f, self.weight
        ub, background, div = self.background(0)
        innovation = tr.bounded(self.obs - ub, 6.0) * self.conf
        anomaly = curl(filter_wind(innovation, 4.0)) * w
        zeta = background + anomaly
        velocity = ub + tr.bounded(rotational(anomaly, 27.0), 6.0)
        winds = [velocity]
        extra = [anomaly]
        for h in range(1, 19):
            prev = ub
            ub, background, d = self.background(h)
            mid = velocity + 0.5 * (ub - prev)
            dx, dy = back(mid)
            advected = tr.sample(zeta + f, self.x + dx, self.y + dy)
            expansion = 0.5 * (d + tr.sample(div, self.x + dx, self.y + dy))
            forecast = advected * np.exp(-expansion) - f
            # Incremental relaxation to the evolving larger-scale atmosphere.
            anomaly = (
                tr.smooth((forecast - background).clip(-1.0, 1.0), 0.7)
                * w
                * math.exp(-1 / 12)
            )
            zeta = background + anomaly
            div = d
            velocity = ub + tr.bounded(rotational(anomaly, 27.0), 6.0)
            winds.append(velocity)
            extra.append(anomaly)
        return np.stack(winds), np.stack(extra)


def transport(winds: np.ndarray) -> np.ndarray:
    """Track the coordinates of the launch scan, with midpoint substeps."""
    if winds.shape != (19, 2, tr.HEIGHT, tr.WIDTH) or not np.isfinite(winds).all():
        raise ValueError("Invalid transport trajectory")
    col, row = tr.grid()[:2]
    out = np.zeros_like(winds)
    for h in range(1, len(winds)):
        shift = back((winds[h - 1] + winds[h]) * 0.5)
        out[h] = shift + tr.sample(out[h - 1], col + shift[0], row + shift[1])
    return out


def potential(d: np.ndarray, radius: float) -> np.ndarray:
    """The complementary irrotational velocity from the divergence potential."""
    return np.stack(np.gradient(invert(d, radius))[::-1])


class Wave(Circulation):
    """Evolve a cloud-layer disturbance in the translating environmental flow.

    Carry the broad measured drift separately. A curl inversion alone cannot
    restore uniform translation. Transport small-scale rotation as absolute
    vorticity instead of freezing a compass direction on each parcel.
    """

    def ambient(self, h: int) -> tuple:
        _, v = lift.project(self.state[h])
        mid = filter_wind((v[:, 3] + v[:, 4]) * 0.5, 5.0)
        # Use lower-tropospheric convergence for vortex stretching. Apparent
        # satellite divergence can also result from growing cloud tops.
        layer = (v[:, 2] + v[:, 3]) * 0.5
        conv = -tr.smooth(divergence(layer), 6.0)
        return mid, conv.clip(-0.1, 0.1)

    def integrate(self) -> tuple[np.ndarray, np.ndarray]:
        ub, c = self.ambient(0)
        column = self.obs - ub
        confidence = self.conf
        large = filter_wind(column * confidence, 16.0) / tr.smooth(
            confidence, 16.0
        ).clip(0.2)
        large = tr.bounded(large, 8.0) * self.weight
        u = ub + large
        measured = filter_wind(tr.bounded(self.obs - u, 7.0) * confidence, 1.5)
        zeta = curl(u + measured)
        d = divergence(measured)
        winds = [u + measured]
        extra = [curl(measured)]
        for h in range(1, 19):
            previous = ub
            ub, new_c = self.ambient(h)
            steering = u + 0.5 * (ub - previous)
            shift = back(steering)
            x, y = self.x + shift[0], self.y + shift[1]
            large = tr.sample(large, x, y) * math.exp(-1 / 16) * self.weight
            u = ub + large
            advected = tr.sample(zeta + self.f, x, y)
            stretch = 0.5 * (tr.sample(c, x, y) + new_c)
            zeta_bg = curl(u)
            anomaly = (advected * np.exp(stretch) - self.f - zeta_bg).clip(-1.0, 1.0)
            anomaly *= math.exp(-1 / 18) * self.weight
            zeta = zeta_bg + anomaly
            d = tr.sample(d, x, y) * math.exp(-1 / 5) * self.weight
            residual = rotational(anomaly, 42.0) + potential(d, 24.0)
            winds.append(u + tr.bounded(residual, 8.0))
            extra.append(anomaly)
            c = new_c
        return np.stack(winds), np.stack(extra)
