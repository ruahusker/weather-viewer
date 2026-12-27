"""An hourly, observation-driven state update, tested offline against a reset.

Both branches use the same original FART launch and its sequence of station
guidance. The reset branch advances one hour, discards its adjustments and
starts afresh. The rolling branch returns adjusted mass, wind, temperature
and vapor to the next step. No future observations enter either trajectory.
This is a nudged diagnostic model. It does not resolve individual updrafts.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.plains.kinematics import KNOT
from pipeline.plains.thermo import CP, KAPPA, LV, RV
from scripts.fart_analysis import background as bg
from scripts.fart_analysis import balance as bal
from scripts.fart_analysis import mapping
from scripts.fart_analysis import transport as tr

P = bg.P
THETA = (1000.0 / P) ** KAPPA
HOUR = 3600.0
# The starting weights deliberately favor station guidance. Corrections stay
# bounded during long dry stretches and after leaving observed upstream air.
CARRY = 0.60
THERMAL = 0.26
VAPOR = 0.45
WIND = 0.32
TOP = tr.INTERFACE


def norm_limit(uv: np.ndarray, cap: float) -> np.ndarray:
    return (
        uv
        * np.minimum(1.0, cap / np.maximum(1e-6, np.hypot(uv[..., 0], uv[..., 1])))[
            ..., None
        ]
    )


def limit_temperature(temp: np.ndarray, vapor: np.ndarray) -> tuple:
    """Release latent heat while taking condensate from a supersaturated parcel."""
    qs = tr.specific(temp)
    liquid = np.maximum(0.0, vapor - qs) / (
        1.0 + LV**2 * qs / (CP * RV * (temp + 273.15) ** 2)
    )
    t = temp + liquid * (LV / CP)
    q = np.clip(vapor - liquid, 0.0, tr.specific(t))
    return t, q, vapor - q


@dataclass
class Weather:
    pressure: np.ndarray
    ok: np.ndarray
    temp: np.ndarray
    vapor: np.ndarray
    wind: np.ndarray

    @classmethod
    def raw(cls, ground: np.ndarray, air: np.ndarray) -> Weather:
        ok = bg.valid(air, ground)
        t = air[..., 0]
        q = tr.specific(np.minimum(t, air[..., 1]))
        return cls(
            ground[:, 0],
            ok,
            t,
            np.where(ok, q, 0.0),
            np.where(ok[..., None], air[..., 2:4] * KNOT, 0.0),
        )

    @classmethod
    def from_run(cls, run: bg.Weather, h: int) -> Weather:
        return cls.raw(
            mapping.at_hour(run.ground, h, 3), mapping.at_hour(run.air, h, 3)
        )

    def relative(self) -> np.ndarray:
        return np.clip(self.vapor / np.maximum(tr.specific(self.temp), 1e-7), 0.0, 1.0)

    def change(self, other: Weather) -> np.ndarray:
        x = np.concatenate(
            [
                (self.temp - other.temp)[..., None],
                100 * (self.relative() - other.relative())[..., None],
                self.wind - other.wind,
            ],
            axis=-1,
        )
        return np.where((self.ok & other.ok)[..., None], x, 0.0)


@dataclass
class Budget:
    pressure: np.ndarray
    velocity: np.ndarray
    omega: np.ndarray
    depth: np.ndarray
    residual: float


class Update:
    def __init__(self, mesh: bg.Mesh, km: int):
        self.mesh = mesh
        self.km = km
        self.flow = tr.Flow.build(mesh)
        self.pad = bal.pad(mesh.mask)
        self.project = bal.Projection.create(mesh.mask.shape, km * 1000)
        f = self.flow
        self.det = f.col_e * f.row_n - f.col_n * f.row_e
        if not np.isfinite(self.det).all() or np.any(abs(self.det) < 1e-14):
            raise ValueError("Bad projected metric")
        a = HOUR * mesh.geometry.coriolis[mesh.mask, None]
        self.cos = np.cos(a)
        self.sin = np.sin(a)

    def extend(self, x: np.ndarray) -> np.ndarray:
        a = np.empty((*self.mesh.mask.shape, *x.shape[1:]), "f")
        a[self.mesh.mask] = x
        a[~self.mesh.mask] = a[self.pad]
        return a

    def budget(self, weather: Weather, next_pressure: np.ndarray) -> Budget:
        f = self.flow
        p = weather.pressure
        depth, _ = tr.layers(p, weather.ok)
        total = depth.sum(-1)
        if (total <= 0.0).any():
            raise ValueError("No air mass")
        u, v = weather.wind[..., 0], weather.wind[..., 1]
        sigma = 22500.0 / (self.km * 1000)

        def face(q: np.ndarray, axis: int) -> np.ndarray:
            return bal.faces(bal.width(self.extend(q), sigma), axis)

        x = face((f.col_e * u + f.col_n * v) * depth * HOUR, 1)
        y = face((f.row_e * u + f.row_n * v) * depth * HOUR, 0)
        change = self.extend(next_pressure - p)
        div = bal.tendency(x, y)
        s, dx, dy = self.project.solve(change + div.sum(-1))
        fraction = bal.width(self.extend(depth), sigma)
        fraction /= fraction.sum(-1, keepdims=True)
        div += bal.tendency(
            dx[..., None] * bal.faces(fraction, 1),
            dy[..., None] * bal.faces(fraction, 0),
        )
        tendency = (change - s)[self.mesh.mask]
        layer = div[self.mesh.mask]
        residual = float(np.max(np.abs(tendency + layer.sum(-1))))
        if not np.isfinite(residual) or residual > 0.01:
            raise ValueError("Unclosed pressure step")
        a = (0.5 * (dx[:, 1:] + dx[:, :-1])[self.mesh.mask] / (HOUR * total))[:, None]
        b = (0.5 * (dy[1:] + dy[:-1])[self.mesh.mask] / (HOUR * total))[:, None]
        wind = np.stack(
            [
                (a * f.row_n - b * f.col_n) / self.det,
                (b * f.col_e - a * f.row_e) / self.det,
            ],
            -1,
        )
        partial = np.clip((P - TOP) / np.maximum(depth, 1.0), 0.0, 1.0)
        omega = tendency[:, None] + np.cumsum(layer, axis=-1) - partial * layer
        omega = np.where(weather.ok, omega, 0.0)
        omega /= np.maximum(1.0, np.max(abs(omega), axis=1, keepdims=True) / 34.0)
        return Budget(p + tendency, wind, omega, depth, residual)

    def step(self, previous: Weather, current: Weather, future: Weather) -> tuple:
        """Advance departures, then constrain them to the next FART forecast hour."""
        d = previous.pressure - current.pressure
        budget = self.budget(previous, future.pressure + CARRY * d)
        ok = previous.ok & future.ok
        adjust = norm_limit(budget.velocity, 8.0)
        uv = previous.wind + adjust
        route = self.flow.parcel(uv, budget.omega, ok, 1.0)
        support = route.support
        # Transport potential temperature and specific humidity together.
        # The weighted mean with the next guidance avoids double advection.
        theta = (previous.temp + 273.15) * THETA
        estimate = route.apply(theta) / THETA - 273.15
        vapor = route.apply(previous.vapor)
        t = future.temp + THERMAL * support * np.clip(estimate - future.temp, -8.0, 8.0)
        q = future.vapor + VAPOR * support * (vapor - future.vapor)
        t, q, water = limit_temperature(t, q)
        # Advect only the change in horizontal velocity. The original
        # FART guidance already carries the background steering flow.
        anomaly = previous.wind - current.wind
        a, b = [route.apply(anomaly[..., i]) for i in range(2)]
        inertia = np.stack(
            [a * self.cos + b * self.sin, b * self.cos - a * self.sin], -1
        )
        departure = CARRY * inertia + WIND * adjust
        velocity = future.wind + support[..., None] * norm_limit(departure, 5.0)
        pressure = future.pressure + np.clip(
            budget.pressure - future.pressure, -2.0, 2.0
        )
        # A level exposed by a terrain crossing inherits no past anomaly.
        valid = future.ok & (pressure[:, None] > P)
        after = Weather(
            pressure,
            valid,
            np.where(valid, t, future.temp),
            np.where(valid, q, 0.0),
            np.where(valid[..., None], velocity, 0.0),
        )
        condensate = (np.where(valid, water, 0) * budget.depth).sum(-1) * (
            100.0 / 9.80665
        )
        if (
            not all(
                np.isfinite(x).all() for x in (t, q, velocity, pressure, condensate)
            )
            or np.min(q) < -1e-7
        ):
            raise ValueError("Invalid atmospheric state")
        return after, condensate, budget
