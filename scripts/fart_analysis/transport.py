"""Physical evolution of observation increments on a pressure coordinate mesh.

The unmodified FART atmosphere is a prescribed, time-changing background.
Advance wind and vapor *departures* from it. With no launch departures, the
operator exactly recovers r29. Temperature, pressure and terrain stay fixed
to the same FART forecast in every treatment. This is not a replacement
for a fully compressible model or microphysics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pipeline.plains.kinematics import KNOT
from pipeline.plains.thermo import mixing
from scripts.fart_analysis.background import NLEVEL, Mesh, P, Weather, valid
from scripts.fart_analysis.mapping import at_hour

# hPa. Store levels from the ground upward. Close the top at 250 hPa.
INTERFACE = np.r_[0.5 * (P[:-1] + P[1:]), 250.0].astype("f")
# Slowly relax toward FART as the observations age and become less relevant.
WIND_RELAX = 18.0
VAPOR_RELAX = 36.0


def specific(temp_c: np.ndarray) -> np.ndarray:
    """Saturation specific humidity at the supplied temperature (kg/kg)."""
    mu = mixing(temp_c + 273.15, P)
    return mu / (1 + mu)


def layers(surface: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pressure thickness of the represented air. No flow through hidden levels."""
    if np.any(np.diff(ok.astype(np.int8), axis=1) < 0) or not ok[:, -1].all():
        raise ValueError("Disjoint atmospheric column")
    top = np.where(ok, INTERFACE, surface[:, None])
    bottom = np.column_stack((surface, top[:, :-1]))
    return bottom - top, bottom


def vertical(
    div: np.ndarray, surface: np.ndarray, ok: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Diagnose dp/dt in hPa/h from the vertical distribution of divergence.

    The common r29 surface pressure carries the column mass change. Remove
    only the depth mean when estimating redistribution. Retain low-level
    convergence balanced by outflow above it. Integrate upward from zero
    relative flux at terrain. The top residual should vanish up to rounding.
    """
    dp, bottom = layers(surface, ok)
    den = dp.sum(1, keepdims=True)
    mean = (div * dp).sum(1, keepdims=True) / den
    slope = (div - mean) * 3600.0
    flux = np.cumsum(slope * dp, axis=1)
    before = np.column_stack((np.zeros(len(dp), "f"), flux[:, :-1]))
    omega = np.where(ok, before + (bottom - P) * slope, 0.0)
    # Limit a whole column together to keep signs and vertical balance.
    factor = np.maximum(1.0, np.abs(omega).max(1, keepdims=True) / 24.0)
    return omega / factor, flux[:, -1]


@dataclass
class Flow:
    col_e: np.ndarray
    row_e: np.ndarray
    col_n: np.ndarray
    row_n: np.ndarray
    curve: np.ndarray
    mask: np.ndarray
    rr: np.ndarray
    cc: np.ndarray
    index: np.ndarray
    adj: np.ndarray

    @classmethod
    def build(cls, mesh: Mesh) -> Flow:
        a = mesh.geometry
        mask = mesh.mask
        fields = [
            x[mask, None]
            for x in (a.col_east, a.row_east, a.col_north, a.row_north, a.curvature)
        ]
        rr, cc = np.nonzero(mask)
        index = np.full(mask.shape, -1, "i4")
        index[mask] = np.arange(len(rr))
        border = np.pad(index, 1, constant_values=-1)
        adj = np.stack(
            [
                border[rr + 1 + r, cc + 1 + c]
                for r, c in ((0, -1), (0, 1), (-1, 0), (1, 0))
            ]
        )
        return cls(
            *fields, mask, rr[:, None].astype("f"), cc[:, None].astype("f"), index, adj
        )

    def divergence(self, uv: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """Wind in m/s, true east/north. Use one-sided differences next to terrain."""
        m = ok[self.adj] & (self.adj[..., None] >= 0)

        def gradient(index: int) -> np.ndarray:
            f = uv[self.adj[index : index + 2]]
            good = m[index : index + 2]
            delta = np.where(good[..., None], f, uv[None])
            return (delta[1] - delta[0]) * np.where(
                good.all(0)[..., None], np.float32(0.5), np.float32(1)
            )

        dc = gradient(0)
        dr = gradient(2)
        div = (
            dc[..., 0] * self.col_e
            + dr[..., 0] * self.row_e
            + dc[..., 1] * self.col_n
            + dr[..., 1] * self.row_n
        )
        return np.where(ok, div - uv[..., 1] * self.curve, 0.0)

    def parcel(
        self, uv: np.ndarray, omega: np.ndarray, ok: np.ndarray, dt: float
    ) -> Parcel:
        x = self.cc - (3600 * dt) * (self.col_e * uv[..., 0] + self.col_n * uv[..., 1])
        y = self.rr - (3600 * dt) * (self.row_e * uv[..., 0] + self.row_n * uv[..., 1])
        return Parcel.build(self.index, x, y, ok, -dt * omega)


@dataclass
class Parcel:
    source: np.ndarray
    weight: np.ndarray
    next_layer: np.ndarray
    fraction: np.ndarray
    support: np.ndarray

    @classmethod
    def build(
        cls,
        index: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        ok: np.ndarray,
        shift: np.ndarray,
    ) -> Parcel:
        """Bilinear departure points and a monotone step in the vertical.

        Damp increments at the lateral boundary. A missing donor cannot be
        interpreted as a parcel of zero specific humidity.
        """
        ny, nx = index.shape
        ix = np.floor(x).astype("i4")
        iy = np.floor(y).astype("i4")
        a, b = x - ix.astype("f"), y - iy.astype("f")
        w = np.stack(((1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b))
        i = iy[None] + np.array([0, 0, 1, 1], "i4")[:, None, None]
        j = ix[None] + np.array([0, 1, 0, 1], "i4")[:, None, None]
        src = index[i.clip(0, ny - 1), j.clip(0, nx - 1)]
        allowed = (i >= 0) & (j >= 0) & (i < ny) & (j < nx) & (src >= 0)
        k = np.arange(NLEVEL, dtype="i4")[None]
        src = src.clip(min=0) * NLEVEL + k
        w *= allowed & ok.ravel()[src]
        total = w.sum(0)
        w /= np.maximum(1.0e-6, total)[None]
        layer = np.where(shift > 0, k - 1, k + 1).clip(0, NLEVEL - 1)
        target = layer + np.arange(len(ok), dtype="i4")[:, None] * NLEVEL
        dp = np.abs(P[layer] - P)
        fraction = (np.abs(shift) / np.maximum(dp, 1)).clip(0, 1)
        fraction *= ok & ok.ravel()[target] & (dp > 0) & (total.ravel()[target] > 0.49)
        support = np.where(ok, np.minimum(1.0, 2.0 * total), 0.0)
        return cls(src, w, target, fraction, support)

    def apply(self, field: np.ndarray) -> np.ndarray:
        """Trace scalar fields independently using one shared path."""
        values = field.ravel()
        # Keep a missing donor out of interpolation even for NaN test inputs.
        x = np.zeros_like(self.weight[0])
        for idx, w in zip(self.source, self.weight, strict=True):
            x += w * np.where(w > 0, values[idx], 0.0)
        return x + self.fraction * (x.ravel()[self.next_layer] - x)


@dataclass
class State:
    ground: np.ndarray
    mask: np.ndarray
    wind: np.ndarray
    q: np.ndarray
    sat: np.ndarray

    @classmethod
    def at(cls, w: Weather, lead: int) -> State:
        g = at_hour(w.ground, lead, 3)
        u = at_hour(w.air, lead, 3)
        ok = valid(u, g)
        sat = specific(u[..., 0])
        q = specific(np.minimum(u[..., 0], u[..., 1]))
        return cls(
            g, ok, u[..., 2:4] * KNOT, np.where(ok, q, 0.0), np.where(ok, sat, 0.0)
        )

    def constrain(self, dq: np.ndarray) -> np.ndarray:
        return np.where(self.mask, np.clip(dq, -self.q, self.sat - self.q), 0.0)


@dataclass
class Result:
    fields: np.ndarray
    maximum_closure: float
    limited: int
    above: int

    @property
    def pressure_steps(self) -> int:
        return len(self.fields)


def evolve(
    flow: Flow, w: Weather, launch: np.ndarray, geometry: np.ndarray, last: int = 60
) -> Result:
    """Carry three vapor estimates along matched hourly FART trajectories.

    Channels are independent humidity, coupled humidity, geometry control
    humidity, the common east/north wind change and passive geometry control. Use the difference of
    transported total and background vapor to avoid adding ordinary FART
    advection a second time. Reapply saturation and pressure at every step.
    """
    if (
        not 0 <= last <= 60
        or launch.shape != (*w.air.shape[1:3], 3)
        or geometry.shape != launch.shape
    ):
        raise ValueError("Invalid launch")
    if not np.array_equal(launch[..., 1:], geometry[..., 1:]) or not all(
        np.isfinite(x).all() for x in (launch, geometry)
    ):
        raise ValueError("Unmatched winds or bad input")
    state = State.at(w, 0)
    uv = np.where(state.mask[..., None], launch[..., 1:], 0.0)
    passive = state.constrain(launch[..., 0] * 0.01 * state.sat)
    coupled = passive.copy()
    empty = state.constrain(geometry[..., 0] * 0.01 * state.sat)
    independent_empty = empty.copy()
    result = np.empty((last + 1, *state.mask.shape, 6), "f")
    closure = 0.0
    limited = above = 0
    decay_w = np.float32(np.exp(-1 / WIND_RELAX))
    decay_q = np.float32(np.exp(-1 / VAPOR_RELAX))
    for t in range(last + 1):
        result[t, ..., :3] = (
            np.stack([passive, coupled, empty], -1)
            * 100
            / np.maximum(state.sat, 1.0e-8)[..., None]
        )
        result[t, ..., 3:5] = uv
        result[t, ..., 5] = independent_empty * 100 / np.maximum(state.sat, 1.0e-8)
        if t == last:
            break
        after = State.at(w, t + 1)
        ok = state.mask & after.mask
        # Time-centred trajectories. A layer emerging from the terrain starts
        # on r29 with no correction until it receives a valid upstream parcel.
        v = 0.5 * (state.wind + after.wind)
        pressure = 0.5 * (state.ground[:, 0] + after.ground[:, 0])
        omega, a = vertical(flow.divergence(v, ok), pressure, ok)
        adjusted = v + uv
        change, b = vertical(flow.divergence(adjusted, ok), pressure, ok)
        closure = max(closure, float(abs(a).max()), float(abs(b).max()))
        base = flow.parcel(v, omega, ok, 1.0)
        active = flow.parcel(adjusted, change, ok, 1.0)
        transport = base.apply(state.q)
        reliability = np.minimum(active.support, base.support)
        wet = active.apply(state.q + coupled) - transport
        test = active.apply(state.q + empty) - transport
        fixed = base.apply(passive) * base.support
        new = decay_q * wet * reliability
        new_limited = after.constrain(new)
        limited += int((np.abs(new_limited - new) > 1.0e-9).sum())
        above += int(ok.sum())
        coupled = new_limited
        empty = after.constrain(decay_q * test * reliability)
        independent_empty = after.constrain(
            decay_q * base.apply(independent_empty) * base.support
        )
        passive = after.constrain(decay_q * fixed)
        uv = (
            decay_w
            * base.support[..., None]
            * np.stack((base.apply(uv[..., 0]), base.apply(uv[..., 1])), -1)
        )
        state = after
    if not np.isfinite(result).all() or closure > 1.0e-3:
        raise ValueError(f"Nonphysical correction, column closure residual {closure}")
    return Result(result, closure, limited, above)
