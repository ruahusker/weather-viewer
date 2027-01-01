"""Private coupled upper and lower circulation for Pacific reflectivity.

Predict departures from two time-dependent FART steering layers. The
equal-depth quasi-geostrophic PV inversion is performed in external
and internal modes. The environment supplies advection, vertical shear
and beta. The perturbation can tilt, spin up a second layer and force
ascent. The mean flow and lateral conditions remain FART's own.

Model distances are in 12 km grid cells, times in hours. Positive
cyclonic curl is du/dy - dv/dx because row numbers grow southwards.
The perturbation streamfunctions vanish just outside the satellite halo.
Only initialized observations enter the solve. No low centers are passed.
"""

from __future__ import annotations

import math

import numpy as np

from . import pacific_balance as balance
from . import pacific_gradient as gradient
from . import pacific_lift as lift
from . import pacific_spin as spin
from . import pacific_transport as tr

VERSION = "r38-pv-1"
EXTERNAL = 75.0
DT = 0.5


def invert(q: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Recover streamfunctions and velocities for upper then lower layer."""
    if q.ndim != 3 or len(q) != 2 or not math.isfinite(radius) or radius <= 0:
        raise ValueError("Need two potential vorticities and a deformation radius")
    internal = (EXTERNAL**-2 + radius**-2) ** -0.5
    mean = spin.invert((q[0] + q[1]) * 0.5, EXTERNAL)
    shear = spin.invert((q[0] - q[1]) * 0.5, internal)
    psi = np.stack([mean + shear, mean - shear])
    y, x = np.gradient(psi, axis=(-2, -1))
    return psi, np.stack([y, -x], axis=1)


def initial(winds: np.ndarray, radius: float) -> np.ndarray:
    """Analyze the two velocity innovations as screened PV anomalies."""
    if winds.ndim != 4 or winds.shape[:2] != (2, 2) or radius <= 0:
        raise ValueError("Two full wind vectors required")
    curl = np.stack([spin.curl(u) for u in winds])
    diff = spin.invert(curl[0] - curl[1], EXTERNAL)
    stretch = diff * (0.5 / radius**2)
    return np.stack([curl[0] - stretch, curl[1] + stretch])


def gradients(env: np.ndarray, f: np.ndarray, radius: float) -> np.ndarray:
    """Gradient of environmental PV, including shear and planetary rotation.

    The upper layer has +F(psi_lower - psi_upper). Differentiate using
    dpsi/dx = -v and dpsi/dy = u. The two stretching gradients cancel
    in their depth-weighted sum. No constant of integration is needed.
    """
    if env.shape != (2, 2, *f.shape) or radius <= 0:
        raise ValueError("Invalid two-layer environment")
    zeta = np.stack([spin.curl(u) + f for u in env])
    y, x = np.gradient(zeta, axis=(-2, -1))
    u, v = env[0] - env[1]
    thermal = np.stack([v, -u]) * (0.5 / radius**2)
    return np.stack([x, y], 1) + np.stack([thermal, -thermal])


def advance(
    q: np.ndarray,
    env: np.ndarray,
    correction: np.ndarray,
    f: np.ndarray,
    radius: float,
    weight: np.ndarray,
) -> np.ndarray:
    """Integrate Dq'/Dt = -u' dot grad(Q) with a midstep departure point."""
    if q.shape != (2, tr.HEIGHT, tr.WIDTH) or correction.shape != env.shape:
        raise ValueError("Mismatched PV fields")
    col, row = tr.grid()[:2]
    gradient_q = gradients(env, f, radius)
    source = -(correction * gradient_q).sum(1)
    out = np.empty_like(q)
    for k in range(2):
        flow = env[k] + correction[k]
        dx, dy = spin.back(flow * DT, 2)
        old = tr.sample(q[k], col + dx, row + dy, edge=False)
        rhs = tr.sample(source[k], col + 0.5 * dx, row + 0.5 * dy, edge=False)
        # The lower layer is more strongly damped by surface friction.
        out[k] = balance.diffuse((old + DT * rhs).clip(-1.1, 1.1), 0.07)
        out[k] *= weight * math.exp(-DT / (20.0 if k == 0 else 12.0))
    if not np.isfinite(out).all():
        raise ValueError("Unstable Pacific PV solution")
    return out


def lift_rate(
    before: np.ndarray,
    after: np.ndarray,
    environment: np.ndarray,
    correction: np.ndarray,
    f: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Upward pressure transport (hPa/h) from thickness evolution.

    The perturbation thermodynamic tendency is the material derivative
    of upper-minus-lower streamfunction, including anomaly advection of
    background thickness. Positive thickness tendency requires descent
    in the adiabatic approximation. Use a representative 350 hPa layer.
    """
    old = before[0] - before[1]
    new = after[0] - after[1]
    env = environment.mean(0)
    dv = correction.mean(0)
    dx, dy = spin.back((env + dv) * DT, 2)
    x, y = tr.grid()[:2]
    du, dv_south = environment[0] - environment[1]
    advection = -dv[0] * dv_south + dv[1] * du
    material = (new - tr.sample(old, x + dx, y + dy)) / DT + advection
    return -tr.smooth(material, 2.0) * (350.0 / (2 * radius**2 * f))


class Coupled(spin.Circulation):
    """Forecast an upper cloud layer and a moist lower layer separately."""

    def __init__(self, state: np.ndarray, goes: dict, issue: int) -> None:
        super().__init__(state, goes, issue)
        # Two equal layers separated by about 4 km, with a reference
        # buoyancy frequency of .01 s^-1. Use a single internal radius
        # for the limited-area inversion, local f for transport.
        self.radius = (
            0.01 * 4000 * spin.HOUR / (math.sqrt(2) * float(self.f.mean()) * spin.DX)
        )
        self.ascent = np.zeros((19, tr.HEIGHT, tr.WIDTH), dtype="f")
        self.lower = np.zeros((19, 2, tr.HEIGHT, tr.WIDTH), dtype="f")
        self.increment = np.zeros_like(self.lower)

    def environment(self) -> np.ndarray:
        hi, lo = [], []
        for z in self.state:
            _, winds = lift.project(z)
            hi.append(spin.filter_wind((winds[:, 3] + winds[:, 4]) * 0.5, 4.0))
            lo.append(
                spin.filter_wind(
                    (winds[:, 1] + 2 * winds[:, 2] + winds[:, 3]) * 0.25, 3.5
                )
            )
        # Preserve the analyzed translation and add only the bounded
        # rotational increment consistent with the marine pressure field.
        lower = gradient.correct(self.state, np.stack(lo))
        return np.stack([np.stack(hi), lower], 1).astype("f", copy=False)

    def integrate(self) -> tuple[np.ndarray, np.ndarray]:
        bg = self.environment()
        start = bg[0]
        delta = tr.bounded(self.obs - start[0], 10.0).astype("f")
        broad = spin.filter_wind(delta * self.conf, 19.0) / tr.smooth(
            self.conf, 19.0
        ).clip(0.25)
        broad = tr.bounded(broad, 8.0) * self.weight
        detail = spin.filter_wind(tr.bounded(delta - broad, 8.0) * self.conf, 2.0)
        # An upper-level motion observation alone supplies no direct
        # low-level wind anomaly. Let the PV coupling induce it.
        q = initial(np.stack([detail, np.zeros_like(detail)]), self.radius)
        psi, du = invert(q, self.radius)
        expansion = spin.divergence(detail)
        du[0] += spin.potential(expansion, 20.0)
        winds = [start[0] + broad + du[0]]
        extra = [spin.curl(du[0])]
        self.lower[0] = start[1] + du[1]
        self.increment[0] = du[1]
        for h in range(1, 19):
            for k in (0, 1):
                t = (k + 0.5) * DT
                env = bg[h - 1] + t * (bg[h] - bg[h - 1])
                dx, dy = spin.back(env[0] * DT, 2)
                next_broad = tr.sample(broad, self.x + dx, self.y + dy)
                next_broad *= math.exp(-DT / 18) * self.weight
                env[0] += 0.5 * (broad + next_broad)
                broad = next_broad
                q = advance(q, env, du, self.f, self.radius, self.weight)
                new, velocity = invert(q, self.radius)
                velocity[0] = tr.bounded(velocity[0], 9.0)
                velocity[1] = tr.bounded(velocity[1], 6.0)
                self.ascent[h] += DT * lift_rate(
                    psi, new, env, 0.5 * (du + velocity), self.f, self.radius
                )
                psi = new
                dx, dy = spin.back((env[0] + du[0]) * DT, 2)
                expansion = balance.diffuse(
                    tr.sample(expansion, self.x + dx, self.y + dy), 0.10
                )
                expansion *= math.exp(-DT / 2.5) * self.weight
                du = velocity
                du[0] += spin.potential(expansion, 20.0)
            self.lower[h] = bg[h, 1] + du[1]
            self.increment[h] = du[1]
            winds.append(bg[h, 0] + broad + du[0])
            extra.append(spin.curl(du[0]))
        return np.stack(winds).astype("f"), np.stack(extra).astype("f")
