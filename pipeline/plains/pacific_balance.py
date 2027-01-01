"""Advect vorticity with the full diagnosed velocity for the Pacific trial.

The launch wind contains features at different cloud heights. Persisting a
spatially varying velocity as a passive tracer creates strong convergence
when parcels catch one another. Here only a very broad steering increment
follows the background. Carry curl in the combined flow, damp the divergent
part of the satellite measurement and re-invert at each half-hour. This is
a limited-area, forced barotropic approximation, not a 3D dynamical core.
"""

from __future__ import annotations

import math

import numpy as np

from . import pacific_spin as spin
from . import pacific_transport as tr

VERSION = "r38-balanced-1"


def diffuse(q: np.ndarray, fraction: float) -> np.ndarray:
    """Euler diffusion on a projected 12 km lattice with no-flux edges."""
    if q.ndim != 2 or not 0 <= fraction <= 0.25:
        raise ValueError("Unstable vorticity diffusion")
    padded = np.pad(q, 1, mode="edge")
    return q + fraction * (
        padded[1:-1, :-2]
        + padded[1:-1, 2:]
        + padded[2:, 1:-1]
        + padded[:-2, 1:-1]
        - 4 * q
    )


def adjust(anomaly: np.ndarray, expansion: np.ndarray) -> np.ndarray:
    """Rotational and irrotational departures with screened boundary response."""
    return tr.bounded(
        spin.rotational(anomaly, 55.0) + spin.potential(expansion, 20.0),
        9.0,
    )


class Balanced(spin.Wave):
    """Keep the rotational and spreading terms separate during integration."""

    def integrate(self) -> tuple[np.ndarray, np.ndarray]:
        env, stretch = self.ambient(0)
        confidence = self.conf
        delta = tr.bounded(self.obs - env, 10.0)
        scale = 24.0
        broad = spin.filter_wind(delta * confidence, scale) / tr.smooth(
            confidence, scale
        ).clip(0.25)
        broad = tr.bounded(broad, 8.0) * self.weight
        background = env + broad
        local = spin.filter_wind(tr.bounded(delta - broad, 9.0) * confidence, 2.0)
        velocity = background + local
        zeta = spin.curl(velocity)
        expansion = spin.divergence(local)
        winds = [velocity]
        extra = [spin.curl(local)]
        dt = 0.5
        for h in range(1, 19):
            next_env, next_stretch = self.ambient(h)
            for j in (1, 2):
                # Advance the broad steering correction with the external
                # flow. It cannot pile up by self-advection.
                ambient = env + (j * dt) * (next_env - env)
                carried = spin.back((ambient - 0.25 * (next_env - env)) * dt, 2)
                broad = tr.sample(broad, self.x + carried[0], self.y + carried[1])
                broad *= math.exp(-dt / 18) * self.weight
                prev = background
                background = ambient + broad
                # Total velocity includes the wind induced by the cyclone.
                shift = spin.back((velocity + 0.5 * (background - prev)) * dt, 2)
                x, y = self.x + shift[0], self.y + shift[1]
                abs_spin = tr.sample(zeta + self.f, x, y)
                conv = stretch + (j - 0.5) * dt * (next_stretch - stretch)
                production = 0.5 * (conv + tr.sample(conv, x, y))
                relative = abs_spin * np.exp(dt * production) - self.f
                env_spin = spin.curl(background)
                excess = diffuse((relative - env_spin).clip(-1, 1), 0.08)
                excess *= math.exp(-dt / 18) * self.weight
                zeta = env_spin + excess
                expansion = diffuse(tr.sample(expansion, x, y), 0.10)
                expansion *= math.exp(-dt / 3) * self.weight
                velocity = background + adjust(excess, expansion)
            winds.append(velocity)
            extra.append(excess)
            env, stretch = next_env, next_stretch
        return np.stack(winds), np.stack(extra)
