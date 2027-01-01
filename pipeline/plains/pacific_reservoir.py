"""Prognostic, native 3 km Pacific cloud-water trial.

Carry a signed saturation surplus near 850 and 700 hPa. Negative values
represent the evaporative cooling required to reach saturation, positive
values suspended water. Units are g/kg after linearized latent heat
adjustment. The two layers advect separately. Falling condensate can
evaporate in the lower one. Buoy-constrained pressure, kinematic lift,
vertical shear and a two-layer PV disturbance evolve during the forecast.

Keep the measured radar and thermal signatures as separate, short-lived
tracers. A cold cloud top does not specify a rain rate, a radar composite
does not measure cloud liquid mass and missing returns are not dry air.
The fields here are for a learned radar operator only. In particular,
diagnosed fallout is neither forecast QPF nor a mask on reflectivity.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from . import pacific_bands as bands
from . import pacific_imagery as geo
from . import pacific_lift as lift
from . import pacific_moisture as moisture
from . import pacific_spin as spin
from . import pacific_transport as tr
from . import thermo

VERSION = "r38-reservoir-1"
FIELDS = (
    "cloud_low",
    "cloud_high",
    "dry_low",
    "dry_high",
    "fallout",
    "evaporated",
    "ascent_low",
    "ascent_high",
    "tracer",
    "radar",
    "formation",
    "distortion",
)
CHANNELS = len(FIELDS)
SHAPE = (geo.HEIGHT, geo.WIDTH)


def saturation(
    t: np.ndarray, q: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return adjusted water excess and change per positive hPa of lift.

    For saturation mixing ratio rs and dry ascent dT/dp=kappa*T/p,
    derivative along the dry adiabat is drs/dp + drs/dT*dT/dp.
    Condensation warms, and evaporation cools. Dividing both terms by
    1 + Lv/cp*drs/dT accounts for this first-order temperature change.
    """
    if (
        t.shape != q.shape
        or q.shape != p.shape
        or np.any(p <= 0)
        or np.any(q < 0)
        or not all(np.isfinite(x).all() for x in (t, q, p))
        or np.any(t <= 0)
    ):
        raise ValueError("Invalid reservoir layer")
    rs = thermo.mixing(t, p)
    latent = thermo.LV - thermo.HEAT_DIFFERENCE * (t - thermo.TRIPLE)
    shape = rs * (1 + rs / thermo.EPSILON)
    dsdt = shape * latent / (thermo.RV * t * t)
    factor = 1000.0 / (1 + moisture.HEAT * dsdt)
    change = factor * (thermo.KAPPA * t * dsdt - shape) / p
    return factor * (q - rs), change


def fallout(w: np.ndarray, *, dt: float = 1.0, residence: float = 1.0) -> tuple:
    """Let water fall between equal-mass layers. Return the exact local budget.

    A newly created drop can evaporate at the bottom or leave the stack.
    There is no duplication of the upper rain in the outgoing flux.
    """
    if (
        w.ndim == 0
        or w.shape[0] != 2
        or not np.isfinite(w).all()
        or not math.isfinite(dt + residence)
        or dt <= 0
        or residence <= 0
    ):
        raise ValueError("Invalid rain reservoir")
    down = w.clip(0) * (-math.expm1(-dt / residence))
    changed = w - down
    evaporated = np.minimum((-changed[0]).clip(0), down[1])
    changed[0] += evaporated
    through = down[0] + (down[1] - evaporated)
    return changed, through, evaporated


def expand(a: np.ndarray) -> np.ndarray:
    """Aligned area centers on the 12 km and 3 km meshes."""
    if a.ndim == 3:
        return np.stack([expand(z) for z in a])
    if a.shape != (tr.HEIGHT, tr.WIDTH):
        raise ValueError("Invalid steering grid")
    return cv2.resize(
        a.astype("f", copy=False), SHAPE[::-1], interpolation=cv2.INTER_LINEAR
    )


def stretch(wind: np.ndarray) -> np.ndarray:
    """Magnitude of deviatoric strain per hour. Solid rotation gives zero."""
    uy, ux = np.gradient(wind[0])
    vy, vx = np.gradient(wind[1])
    return 0.5 * np.hypot(ux - vy, uy + vx)


def scale(path: np.ndarray) -> np.ndarray:
    """Maximum singular value in either direction of a departure map.

    Uniform translation and rigid rotation return one. Where local
    deformation has carried features below grid scale, their phase is
    uncertain. A folded coordinate map has no local resolving power.
    """
    uy, ux = np.gradient(path[0] / tr.STRIDE)
    vy, vx = np.gradient(path[1] / tr.STRIDE)
    ux += 1
    vy += 1
    det = ux * vy - uy * vx
    norm = ux * ux + vy * vy + uy * uy + vx * vx
    top = np.sqrt(0.5 * (norm + np.sqrt((norm * norm - 4 * det * det).clip(0))))
    return np.where(det > 0, top / det.clip(0.01, 1), 100.0).clip(1, 100)


@dataclass
class Environment:
    deficit: np.ndarray
    sensitivity: np.ndarray
    flow: np.ndarray
    pressure: np.ndarray
    wind: np.ndarray
    ascent: np.ndarray
    relaxation: np.ndarray

    @classmethod
    def make(
        cls, z: np.ndarray, rain: np.ndarray, extra: np.ndarray, old: Environment | None
    ) -> Environment:
        col = moisture.Column.sample(z)
        # Preserve the resolved vertical shear around the rain-bearing motion.
        winds = col.wind[:, 2:4].transpose(1, 0, 2, 3)
        shear = winds - winds.mean(0)
        flow = rain[None] + shear
        deficit, sensitivity = saturation(col.t[2:], col.vapor[2:], col.p[2:4])
        dp = np.zeros_like(extra)
        if old is not None:
            x, y = tr.grid()[:2]
            dx, dy = spin.back((old.wind[:, 0] + col.wind[:, 0]) * 0.5)
            dp = col.p[0] - tr.sample(old.pressure, x + dx, y + dy)
        wind = col.wind if old is None else 0.5 * (old.wind + col.wind)
        div = np.gradient(wind[0], axis=2) + np.gradient(wind[1], axis=1)
        w = lift.omega(col.p, dp, np.stack([tr.smooth(d, 1.5) for d in div]))
        # Positive ascent is a pressure decrease. Add only the departure
        # from the background in the two-layer PV perturbation.
        ascent = (-w[1:3] + extra).clip(-65, 65)
        # Increase exchange with the environment where wind deformation
        # and vertical shear remove parcel coherence. No activation threshold.
        mixing = 1 / 6 + stretch(rain) + np.hypot(*(winds[1] - winds[0])) / 24
        relaxation = np.exp(-mixing)
        return cls(deficit, sensitivity, flow, col.p[0], col.wind, ascent, relaxation)


class Reservoir:
    """Issue-locked sequential evolution. No observation access after launch."""

    def __init__(
        self,
        scene: bands.Scene,
        wind: np.ndarray,
        ascent: np.ndarray,
        evidence: np.ndarray,
    ):
        if (
            wind.shape != (19, 2, tr.HEIGHT, tr.WIDTH)
            or ascent.shape != (19, tr.HEIGHT, tr.WIDTH)
            or scene.state.shape != (19, 27, 128, 144)
            or evidence.shape != SHAPE
            or scene.radar.shape != (4, *SHAPE)
            or not all(np.isfinite(a).all() for a in (wind, ascent, evidence))
        ):
            raise ValueError("Invalid reservoir inputs")
        self.scene = scene
        self.wind = wind.astype("f", copy=False)
        self.ascent = ascent
        self.evidence = evidence
        self.y, self.x = np.indices(SHAPE, dtype="f")

    def source(self, wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = expand(spin.back(wind) * tr.STRIDE)
        return self.x + dx, self.y + dy

    def evolve(self) -> Iterator[np.ndarray]:
        old = Environment.make(self.scene.state[0], self.wind[0], self.ascent[0], None)
        s = self.scene
        # Zero initial suspended water is an explicit cold-start limitation.
        # Measured echoes instead enter their own finite-memory channel.
        water = expand(old.deficit)
        tracer = tr.sample(
            self.evidence, *self.source(self.wind[0] * s.current_age), edge=False
        )
        radar = tr.sample(
            s.radar[0] * s.radar[1],
            *self.source(self.wind[0] * s.radar_age),
            edge=False,
        )
        # A cooling rate of a moving cloud top supports upward displacement
        # but cannot uniquely measure low-level omega. Use the dry adiabatic
        # conversion at 500 hPa as a bounded short-lived perturbation.
        cool = -s.thermal[6] * 10
        thermal = cool * 500 / (thermo.KAPPA * (273 + s.thermal[0] * 18).clip(190))
        thermal *= s.thermal[7] * expand(s.trust)
        thermal = tr.sample(
            thermal.clip(-45, 45),
            *self.source(self.wind[0] * s.current_age),
            edge=False,
        )
        for h in range(1, 19):
            env = Environment.make(s.state[h], self.wind[h], self.ascent[h], old)
            flow = 0.5 * (old.flow + env.flow)
            carried = np.stack(
                [
                    tr.sample(w, *self.source(v))
                    for w, v in zip(water, flow, strict=True)
                ]
            )
            center = 0.5 * (self.wind[h] + self.wind[h - 1])
            coords = self.source(center)
            relax = expand(env.relaxation)
            tracer = tr.sample(tracer, *coords, edge=False) * relax
            radar = tr.sample(radar, *coords, edge=False) * relax * math.exp(-1 / 3)
            thermal = tr.sample(thermal, *coords, edge=False)
            # Average an exponentially decaying vertical-velocity anomaly
            # over the coming hour, with a one-hour e-folding time.
            rise = expand(env.ascent) + thermal * (1 - math.exp(-1))
            thermal *= math.exp(-1)
            advected = relax * carried + (1 - relax) * expand(env.deficit)
            lifted = advected + rise * expand(env.sensitivity)
            formation = (lifted.clip(0) - advected.clip(0)).sum(0)
            water, through, evap = fallout(lifted)
            data = np.stack(
                [
                    *np.log1p(water.clip(0) * 10),
                    *np.log1p((-water).clip(0)),
                    np.log1p(through * 10),
                    np.log1p(evap * 10),
                    *(rise / 12),
                    tracer,
                    radar,
                    np.arcsinh(10 * formation),
                    expand(stretch(center)) * 5,
                ]
            )
            if not np.isfinite(data).all():
                raise ValueError("Unstable precipitation estimate")
            yield data
            old = env
