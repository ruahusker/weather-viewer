"""Private Pacific perturbation winds with moisture, heating and evaporation.

This is an idealized shallow gravity mode embedded in a prescribed FART
environment. The state follows 3 km cells. During each quarter-hour use
semi-Lagrangian transport, then six 150 s wave and phase-change steps.
Positive velocity components point right and down. A cloud-top temperature
tendency can seed a short-lived ascent innovation. Radar reflectivity never
enters the pressure equation, and the model receives no precipitation
forecast, prescribed low location or artificial perturbations.

A 105 hPa layer above the marine boundary layer represents the active
weather. Local sensitivity includes the linearized latent heat adjustment.
The subcloud layer is a second water reservoir. Its deficit limits the
amount of falling water that can evaporate into a cold outflow. Pressure
responds to release and absorption of latent heat. Open boundaries and
relaxation to the forecast environment are explicit sources and sinks.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import pacific_bands as bands
from . import pacific_moisture as moisture
from . import pacific_reservoir as reservoir
from . import pacific_spin as spin
from . import pacific_transport as tr
from . import thermo

VERSION = "r38-outflow-1"
FIELDS = (
    "u",
    "v",
    "geopotential",
    "cloud",
    "falling",
    "deficit",
    "cooling",
    "rain",
    "evaporated",
    "convergence",
    "latent",
)
CHANNELS = len(FIELDS)
KERNEL = 1
# Motion adjustments for hydrostatic temperature anomalies in the moist
# layer and in the subcloud layer. Units m^2 s^-2 per g kg^-1.
WARM = thermo.RD * math.log(850 / 700) * moisture.HEAT * 0.001
COOL = thermo.RD * math.log(1000 / 925) * moisture.HEAT * 0.001


class Kernel:
    """Load an explicitly built research library. No automatic compiler invocation."""

    def __init__(self, path: Path, *, finite_rate: bool = False) -> None:
        lib = ctypes.CDLL(str(path.resolve(strict=True)))
        lib.outflow_version.restype = ctypes.c_int
        if lib.outflow_version() != KERNEL:
            raise ValueError("Wrong outflow ABI")
        mat = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED")
        )
        write = np.ctypeslib.ndpointer(
            dtype=np.float32, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        self.finite_rate = finite_rate
        self.step = lib.advance_drops if finite_rate else lib.advance_outflow
        self.step.restype = ctypes.c_int
        self.step.argtypes = (
            ctypes.c_int,
            ctypes.c_int,
            write,
            mat,
            write,
            ctypes.c_float,
            ctypes.c_float,
        )

    def advance(
        self,
        state: np.ndarray,
        weather: np.ndarray,
        *,
        warm: float = WARM,
        cool: float = COOL,
    ) -> np.ndarray:
        """Mutate the forecast state by one hour and return hourly change terms."""
        if (
            state.ndim != 3
            or state.shape[0] != 7
            or any(n < 8 or n > 2048 for n in state.shape[1:])
            or weather.shape != (9, *state.shape[1:])
            or state.dtype != np.float32
            or weather.dtype != np.float32
            or not state.flags.c_contiguous
            or not weather.flags.c_contiguous
            or not state.flags.writeable
            or np.may_share_memory(state, weather)
        ):
            raise ValueError("Outflow state and forcing must be separate and aligned")
        if not (
            np.isfinite(state).all()
            and np.isfinite(weather).all()
            and np.all((weather[3] >= 64) & (weather[3] <= 576))
            and np.max(np.abs(weather[2])) < 0.0002
            and np.min(weather[5]) >= 0
            and np.min(weather[7:]) >= 0
            and np.max(weather[8]) <= 1
            and np.min(state[4:6]) >= 0
        ):
            raise ValueError("Nonphysical or unstable outflow inputs")
        report = np.empty((4, *state.shape[1:]), "f")
        code = self.step(*state.shape[1:], state, weather, report, warm, cool)
        if code or not np.isfinite(report).all():
            raise ValueError(f"Outflow integration failed, code {code}")
        return report


def stability(t: np.ndarray) -> np.ndarray:
    """Bounded first-mode c^2 in m²/s² from the 850–700 hPa stratification."""
    if t.shape[0] != 2 or not np.isfinite(t).all() or np.any(t < 150):
        raise ValueError("Expected two temperatures in K")
    thickness = thermo.RD * 0.5 * (t[0] + t[1]) * math.log(850 / 700)
    stable = np.log(t[1] / t[0]) + thermo.KAPPA * math.log(850 / 700)
    return (thickness * stable).clip(64, 576)


def thermal_seed(scene: bands.Scene, wind: np.ndarray) -> np.ndarray:
    """Proxy for pre-launch displacement from observed moving-cloud cooling."""
    temp = (273 + scene.thermal[0] * 18).clip(190)
    cool = -10 * scene.thermal[6]
    strength = scene.thermal[7] * reservoir.expand(scene.trust)
    rise = (cool * 500 / (thermo.KAPPA * temp)).clip(-45, 45) * strength
    dx, dy = reservoir.expand(spin.back(wind * scene.current_age) * tr.STRIDE)
    y, x = np.indices(rise.shape, dtype="f")
    return tr.sample(rise, x + dx, y + dy, edge=False)


def driver(
    previous: reservoir.Environment,
    now: reservoir.Environment,
    z: np.ndarray,
    wind: np.ndarray,
) -> np.ndarray:
    """Coefficients sampled at cell centers from the issued environmental forecast."""
    column = moisture.Column.sample(z)
    sub, _ = reservoir.saturation(column.t[1], column.vapor[1], column.p[1])
    env = 0.5 * (now.deficit.mean(0) + previous.deficit.mean(0))
    sensitive = 0.5 * (now.sensitivity.mean(0) + previous.sensitivity.mean(0))
    move = spin.back(wind * 0.25, 2) * tr.STRIDE
    mix = 1 - np.power(now.relaxation, 1 / 24)
    return reservoir.expand(
        np.stack(
            [
                *move,
                spin.environment()[0] / 3600,
                stability(column.t[2:]),
                now.ascent.mean(0),
                sensitive,
                env,
                (-sub).clip(0),
                mix,
            ]
        )
    )


def output(state: np.ndarray, report: np.ndarray) -> np.ndarray:
    """Bounded encodings for the radar operator. No rate-to-dBZ conversion."""
    u, v, p, w, r, d, ir = state
    rain, evap, conv, latent = report
    return np.stack(
        [
            u / 2,
            v / 2,
            np.arcsinh(p / 20),
            np.arcsinh(w * 4),
            np.log1p(r * 10),
            np.log1p(d),
            ir / 10,
            np.log1p(rain * 10),
            np.log1p(evap * 10),
            np.arcsinh(conv * 5),
            np.arcsinh(latent * 5),
        ]
    )


def forecast(
    kernel: Kernel,
    scene: bands.Scene,
    wind: np.ndarray,
    ascent: np.ndarray,
    *,
    warm: float = WARM,
    cool: float = COOL,
    seed: bool = True,
    loading: np.ndarray | None = None,
) -> Iterator[np.ndarray]:
    """Advance only issued observations and the forecast column through hour 18."""
    if wind.shape != (19, 2, tr.HEIGHT, tr.WIDTH) or ascent.shape != (
        19,
        tr.HEIGHT,
        tr.WIDTH,
    ):
        raise ValueError("Unexpected outflow guidance")
    state = np.zeros((7, *reservoir.SHAPE), "f")
    env = reservoir.Environment
    old = env.make(scene.state[0], wind[0], ascent[0], None)
    state[3] = reservoir.expand(old.deficit.mean(0))
    if seed:
        state[6] = thermal_seed(scene, wind[0])
    for h in range(1, 19):
        z = scene.state[h]
        now = env.make(z, wind[h], ascent[h], old)
        a = driver(old, now, z, 0.5 * (wind[h - 1] + wind[h]))
        if h == 1:
            first = moisture.Column.sample(scene.state[0])
            sub, _ = reservoir.saturation(first.t[1], first.vapor[1], first.p[1])
            state[5] = reservoir.expand((-sub).clip(0))
            if loading is not None:
                if (
                    loading.shape != reservoir.SHAPE
                    or not np.isfinite(loading).all()
                    or loading.min() < 0
                    or loading.max() > 5
                ):
                    raise ValueError("Unphysical liquid loading")
                # Use the actual lower-tropospheric density to convert
                # the bulk proxy to mixing ratio. A steady launch estimate
                # has equal production and removal of falling droplets.
                density = 85000 / (
                    thermo.RD * thermo.virtual(first.t[2], first.vapor[2])
                )
                state[4] = loading / reservoir.expand(density)
                state[3] += state[4] * (1800 / 720)

        report = kernel.advance(state, a, warm=warm, cool=cool)
        yield output(state, report)
        old = now
