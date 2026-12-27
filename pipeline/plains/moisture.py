"""Water transport and phase changes driven exclusively by FART forecast columns.

Wind and pressure are prescribed by the driving FART forecast.
Each horizontal cell has five terrain-following mass layers up to 400 hPa.
Horizontal fluxes follow the local projection. The vertical air flux follows
from layer mass continuity. Condensate and fallout are liquid water equivalent.

Build the private library separately with scripts.fart_moisture.build. Nothing
is compiled or loaded by importing this module.
"""

from __future__ import annotations

import ctypes
import hashlib
from dataclasses import astuple, dataclass
from pathlib import Path

import numpy as np

from .kinematics import Geometry

VERSION = 2
LAYERS = 5
FORCING = 48
NAMES = (
    "fall",
    "condensation",
    "rain_evaporation",
    "cloud_evaporation",
    "conversion",
    "cloud",
    "falling",
    "vapor",
    "cloud_fraction",
    "deep_fraction",
    "peak_rate",
    "initial_pw",
    "low_rh",
    "mid_rh",
    "max_rh",
    "buoyancy",
    "barrier",
    "lift",
    "transport",
    "exchange",
    "relaxation",
    "heating",
    "tail_fraction",
    "frozen",
)
ERRORS = (
    "OK",
    "missing surface state",
    "invalid surface pressure",
    "inverted height levels",
    "missing top of column",
    "out of range forcing",
    "non-finite layer",
    "unstable timestep",
    "invalid tracer mass",
    "non-finite diagnostic",
    "unable to allocate transport workspace",
)


@dataclass(frozen=True)
class Options:
    """Numerical controls. A zero timescale disables that relaxation."""

    spread: float = 1.0
    vapor_seconds: float = 7200.0
    thermal_seconds: float = 3600.0
    convection: float = 1.0
    conversion: float = 1.0
    evaporation: float = 1.0
    transport: bool = True
    microphysics: bool = True
    periodic: bool = False
    adiabatic: bool = False

    def array(self) -> np.ndarray:
        values = np.asarray(astuple(self), np.float32)
        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or np.any(values[[0, 3, 4, 5]] > 5)
            or (self.adiabatic and not self.transport)
        ):
            raise ValueError("Invalid moisture parameters")
        return values


@dataclass(frozen=True)
class Budget:
    """Sums of kg/m² over equal-area cells. Signed sources are positive inward."""

    before: float
    after: float
    lateral: float
    top: float
    relaxation: float
    fallout: float
    condensation: float
    evaporation: float
    steps: float
    courant: float
    minimum: float

    @property
    def residual(self) -> float:
        return (
            self.after
            - self.before
            - self.lateral
            - self.top
            - self.relaxation
            + self.fallout
        )

    @property
    def relative(self) -> float:
        scale = self.before + abs(self.lateral) + abs(self.top) + abs(self.relaxation)
        return self.residual / max(1.0e-6, scale)

    def check(self) -> None:
        if (
            not np.isfinite(astuple(self)).all()
            or self.minimum < 0
            or self.courant > 0.751
            or abs(self.relative) > 1e-5
        ):
            raise ArithmeticError(f"Invalid water balance {self}")


@dataclass
class Result:
    state: np.ndarray
    diagnostics: np.ndarray
    budget: Budget

    def __getitem__(self, name: str) -> np.ndarray:
        return self.diagnostics[..., NAMES.index(name)]


def native_columns(ground: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Pack the surface and 925, 850, 700, 500, 400 hPa levels.

    Surface order is ps (hPa), T and Td (°C), u and v (kt), z (m). Mandatory
    levels omit ps. Missing and underground levels are excluded in the kernel.
    """
    shape = ground.shape[:-1]
    if (
        ground.shape != (*shape, 6)
        or upper.shape[:-2] != shape
        or upper.shape[-1] != 5
        or upper.shape[-2] < 5
    ):
        raise ValueError("Invalid dimensions for moisture columns")
    return np.concatenate(
        [ground, upper[..., :5, :].reshape(*shape, 25)], axis=-1, dtype=np.float32
    )


def _check(status: int) -> None:
    if status:
        reason = ERRORS[status] if 0 < status < len(ERRORS) else f"status {status}"
        raise ValueError(f"Invalid moisture calculation, {reason}")


class Kernel:
    """In-process ABI with explicit file identity and array layout checks."""

    def __init__(self, library: Path, digest: str | None = None) -> None:
        path = library.resolve(strict=True)
        if (
            digest is not None
            and hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("Mismatched moisture kernel digest")
        self.lib = lib = ctypes.CDLL(str(path))
        lib.moisture_version.argtypes = []
        lib.moisture_version.restype = ctypes.c_int
        if lib.moisture_version() != VERSION:
            raise ValueError("Incompatible moisture kernel")
        integer, real = ctypes.c_int, ctypes.c_float
        array = np.ctypeslib.ndpointer
        mask = array(np.uint8, ndim=2, flags=("C_CONTIGUOUS", "ALIGNED"))
        read = array(np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
        write = array(np.float32, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
        stats = array(
            np.float64, shape=(11,), flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE")
        )
        lib.moisture_prepare.argtypes = [integer, mask, read, read, real, write]
        lib.moisture_prepare.restype = integer
        lib.moisture_advance.argtypes = [
            integer,
            integer,
            mask,
            read,
            read,
            real,
            read,
            write,
            write,
            stats,
        ]
        lib.moisture_advance.restype = integer


class Domain:
    """Active 2D equal-area grid. Each metric converts m/s to grid cells/s."""

    def __init__(self, kernel: Kernel, geometry: Geometry) -> None:
        self.kernel = kernel
        self.mask = np.ascontiguousarray(geometry.mask, dtype=np.uint8)
        self.shape = self.mask.shape
        if (
            self.mask.ndim != 2
            or min(self.shape) < 3
            or self.mask.size > 4_000_000
            or not self.mask.any()
        ):
            raise ValueError("Invalid moisture grid")
        self.metric = np.stack(
            [
                geometry.col_east,
                geometry.col_north,
                geometry.row_east,
                geometry.row_north,
            ],
            axis=-1,
            dtype=np.float32,
        )
        if self.metric.shape != (*self.shape, 4) or not np.isfinite(self.metric).all():
            raise ValueError("Invalid metric")

    def prepare(self, columns: np.ndarray, hour: int) -> np.ndarray:
        if not 0 <= hour <= 84 or columns.shape != (*self.shape, 31):
            raise ValueError("Unexpected forecast forcing")
        out = np.zeros((*self.shape, FORCING), np.float32)
        _check(
            self.kernel.lib.moisture_prepare(
                self.mask.size,
                self.mask,
                np.ascontiguousarray(columns, dtype=np.float32),
                self.metric,
                hour,
                out,
            )
        )
        return out

    def initial(self, forcing: np.ndarray) -> np.ndarray:
        """Start with the forecast vapor content and no synthetic hydrometeors."""
        if forcing.shape != (*self.shape, FORCING):
            raise ValueError("Unexpected layer geometry")
        state = np.zeros((*self.shape, LAYERS, 4), np.float32)
        state[..., 0] = forcing[..., 3:45:9]
        return state

    def advance(
        self,
        before: np.ndarray,
        after: np.ndarray,
        state: np.ndarray,
        options: Options = Options(),
        seconds: float = 3600.0,
    ) -> Result:
        """Integrate a forecast interval without mutating caller-owned state."""
        if (
            not 1 <= seconds <= 3600
            or before.shape != (*self.shape, FORCING)
            or after.shape != before.shape
        ):
            raise ValueError("Unexpected forcing interval")
        if state.shape != (*self.shape, LAYERS, 4):
            raise ValueError("Unexpected tracer state")
        out = np.empty((*self.shape, len(NAMES)), np.float32)
        water = np.array(state, copy=True, order="C", dtype=np.float32)
        stats = np.empty(11, np.float64)
        _check(
            self.kernel.lib.moisture_advance(
                *self.shape,
                self.mask,
                np.ascontiguousarray(before, dtype=np.float32),
                np.ascontiguousarray(after, dtype=np.float32),
                seconds,
                options.array(),
                water,
                out,
                stats,
            )
        )
        budget = Budget(*stats.tolist())
        budget.check()
        return Result(water, out, budget)

    def integrate(
        self, hours: np.ndarray, columns: np.ndarray, options: Options = Options()
    ) -> Result:
        """Interpolate only prepared above-ground layers between forecast times."""
        if (
            len(hours) < 2
            or not np.issubdtype(hours.dtype, np.integer)
            or (np.diff(hours) < 1).any()
            or len(columns) != len(hours)
        ):
            raise ValueError("Invalid forecast history")
        first = int(hours[0])
        seq = Sequence(self, first, self.prepare(columns[0], first), options)
        for i in range(1, len(hours)):
            end = self.prepare(columns[i], int(hours[i]))
            result = seq.chunk(int(hours[i]), end)
        return result


# Keep the instantaneous response and a three-hour history. This avoids using
# later forecasts to decide if a developing echo exists in the current hour.
HISTORY_NAMES = (
    "fall",
    "condensation",
    "rain_evaporation",
    "cloud",
    "falling",
    "deep_fraction",
    "peak_rate",
    "low_rh",
    "mid_rh",
    "lift",
    "transport",
)
HISTORY_INDEX = tuple(NAMES.index(k) for k in HISTORY_NAMES)


class Sequence:
    """A single-issue causal budget. Advance internal state only on success."""

    def __init__(
        self, domain: Domain, hour: int, first: np.ndarray, options: Options = Options()
    ) -> None:
        self.domain = domain
        self.options = options
        self.hour = hour
        self.last = first
        self.state = domain.initial(first)
        self.history: list[np.ndarray] = []
        self.budgets: list[Budget] = []

    def step(self, hour: int, forcing: np.ndarray) -> Result:
        if hour != self.hour + 1:
            raise ValueError("Nonconsecutive moisture state")
        item = self.domain.advance(self.last, forcing, self.state, self.options)
        self.history.append(item.diagnostics[..., HISTORY_INDEX])
        del self.history[:-3]
        self.budgets.append(item.budget)
        self.hour, self.last, self.state = hour, forcing, item.state
        return item

    def chunk(self, hour: int, forcing: np.ndarray) -> Result:
        if hour <= self.hour or forcing.shape != self.last.shape:
            raise ValueError("Invalid atmospheric knot")
        prev = self.hour
        a = self.last
        for h in range(prev + 1, hour + 1):
            frame = (
                forcing
                if h == hour
                else a + (forcing - a) * np.float32((h - prev) / (hour - prev))
            )
            item = self.step(h, frame)
        return item

    def readout(self, item: Result) -> np.ndarray:
        if self.state is not item.state or not self.history:
            raise ValueError("Mismatched last-hour diagnostics")
        return np.concatenate(
            [item.diagnostics, np.mean(self.history, axis=0)], axis=-1
        )
