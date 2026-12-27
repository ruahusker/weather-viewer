"""Private FART late-hour echo calibration at 15 km forcing centers.

The calibrated targets are area fractions covered by echoes and the chance
of any echo in a cell. They are distinct quantities. Only forecast inputs
are used here. The separate radar label path lives in scripts.fart_moisture.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from . import moisture_area
from .moisture import HISTORY_NAMES, NAMES
from .moisture_lift import FEATURES as LIFT_FIELDS
from .moisture_lift import POINT, diagnose
from .observations import instant

THRESHOLDS = (5, 20, 35, 45)
BASE_MODES = ("environment", "column", "transport")
SIMPLE_MODES = ("weather", "soundings")
PROFILE_MODES = ("profiles", "fixed", "moving", "lifting", "isolated", "coupled")
DRY_MODES = ("parcel", "thermal")
AREA_MODES = tuple(f"area_{mode}" for mode in PROFILE_MODES + DRY_MODES)
ADIABATIC = DRY_MODES + tuple(f"area_{mode}" for mode in DRY_MODES)
WITH_HISTORY = SIMPLE_MODES + PROFILE_MODES + DRY_MODES + AREA_MODES
MODES = BASE_MODES + WITH_HISTORY
NO_WATER = SIMPLE_MODES + (
    "environment",
    "profiles",
    "lifting",
    "area_profiles",
    "area_lifting",
)
NO_TRANSPORT = ("column", "fixed", "area_fixed", "isolated", "area_isolated")
CORE_FIELDS = (
    "lead",
    "season_sin",
    "season_cos",
    "utc_sin",
    "utc_cos",
    "pop",
    "sqrt_pop",
    "rate",
    "thunder",
    "echo20",
    "echo35",
    "temp",
    "depression",
    "u",
    "v",
    "rh700",
    "omega700",
    "elevation",
    "pressure",
    "pw",
    "low_rh",
    "mid_rh",
    "max_rh",
    "positive_energy",
    "negative_energy",
    "lift",
    "cloud_tail",
    "low_rh_3h",
    "mid_rh_3h",
    "lift_3h",
)
WATER_FIELDS = (
    "fall",
    "condensation",
    "evaporation",
    "cloud_loss",
    "conversion",
    "cloud",
    "falling",
    "vapor_change",
    "cloud_area",
    "deep",
    "peak",
    "net_transport",
    "exchange",
    "vapor_relaxation",
    "latent_heat",
    "fall_3h",
    "condensation_3h",
    "evaporation_3h",
    "cloud_3h",
    "falling_3h",
    "deep_3h",
    "peak_3h",
    "net_transport_3h",
)
INPUT_NAMES = CORE_FIELDS + WATER_FIELDS
VERSION = 1


def names(mode: str) -> tuple[str, ...]:
    if mode not in MODES:
        raise ValueError("Unknown atmospheric calibration")
    return (
        INPUT_NAMES
        + (LIFT_FIELDS if mode in WITH_HISTORY else ())
        + (moisture_area.FIELDS if mode in AREA_MODES else ())
    )


def restrict(x: np.ndarray, mode: str) -> np.ndarray:
    """Zero the same groups in learning and inference, preserving input width."""
    if x.shape[-1] != len(names(mode)):
        raise ValueError("Incompatible atmospheric feature groups")
    if mode in SIMPLE_MODES:
        # No state, subgrid cloud width, integrated vapor, buoyancy or flux
        # estimate from the new water code. The pressure profile control can
        # use the same raw FART T, Td, wind and three-hour changes.
        x[..., CORE_FIELDS.index("pw") : len(INPUT_NAMES)] = 0.0
        first = len(INPUT_NAMES) + (len(POINT) if mode == "soundings" else 0)
        x[..., first:] = 0.0
        return x
    if mode in NO_WATER:
        x[..., len(CORE_FIELDS) : len(INPUT_NAMES)] = 0.0
        if mode in AREA_MODES:
            x[..., -len(moisture_area.PRECIP_FIELDS) :] = 0.0
    if mode.removeprefix("area_") in ("profiles", "fixed", "moving", "parcel"):
        x[..., len(INPUT_NAMES) + len(POINT) : len(INPUT_NAMES) + len(LIFT_FIELDS)] = (
            0.0
        )
    return x


def inputs(
    weather: np.ndarray,
    state: np.ndarray,
    elevation: np.ndarray,
    pressure: np.ndarray,
    valid: int,
    lead: int,
    mode: str,
    lifting: np.ndarray | None = None,
    nearby: np.ndarray | None = None,
) -> np.ndarray:
    """Fixed-width identical controls. Stationary and moving use the same features."""
    shape = weather.shape[:-1]
    if (
        mode not in MODES
        or weather.shape != (*shape, 14)
        or state.shape != (*shape, len(NAMES) + len(HISTORY_NAMES))
        or elevation.shape != shape
        or pressure.shape != shape
        or not 13 <= lead <= 60
    ):
        raise ValueError("Invalid echo inputs")
    dt = instant(int(valid))
    season = 2 * np.pi * (dt.timetuple().tm_yday - 1) / 365.25
    day = 2 * np.pi * dt.hour / 24.0
    p, r, th, t, td, u, v, _, _, _, rh, omega, p20, p35 = np.moveaxis(weather, -1, 0)
    q = dict(
        zip(
            NAMES + tuple(f"{key}_3h" for key in HISTORY_NAMES),
            np.moveaxis(state, -1, 0),
            strict=True,
        )
    )
    f = np.empty((*shape, len(INPUT_NAMES)), np.float32)
    f[..., :5] = [lead / 60.0, np.sin(season), np.cos(season), np.sin(day), np.cos(day)]
    f[..., 5 : len(CORE_FIELDS)] = np.stack(
        [
            p,
            np.sqrt(p.clip(0, 1)),
            np.log1p(r.clip(0) * 100),
            np.log1p(th.clip(0) * 100),
            np.sqrt(p20.clip(0, 1)),
            np.sqrt(p35.clip(0, 1)),
            (t - 50) / 40,
            (t - td) / 25,
            u / 15,
            v / 15,
            np.nan_to_num(rh, nan=60.0) * 0.01,
            np.arcsinh(np.nan_to_num(omega) * 3.0),
            elevation / 1500,
            (pressure - 900) / 100,
            np.log1p(q["initial_pw"]),
            q["low_rh"],
            q["mid_rh"],
            q["max_rh"],
            np.log1p(q["buoyancy"] * 0.01),
            np.log1p(q["barrier"] * 0.01),
            np.arcsinh(q["lift"] * 3.0),
            q["tail_fraction"],
            q["low_rh_3h"],
            q["mid_rh_3h"],
            np.arcsinh(q["lift_3h"] * 3.0),
        ],
        axis=-1,
    )
    if mode in NO_WATER:
        f[..., len(CORE_FIELDS) :] = 0.0
    else:

        def plus(key: str, factor: float = 20.0) -> np.ndarray:
            return np.log1p(q[key] * factor)

        f[..., len(CORE_FIELDS) :] = np.stack(
            [
                plus("fall"),
                plus("condensation"),
                plus("rain_evaporation", 100.0),
                plus("cloud_evaporation", 100.0),
                plus("conversion"),
                plus("cloud", 10.0),
                plus("falling", 100.0),
                np.arcsinh(q["vapor"] - q["initial_pw"]),
                q["cloud_fraction"],
                q["deep_fraction"],
                plus("peak_rate"),
                np.arcsinh(q["transport"]),
                q["exchange"] * 20.0,
                np.arcsinh(q["relaxation"]),
                q["heating"],
                plus("fall_3h"),
                plus("condensation_3h"),
                plus("rain_evaporation_3h", 100.0),
                plus("cloud_3h", 10.0),
                plus("falling_3h", 100.0),
                q["deep_fraction_3h"],
                plus("peak_rate_3h"),
                np.arcsinh(q["transport_3h"]),
            ],
            axis=-1,
        )
    if mode in WITH_HISTORY:
        if lifting is None or lifting.shape != (*shape, len(LIFT_FIELDS)):
            raise ValueError("Missing profile history")
        if mode in AREA_MODES:
            if nearby is None or nearby.shape != (*shape, len(moisture_area.FIELDS)):
                raise ValueError("Missing neighborhood")
            f = restrict(np.concatenate((f, lifting, nearby), axis=-1), mode)
        else:
            f = restrict(np.concatenate((f, lifting), axis=-1), mode)
    if not np.isfinite(f).all():
        raise ValueError("Non-finite atmospheric predictors")
    return f


@dataclass
class Calibration:
    """A small ensemble of pointwise neural nets, CPU inference on a coarse grid."""

    mode: str
    mean: np.ndarray
    invscale: np.ndarray
    members: list[list[np.ndarray]]

    @classmethod
    def load(cls, path: Path, expected: str | None = None) -> Calibration:
        with np.load(path, allow_pickle=False) as f:
            mode = str(f["mode"])
            if (
                mode not in MODES
                or (expected and mode != expected)
                or int(f["version"]) != VERSION
                or tuple(f["names"]) != names(mode)
                or tuple(f["levels"]) != THRESHOLDS
            ):
                raise ValueError("Unrecognized echo calibration")
            nets = [[f[f"{i}_{j}"] for j in range(6)] for i in range(int(f["count"]))]
            obj = cls(mode, f["mean"], f["invscale"], nets)
        if (
            not nets
            or obj.mean.shape != (len(names(mode)),)
            or obj.invscale.shape != obj.mean.shape
        ):
            raise ValueError("Invalid feature calibration")
        if any(not np.isfinite(a).all() for net in nets for a in net):
            raise ValueError("Invalid calibration weights")
        obj.predict(np.zeros((2, len(names(mode))), np.float32))
        return obj

    def save(self, path: Path) -> None:
        layers = {
            f"{i}_{j}": param
            for i, model in enumerate(self.members)
            for j, param in enumerate(model)
        }
        with path.with_suffix(".part").open("wb") as f:
            np.savez(
                f,
                mode=self.mode,
                mean=self.mean,
                invscale=self.invscale,
                names=names(self.mode),
                levels=THRESHOLDS,
                count=len(self.members),
                version=VERSION,
                **layers,
            )
        path.with_suffix(".part").replace(path)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return nested probabilities per threshold, then nested any-echo probabilities."""
        shape = x.shape[:-1]
        if x.shape[-1] != len(names(self.mode)):
            raise ValueError("Wrong atmospheric predictor count")
        base = ((x.reshape(-1, x.shape[-1]) - self.mean) * self.invscale).clip(-6, 6)
        restrict(base, self.mode)
        response = np.zeros((len(base), 8), np.float32)
        for a, b, c, d, e, f in self.members:
            y = base @ a + b
            y *= expit(y)
            y = y @ c + d
            y *= expit(y)
            response += expit(y @ e + f)
        response /= len(self.members)
        response[:, :4] = np.minimum.accumulate(response[:, :4], axis=1)
        response[:, 4:] = np.maximum(
            response[:, :4], np.minimum.accumulate(response[:, 4:], axis=1)
        )
        if not np.isfinite(response).all():
            raise ArithmeticError("Invalid echo probabilities")
        return response.reshape(*shape, 8)


@dataclass(frozen=True)
class Conditioning:
    """Map expected areal coverage to the SharpNet prior in dBZ.

    The neural net already varies individual pixels. These parameters
    describe the larger-scale forcing supplied before it runs. No scalar
    precipitation forecasts or external radar products are changed.
    """

    center: float = 0.130
    slope: float = 13.0
    cores: float = 5.0
    weight: float = 0.82
    context: float = 0.50
    stratiform: float | None = None
    convective: float = 12.0
    weak: float = 0.0

    def __post_init__(self) -> None:
        if (
            not 0.02 <= self.center <= 0.4
            or not 1 <= self.slope <= 40
            or not -5 <= self.cores <= 30
            or not 0 <= self.weight <= 1
            or not 0 <= self.context <= 1
            or (self.stratiform is not None and not 14.0 <= self.stratiform <= 36.0)
            or not 0 <= self.convective <= 24.0
            or not 0 <= self.weak <= 16.0
        ):
            raise ValueError("Invalid conditioning parameters")

    def change(
        self,
        lead: int,
        base: np.ndarray,
        pop: np.ndarray,
        rate: np.ndarray,
        coverage: np.ndarray,
        thunder: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Softly strengthen, diminish or initiate the environmentally supported prior."""
        if lead <= 12 or lead > 60 or self.weight == 0:
            return base, pop, rate
        if (
            coverage.shape[:-1] != base.shape
            or coverage.shape[-1] < 4
            or rate.shape != base.shape
            or pop.shape != base.shape
            or not np.isfinite(coverage).all()
        ):
            raise ValueError("Invalid moisture forecast")
        p20, p35 = coverage[..., 1], coverage[..., 2]
        # Relative abundance of strong vs ordinary returns differentiates
        # two storms with the same areal coverage. A small offset limits
        # the impact of uncertain ratios in near-clear weather.
        center = self.center
        signal = np.log((p20 + 0.012) / (center + 0.012))
        strength = np.log((p35 + 0.006) / (0.14 * p20 + 0.006))
        value = np.clip(20.0 + self.slope * signal + self.cores * strength, 0.0, 50.0)
        if self.weak:
            # A broad area of weak returns can surround stronger cells.
            # The 5 dBZ head needs corroboration from the 20 dBZ head so
            # common small clutter returns cannot seed an entire region.
            def smooth(y: np.ndarray) -> np.ndarray:
                a = y.clip(0.0, 1.0)
                return a * a * (3.0 - 2.0 * a)

            weak = (
                self.weak
                * smooth((coverage[..., 0] - 0.18) / 0.32)
                * smooth((p20 - 0.03) / 0.08)
            )
            value = np.maximum(value, weak)
        if self.stratiform is not None:
            # A large area over 20 dBZ need not contain intense cores. SharpNet
            # already has a long positive tail around its input. Let the 35
            # and 45 dBZ heads control the upper range of the input instead.
            if (
                thunder is None
                or thunder.shape != base.shape
                or not np.isfinite(thunder).all()
            ):
                raise ValueError("Missing instability guidance")
            p45 = coverage[..., 3]
            convective = (
                p45
                / (p45 + 0.015)
                * np.sqrt(thunder.clip(0, 1) / (thunder.clip(0, 1) + 0.035))
            )
            ceiling = (
                self.stratiform
                + 8.0 * p35 / (p35 + 0.065)
                + self.convective * convective
            )
            value = np.maximum(
                0.0, value - 1.5 * np.logaddexp(0.0, (value - ceiling) / 1.5)
            )
        factor = self.weight * min(1.0, 0.50 + (lead - 13) / 12)
        prior = np.maximum(base, 0.0) * (1.0 - factor) + factor * value
        prior = np.where(prior >= 5.0, prior, -32.0).astype(np.float32)
        context = self.context * factor
        gate = np.clip(0.067 + 0.012 * value, 0.0, 0.75)
        chance = pop * (1.0 - context) + context * gate
        depth = rate * (1.0 - context) + context * gate * np.clip(
            0.036 + 0.055 * strength, 0.01, 0.24
        )
        return prior, chance.astype(np.float32), depth.astype(np.float32)


class Interpolation:
    """Bilinear interpolation on true forcing centers, normalized at coastlines."""

    def __init__(self, mask: np.ndarray, shape: tuple[int, int], offset: int) -> None:
        import cv2

        if mask.ndim != 2 or not mask.any():
            raise ValueError("Missing coarse grid")
        y, x = np.indices(shape, dtype=np.float32)
        self.x = (x - offset) / 5.0
        self.y = (y - offset) / 5.0
        self.mask = mask.astype(bool)
        weights = cv2.remap(
            self.mask.astype(np.float32),
            self.x,
            self.y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        self.den = np.maximum(weights, 1.0e-6)

    def interpolate(self, probs: np.ndarray) -> np.ndarray:
        import cv2

        if probs.shape != (*self.mask.shape, 8):
            raise ValueError("Incompatible coverage grid")
        # Only the areal probabilities enter the prior.
        src = np.where(self.mask[..., None], probs[..., :4], 0.0).astype(np.float32)
        field = cv2.remap(
            src, self.x, self.y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        field /= self.den[..., None]
        return field


class Driver:
    """Advance a common moisture state from the actual national pressure fields.

    At an output hour the same forcing may be scored by the calibrated
    control or treatment. The 3 km analysis remains read-only.
    """

    def __init__(
        self,
        library: Path,
        init: int,
        *,
        digest: str | None = None,
        transport: bool = True,
        adiabatic: bool = False,
    ) -> None:
        from . import extended_grid as grid
        from .kinematics import Geometry
        from .moisture import Domain, Kernel, Options

        self.init = init
        sl = np.s_[2::5, 2::5]
        self.active = grid.mask()[sl]
        self.site = grid.indices()[sl][self.active]
        self.geo = Geometry.from_centers(*(x[sl] for x in grid.grid()), self.active)
        self.domain = Domain(Kernel(library, digest), self.geo)
        self.options = Options(transport=transport, adiabatic=adiabatic)
        self.options.array()
        self.sample = Interpolation(self.active, grid.mask().shape, 2)
        self.sequence = None
        self.evidence = None
        self.last_profiles: list[np.ndarray] = []
        self.lifting = None
        self.nearby = None

    def step(self, hour: int, ground: np.ndarray, upper: np.ndarray) -> None:
        """Start at F01. Release the entire driver at F60."""
        from .moisture import native_columns

        a = self.site
        self.step_centers(hour, native_columns(ground[a], upper[a]))

    def step_centers(self, hour: int, columns: np.ndarray) -> None:
        """Same update with a pre-selected subset of actual pressure anchors."""
        from .moisture import Sequence

        if not 1 <= hour <= 60:
            raise ValueError("Hour outside the moisture integration window")
        if columns.shape != (len(self.site), 31):
            raise ValueError("Invalid forecast profile selection")
        raw = np.zeros((*self.active.shape, 31), np.float32)
        raw[self.active] = columns
        frame = self.domain.prepare(raw, hour)
        if hour == 1:
            if self.sequence is not None:
                raise ValueError("Unexpected second launch")
            self.sequence = Sequence(self.domain, hour, frame, self.options)
            self.last_profiles.append(raw)
            return
        if self.sequence is None:
            raise ValueError("No moisture state")
        result = self.sequence.step(hour, frame)
        self.last_profiles.append(raw)
        del self.last_profiles[:-4]
        self.lifting = None
        self.nearby = None
        if hour > 12:
            self.evidence = self.sequence.readout(result)

    def probability(
        self,
        model: Calibration,
        ground: np.ndarray,
        weather: np.ndarray,
        rate: np.ndarray,
        rh: np.ndarray,
        omega: np.ndarray,
        echo: np.ndarray,
    ) -> np.ndarray:
        j = self.site
        sky = np.zeros((len(j), 14), np.float32)
        sky[:, :3] = np.column_stack((weather[j, 10], rate[j], weather[j, 13]))
        sky[:, 3:7] = weather[j, :4]
        sky[:, 10:12] = np.column_stack((rh[j], omega[j]))
        sky[:, 12:] = echo[j]
        return self.evaluate(model, ground[j], sky)

    def evaluate(
        self, model: Calibration, ground: np.ndarray, sky: np.ndarray
    ) -> np.ndarray:
        """Run exactly the same predictor on national replays and archived columns."""
        if self.evidence is None or self.sequence is None:
            raise ValueError("Cannot condition before F13")
        if (
            model.mode in NO_TRANSPORT
        ) == self.options.transport and model.mode not in NO_WATER:
            raise ValueError("Water mode and calibration disagree")
        if (
            model.mode not in NO_WATER
            and (model.mode in ADIABATIC) != self.options.adiabatic
        ):
            raise ValueError("Thermal calculation and calibration disagree")
        h = self.sequence.hour
        if model.mode in WITH_HISTORY and self.lifting is None:
            self.lifting = diagnose(
                self.geo, self.last_profiles[0], self.last_profiles[-1]
            )[self.active]
        if model.mode in AREA_MODES and self.nearby is None:
            self.nearby = moisture_area.diagnose(
                self.last_profiles[-1], self.domain.metric, self.active, self.evidence
            )[self.active]
        x = inputs(
            sky,
            self.evidence[self.active],
            ground[:, 5],
            ground[:, 0],
            self.init + h,
            h,
            model.mode,
            self.lifting,
            self.nearby,
        )
        grid = np.zeros((*self.active.shape, 8), np.float32)
        grid[self.active] = model.predict(x)
        return grid
