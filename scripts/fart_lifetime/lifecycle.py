"""Give development and clearing distinct roles at equal areal probability.

The previous radar classes are learned conditioning events, never inputs
at issuance. Use growth to position new cells and a separate survival
estimate to modulate erosion of existing r29 returns. No recurrent wet mask.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import inventory, long_fit, physics, predict, render
from scripts.fart_moisture.dry_wake import ease

PHYSICAL = (*long_fit.MODES, "hybrid")


@dataclass
class Hybrid:
    """Use the neural response for formation and the column fit for persistence."""

    column: long_fit.Storm
    storm: long_fit.Storm

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        active, _ = self.storm(x)
        continuing, _ = self.column(x)
        # Heads 4 and 7 assume an existing echo at 20 dBZ. Never look at
        # the observed condition when generating an issued forecast.
        out = active.clone()
        out[:, 4] = continuing[:, 4]
        out[:, 7] = continuing[:, 7]
        return out, None


def hybrid_state(frame: render.Frame, p: np.ndarray) -> State:
    """Compare like coverage using rounded 2025 forecast averages."""
    if p.shape != (*frame.height.shape, 8) or not np.isfinite(p).all():
        raise ValueError("Missing conditional weather")
    area = frame.intensity

    def expected(knots: tuple[float, ...]) -> np.ndarray:
        return np.interp(
            area,
            (0.016, 0.057, 0.098, 0.137, 0.178, 0.217, 0.257, 0.298, 0.351, 0.46),
            knots,
        ).astype("f")

    birth = 0.55 * p[..., 2] + 0.45 * p[..., 5]
    deepen = 0.55 * p[..., 3] + 0.45 * p[..., 6]
    persist = 0.28 * p[..., 4] + 0.72 * p[..., 7]
    new = np.tanh(
        (
            birth
            - expected(
                (0.008, 0.015, 0.022, 0.029, 0.038, 0.041, 0.044, 0.051, 0.058, 0.072)
            )
        )
        / 0.017
    )
    weak = np.tanh(
        (
            deepen
            - expected(
                (0.054, 0.092, 0.123, 0.153, 0.178, 0.193, 0.216, 0.230, 0.241, 0.333)
            )
        )
        / 0.066
    )
    duration = np.tanh(
        (
            persist
            - expected(
                (0.384, 0.466, 0.519, 0.562, 0.595, 0.619, 0.643, 0.668, 0.700, 0.714)
            )
        )
        / 0.08
    )
    alpha = 0.16 + 0.36 * ease((frame.height - 3.0) / 14.0)
    return State(frame, new + alpha * (weak - new), duration)


def growth(chances: np.ndarray, area: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Compare clear and weak-echo hazards to smooth 2025 forecast means.

    This removes most of the common dependence on areal rain probability.
    A 3 km peak can have strong evidence of intensification with the same
    predicted mean area as a place where only existing rain is likely.
    """
    if chances.shape != (*area.shape, 8) or height.shape != area.shape:
        raise ValueError("Misaligned development grid")
    origin = 0.55 * chances[..., 2] + 0.45 * chances[..., 5]
    stronger = 0.55 * chances[..., 3] + 0.45 * chances[..., 6]
    # Centers for equally wet forecasts use a bounded local approximation.
    # The experiments in evidence.py favor formation over intensification.
    normal = np.interp(
        area,
        (0, 0.09, 0.17, 0.23, 0.35, 0.60),
        (0.003, 0.021, 0.038, 0.040, 0.047, 0.047),
    ).astype("f")
    middle = np.interp(
        area,
        (0, 0.09, 0.17, 0.23, 0.35, 0.60),
        (0.025, 0.116, 0.173, 0.201, 0.224, 0.26),
    ).astype("f")
    fresh = np.tanh((origin - normal) / 0.017)
    weak = np.tanh((stronger - middle) / 0.066)
    blend = 0.16 + 0.36 * ease((height - 3.0) / 14.0)
    return fresh + blend * (weak - fresh)


@dataclass
class State:
    frame: render.Frame
    initiation: np.ndarray
    duration: np.ndarray

    @property
    def base(self) -> np.ndarray:
        return self.frame.base


def survival(chances: np.ndarray) -> np.ndarray:
    """A bounded signal relative to a storm with similar expected coverage.

    Weight moving cells more heavily. The compact model's continuation
    estimates are not used because their independent signal was weak.
    """
    still, moving = chances[..., 4], chances[..., 7]
    relative = 0.28 * still + 0.72 * moving
    tendency = 0.48 + 0.16 * np.tanh((chances[..., 1] - 0.06) / 0.12)
    return np.tanh((relative - tendency) / 0.115)


@dataclass(frozen=True)
class Rule:
    base: render.Rule
    new: float
    keep: float
    competition: float = 0.0
    weak: float = 0.0
    vicinity: float = 0.0
    turnover: float = 0.0
    restraint: float = 0.0
    organization: float = 0.0
    shelter: float = 0.0
    occupied: float = 0.0

    def __post_init__(self) -> None:
        if not (
            0 <= self.new <= 2.0
            and 0 <= self.keep <= 1.0
            and 0 <= self.competition <= 1.5
            and 0 <= self.weak <= 2.5
            and 0 <= self.vicinity <= 1.5
            and 0 <= self.turnover <= 1.5
            and 0 <= self.restraint <= 1.0
            and 0 <= self.organization <= 0.8
            and 0 <= self.shelter <= 1.0
            and 0 <= self.occupied <= 1.0
        ):
            raise ValueError("Unknown hazard strength")
        if self.base.timing != 0:
            raise ValueError("Do not apply two timing corrections")

    def apply(self, state: State, h: int) -> np.ndarray:
        f = state.frame
        # New development can shift the threshold for initiation by at
        # most 2.2 points per unit, without overruling the regional gate.
        # Confident long-lived storms receive less erosion in the core.
        activate = state.initiation * self.new
        # At comparable predicted area, rapid initiation can reflect fast
        # replacement of old echoes. Use that evidence as a bounded change
        # in erosion, independently of the decision to develop new cells.
        persist = state.duration * self.keep - state.initiation * self.turnover
        continued = f.intensity + 0.048 * persist
        if self.shelter:
            # Low expected area can coexist with persistence of an existing
            # echo. Let strong survival evidence reduce loss even where that
            # area is small. This term cannot create a new seed.
            weight = self.shelter * ease(state.duration)
            continued += weight * np.maximum(0, self.base.support + 0.071 - continued)
        # A forecast 20 dBZ fraction already supplied by r29 must not
        # spawn a second rain area right beside it. Estimate that fraction
        # smoothly and debit only new seeds. Always evaluate the raw r29
        # map, never a previous output or a verifying radar image.
        used = 0.0
        if self.competition:
            cover = cv2.GaussianBlur(ease((f.height - 14.0) / 10.0), (0, 0), 7.0)
            used = self.competition * ease(cover / (0.08 + 0.70 * f.intensity))
        if self.vicinity:
            # Distinguish a break inside a wider rain shield from a new
            # storm. Leave r29's existing moderate cells to the survival
            # model. Count even weak returns here, unlike the area debit.
            shield = cv2.GaussianBlur(ease((f.height - 3.0) / 11.0), (0, 0), 11.0)
            used = used + self.vicinity * ease(shield / (0.18 + f.intensity))
        if self.occupied:
            # An adjacent band can already supply the expected areal rain.
            # Count it over a wider area than the seed spacing. Two box
            # passes give continuous weights across the intervening gap.
            def smooth(a: np.ndarray) -> np.ndarray:
                return cv2.blur(cv2.blur(a, (33, 33)), (33, 33))

            surplus = smooth(ease((f.height - 8.0) / 16.0) - f.intensity)
            used = used + self.occupied * ease(surplus / 0.20)
        texture = f.texture
        if self.organization:
            # Make new seeds follow a common wind-advected pattern across
            # nearby cells. No smoothing of the r29 reflectivity or output.
            # Normalize the two mixtures to the same spread as the input
            # on an unverified national weather grid, without radar targets.
            a = self.organization
            short = cv2.GaussianBlur(texture, (0, 0), 2.2)
            broad = cv2.GaussianBlur(texture, (0, 0), 5.0)
            texture = ((1 - a) * texture + a * (0.55 * short + 0.45 * broad)) / (
                1 - 0.59 * a + 0.1 * a * a
            )
        if self.restraint:
            # Some very tall texture peaks can exceed 20 dBZ even in
            # poorly supported air. Reduce only the excess above one unit
            # as support drops below that required for a mature cell.
            doubt = 1.0 - ease((f.probability - 0.12) / 0.12)
            used = used + self.restraint * doubt * np.maximum(0, texture - 1.0)
        shaped = replace(
            f,
            probability=f.probability + 0.022 * activate,
            intensity=continued,
            occurrence=f.occurrence + 0.13 * activate - self.weak,
            texture=texture + 0.092 * activate - used,
        )
        return self.base.apply(shaped, h)


def options() -> dict[str, Rule]:
    default = render.options()["area"]
    moderate = replace(default, erosion=4.2, support=0.18, height=0.60)
    compact = replace(moderate, ceiling=-0.62, height=0.36, erosion=3.4)
    mild = replace(compact, erosion=2.1, height=0.16)
    # Grouping reduces the number of local peaks. Compare a broader
    # initiation area to relaxing the cap in the more certain air alone.
    organized = replace(mild, ceiling=-0.42, threshold=0.223)
    confident = replace(mild, ceiling=-0.31)
    cell = Rule(compact, 0.65, 0.85, 0.85, 1.40, restraint=0.65)
    return {
        "area": Rule(default, 0.0, 0.0),
        "growth": Rule(default, 1.0, 0.0),
        "column": Rule(default, 1.0, 0.65),
        "limit": Rule(moderate, 0.0, 0.0, 0.85, 1.35),
        "select": Rule(moderate, 0.75, 0.6, 0.85, 1.35),
        "activate": Rule(moderate, 0.75, 0.0, 0.85, 1.35),
        "small": Rule(compact, 0.65, 0.0, 0.85, 1.40),
        "steady": Rule(compact, 0.0, 0.0, 0.85, 1.40),
        "mild": Rule(mild, 0.65, 0.0, 0.85, 1.40),
        "turnover": Rule(compact, 0.65, 0.0, 0.85, 1.40, turnover=1.0),
        "turnoff": Rule(compact, 0.0, 0.0, 0.85, 1.40, turnover=1.0),
        "renew": Rule(mild, 0.65, 0.0, 0.85, 1.40, turnover=1.0),
        "bound": Rule(compact, 0.65, 0.0, 0.85, 1.40, restraint=0.65),
        "gentle": Rule(mild, 0.65, 0.0, 0.85, 1.40, restraint=0.65),
        "weather": Rule(mild, 0.65, 0.85, 0.85, 1.40, restraint=0.65),
        "preserve": Rule(
            replace(mild, erosion=1.55), 0.65, 0.85, 0.85, 1.40, restraint=0.65
        ),
        "cell": cell,
        "shelter": replace(cell, shelter=0.8),
        "occupied": replace(cell, occupied=0.8),
        "paired": replace(cell, shelter=0.8, occupied=0.8),
        "cluster": Rule(mild, 0.65, 0.0, 0.85, 1.40, restraint=0.65, organization=0.5),
        "band": Rule(mild, 0.65, 0.0, 0.85, 1.40, restraint=0.65, organization=0.8),
        "organized": Rule(
            organized, 0.65, 0.0, 0.85, 1.40, restraint=0.65, organization=0.7
        ),
        "confident": Rule(
            confident, 0.65, 0.0, 0.85, 1.40, restraint=0.65, organization=0.7
        ),
        "no_loss": Rule(
            replace(compact, erosion=0.0, height=0.0), 0.65, 0.0, 0.85, 1.40
        ),
        "no_timing": Rule(
            replace(compact, erosion=0.0, height=0.0), 0.0, 0.0, 0.85, 1.40
        ),
        "break": Rule(moderate, 0.65, 0.0, 0.55, 1.35, 0.75),
        "shield": Rule(compact, 0.65, 0.0, 0.55, 1.40, 0.75),
        "plain": Rule(compact, 0.0, 0.0, 0.55, 1.40, 0.75),
    }


@dataclass
class Learner:
    field: predict.Model
    development: bool
    extra: predict.Model | long_fit.Storm | Hybrid | None
    source: str

    @classmethod
    def open(
        cls, folder: Path, source: str, development: bool = False, seal: str = ""
    ) -> Learner:
        field = predict.Model.open(
            folder / "fit/field.npz", inventory.FIELD, development
        )
        if source in long_fit.MODES:
            extra = long_fit.load(folder / "physical/models.npz", seal, source)
        elif source == "hybrid":
            path = folder / "physical/models.npz"
            extra = Hybrid(
                long_fit.load(path, seal, "column"), long_fit.load(path, seal, "storm")
            )
        elif source == "supply" and not seal:
            extra = predict.Model.open(
                folder / "fit/supply.npz", inventory.SUPPLY, development
            )
        elif source == "none" and not seal:
            extra = None
        else:
            raise ValueError("Unknown conditional model")
        return cls(field, development, extra, source)

    @torch.inference_mode()
    def lifetime(self, row: dict) -> np.ndarray:
        if self.extra is None:
            raise ValueError("Missing storm model")
        if isinstance(self.extra, predict.Model):
            return self.extra.patch(row, self.development)
        sample = Interpolation(row["coarse"], row["support"].shape, 4)
        data = physics.patch(row)
        if not np.array_equal(sample.mask, data.mask):
            raise ValueError("Mismatched weather support")
        z, _ = self.extra(torch.from_numpy(data.features[data.mask]))
        out = np.zeros((*data.mask.shape, 8), "f")
        out[data.mask] = z.sigmoid().numpy()
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite storm prediction")
        return predict.expand(out, sample)

    def patch(self, row: dict) -> State:
        p = self.field.patch(row, self.development)
        frame = render.Frame.patch(row, self.field, self.development, p)
        if self.source == "hybrid":
            return hybrid_state(frame, self.lifetime(row))
        initiation = growth(p, frame.intensity, frame.height)
        duration = (
            survival(self.lifetime(row))
            if self.extra is not None
            else np.zeros_like(initiation)
        )
        return State(frame, initiation, duration)
