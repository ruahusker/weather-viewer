"""Experiments with transient gaps and drying in otherwise solid echo shields.

The covered fraction *conditional on any echo* can be close to one in large
storms. Sampling a nearly solid band makes it stay put even when the air
moving through it is drying out. Limit the fraction used to draw individual
cells. Preserve the underlying probability forecast, the vertical exclusion
mask and the 5 dBZ fringe. No radar from a verifying hour is an input.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scripts.fart_moisture import (
    distribution,
    storm_concentration,
    storm_flux,
    storm_synthesis,
)
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Limited(distribution.Synthesis):
    ceiling: float = 1.0
    opening: float = 0.0
    fade: float = 0.0
    allowance: np.ndarray | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not (
            0.1 <= self.ceiling <= 1.0
            and 0 <= self.opening <= 1
            and 0 <= self.fade <= 1
        ):
            raise ValueError("Invalid coverage limit")

    def target(self, prediction: np.ndarray) -> np.ndarray:
        p = super().target(prediction)
        if self.allowance is None:
            return p
        limit = self.allowance
        if (
            limit.shape != p.shape[:-1]
            or not np.isfinite(limit).all()
            or np.any((limit < 0) | (limit > 1))
        ):
            raise ValueError("Invalid coverage allowance")
        # Smooth harmonic minimum. A shower well below the cap is nearly
        # unchanged. Reduce the strongest tail only to preserve nesting.
        a = p[..., 1]
        p[..., 1] = a * limit / np.maximum(1.0e-7, (a**5 + limit**5) ** 0.2)
        if self.fade:
            p[..., 2:] *= (1 - self.fade * ease((0.82 - limit) / 0.52))[..., None]
        return np.minimum.accumulate(p, axis=-1)


@dataclass(frozen=True)
class Gaps(storm_flux.Setting):
    relax: float = 0.0
    refresh: float = 0.0
    core: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not all(
            0 <= k <= 1.35 for k in (self.relax, self.refresh, self.core)
        ) or not isinstance(self.rule.base.main.texture, Limited):
            raise ValueError("Invalid refresh")

    def predict(
        self, w: storm_synthesis.State, prob: np.ndarray, f: storm_flux.Flux | None
    ) -> np.ndarray:
        adjust = self.rule
        r = adjust.base
        effect = r.main
        t = effect.texture
        _, start, stay = np.moveaxis(prob, -1, 0)
        # Use the direction of the moisture gradient, large-scale moisture
        # change, and local vertical forcing to infer drying on the rear side.
        wake = ease(0.5 - 0.65 * w.flow - 0.26 * w.forcing - 0.13 * w.air[..., 0])
        active = ease((stay - 0.24) / 0.42)
        inc = ease((start - 0.04) / 0.12)
        dry = wake * (1.0 - 0.38 * inc)
        limit = (
            t.ceiling + self.relax * (active - 0.55) - t.opening * (dry - 0.3)
        ).clip(0.22, 1.0)
        structure = w.structure
        if self.refresh:
            weak = 0.68 * structure.small + 0.32 * structure.medium
            shift = self.refresh * (weak - 0.45) * (0.35 + 0.65 * dry)
            structure = replace(
                structure, forcing=structure.forcing + shift / t.forcing
            )
        if self.core:
            # Preserve stronger predicted cores. Subdue uncorroborated
            # moderate model echoes left under the clear edge.
            anchor = structure.sharp
            damp = (
                dry
                * (1 - ease((anchor - 23.0) / 15.0))
                * (1 - ease((w.cover[..., 1] - 0.12) / 0.17))
            )
            structure = replace(
                structure, sharp=anchor * (1.0 - self.core * damp).clip(0.0, 1.0)
            )
        e = replace(effect, texture=replace(t, allowance=limit))
        return replace(adjust, base=replace(r, main=e)).predict(
            replace(w, structure=structure), prob
        )


def designs() -> dict[str, storm_flux.Setting]:
    suite = storm_concentration.designs()

    def make(
        key: str,
        cap: float,
        dry: float,
        relax: float,
        refresh: float,
        core: float,
        boost: float = 1.0,
        fade: float = 0.0,
        lower: float = 0.0,
        energy: float = 1.0,
        drift: float | None = None,
    ) -> Gaps:
        old = suite[key].rule
        b = old.base
        e = b.main
        z = e.texture
        t = Limited(
            **vars(replace(z, boost=z.boost * boost, cutoff=z.cutoff - lower)),
            ceiling=cap,
            opening=dry,
            fade=fade,
        )
        main = replace(e, texture=t)
        rule = replace(
            old,
            base=replace(
                b,
                main=main,
                drift=b.drift if drift is None else drift,
                confidence=b.confidence * energy,
            ),
        )
        return Gaps(rule, relax=relax, refresh=refresh, core=core)

    return {
        "mixed": suite["mixed"],
        "cap": make("mixed", 0.61, 0.0, 0.0, 0.0, 0.0),
        "wake": make("mixed", 0.63, 0.56, 0.15, 0.4, 0.8, 1.1, 0.22),
        "holes": make("cell", 0.56, 0.48, 0.16, 0.55, 0.81, 1.12, 0.12, 0.007),
        "widen": make("cell", 0.54, 0.56, 0.21, 0.4, 0.55, 1.14, 0.25, 0.015, 0.74),
        "ring": make(
            "ribbon", 0.58, 0.4, 0.18, 0.66, 0.91, 1.06, 0.2, 0.008, 0.56, 1.38
        ),
        "compact": make(
            "ribbon", 0.5, 0.57, 0.24, 0.8, 0.82, 1.15, 0.27, 0.005, 0.4, 1.1
        ),
        "ahead": make(
            "guard", 0.51, 0.73, 0.1, 0.76, 0.56, 1.15, 0.16, 0.004, 0.45, 1.48
        ),
        "burst": make(
            "guard", 0.52, 0.42, 0.16, 0.9, 0.58, 1.26, 0.33, 0.012, 0.0, 1.06
        ),
        "relief": make(
            "lean", 0.5, 0.32, 0.26, 0.73, 0.73, 1.09, 0.0, 0.014, 0.42, 1.14
        ),
        "clear": make(
            "mixed", 0.39, 0.52, 0.19, 0.67, 0.85, 1.2, 0.44, 0.008, 0.28, 1.36
        ),
    }
