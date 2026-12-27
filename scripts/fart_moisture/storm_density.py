"""Turn ranked storm occurrence and expected coverage into a 3 km echo field.

The 15 km posterior for any echo and the expected cell coverage are
different quantities. Use both to concentrate the intermediate returns.
A smooth ceiling leaves room for moving cells and gaps inside the system.
The 5 and 20 dBZ surfaces share a random field and are always nested.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import storm_synthesis
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Density:
    cover: float = 0.42
    onset: float = 0.214
    any20: float = 0.398
    width: float = 1.0
    cap: float = 0.84
    shift: float = 0.3
    wet: float = 0.17
    gradient: float = 0.13
    detail: float = 0.46
    prior: float = 0.12
    base: float = 0.0
    diffuse: float = 0.0
    rain_loss: float = 0.0
    recharge: float = 0.0
    highpass: float = 0.0
    veil: float = 0.0
    anchored: bool = True

    def __post_init__(self) -> None:
        if (
            not 0 <= self.cover <= 1
            or not 0.06 < self.onset < 0.35
            or not 0.2 < self.any20 < 0.55
            or not 0.3 <= self.width <= 3
            or not -0.35 <= self.cap <= 2
            or not 0 <= self.shift <= 1
            or not 0 <= self.detail <= 1
            or not 0 <= self.diffuse <= 1
            or not all(
                0 <= v <= 1
                for v in (
                    self.wet,
                    self.gradient,
                    self.prior,
                    self.base,
                    self.rain_loss,
                    self.recharge,
                    self.highpass,
                    self.veil,
                )
            )
        ):
            raise ValueError("Invalid response bounds")

    def predict(
        self,
        w: storm_synthesis.State,
        lead: int,
        current: np.ndarray,
        prior: np.ndarray,
    ) -> np.ndarray:
        if (
            not 13 <= lead <= 60
            or w.support.shape != current.shape
            or current.shape != prior.shape
            or not np.isfinite(prior + current).all()
        ):
            raise ValueError("A complete FART forecast is required")
        p5, p20, _, _, q5, q20, _, _ = np.moveaxis(w.cover, -1, 0)
        s = w.structure
        # The forecast probability distribution contracts with lead. Use
        # only the forecast hour, never observed case area, in this taper.
        k = np.float32(self.shift * np.clip((lead - 36) / 24.0, -0.75, 1.0))
        x = (p20 - (self.onset - k * 0.042)) / 0.044
        y = (q20 - (self.any20 - k * 0.063)) / 0.056
        signal = (self.cover * x + (1 - self.cover) * y) / self.width
        moist = (0.53 * w.forcing + 0.24 * w.air[..., 0] + 0.23 * w.flow).clip(
            -1.35, 1.35
        )
        # Prefer a narrow moving positive anomaly over filling the entire
        # storm. Apply large-scale changes before saturation.
        signal = signal + self.wet * moist + self.gradient * w.flow
        mean = self.cap - np.logaddexp(0.0, 2.6 * (self.cap - signal)) / 2.6
        if self.rain_loss or self.recharge:
            # Let the moisture tendency act inside a mature storm as well
            # as at its boundary. A saturated posterior does not imply
            # saturation of every parcel in the footprint.
            dry = ease(0.52 - 0.45 * w.flow - 0.26 * w.forcing - 0.18 * w.air[..., 0])
            rise = ease(0.26 + 0.38 * w.flow + 0.30 * w.forcing + 0.36 * w.air[..., 3])
            mean = mean - self.rain_loss * dry + self.recharge * rise
        texture = 0.61 * s.small + 0.30 * s.medium + 0.09 * s.broad
        texture = texture + self.detail * (s.band - texture)
        texture += 0.19 * s.forcing + 0.11 * s.anomaly
        if self.highpass:
            texture += self.highpass * (s.small - 0.45 * s.medium - 0.55 * s.broad)
        # Favor growth on new supply and decay in an advected dry slot.
        jitter = self.diffuse * (0.46 * s.small + 0.54 * s.medium - 0.15)
        component = self.prior * (
            np.clip(prior, 0.0, 30.0) / 15.0 - 0.6
        ) + self.base * (np.clip(current, 0.0, 30.0) / 15.0 - 0.39)
        t20 = mean + texture + jitter + component
        light = (
            0.61 * (p5 - 0.335) / 0.080 + 0.39 * (q5 - 0.585) / 0.092
        ) + 0.14 * moist
        envelope = 1.65 - np.logaddexp(0.0, 1.65 - light)
        if self.veil:
            envelope -= self.veil * ease(
                0.42 - 0.29 * w.flow - 0.24 * w.forcing - 0.13 * w.air[..., 0]
            )
        t5 = np.maximum(t20 + 0.75, envelope + texture + 0.15 * component)
        weak = 5.0 + 15.0 * t5 / np.maximum(0.001, t5 - t20)
        moderate = 20.0 + 14.8 * np.tanh(0.51 * t20)
        body = np.where(t20 >= 0, moderate, weak)
        body = np.where(t5 >= 0, body, gen.CLEAR_DBZ)
        core = current if self.anchored else prior
        # Preserve the chosen 35+ benchmark exactly, also across the
        # transition from a dissipating echo to a neighboring core.
        fall = ease((core - 24.0) / 11.0)
        body = np.maximum(body, np.minimum(34.9, core) * fall)
        out = np.where(core >= 35.0, core, np.minimum(body, 34.94))
        return gen.despeckle_output_dbz(
            np.where(w.support & (out >= 5.0), out, gen.CLEAR_DBZ)
        )


def designs() -> dict[str, Density]:
    mid = Density()
    edge = replace(mid, onset=0.197, any20=0.382, width=0.76, cap=0.60, detail=0.27)
    tight = replace(mid, onset=0.206, any20=0.392, width=0.56, cap=1.3)
    short = replace(edge, onset=0.178, any20=0.352, cap=0.20, prior=0.04, shift=0.18)
    mobile = replace(
        short,
        detail=0.14,
        rain_loss=0.58,
        recharge=0.44,
        cap=0.29,
        highpass=0.11,
        veil=0.60,
    )
    return {
        "core": mid,
        "loose": replace(mid, onset=0.194, any20=0.370),
        "burst": edge,
        "tight": tight,
        "quiet": replace(tight, prior=0.0, wet=0.0, gradient=0.0),
        "organize": replace(tight, cover=0.14, base=0.27, anchored=False),
        "gate": replace(
            edge, cover=0.18, shift=0.13, cap=0.40, diffuse=0.24, anchored=False
        ),
        "frag": replace(
            edge, shift=0.19, cap=0.34, width=0.55, prior=0.01, diffuse=0.05
        ),
        "short": short,
        "sparse": replace(
            short, cap=-0.10, width=0.70, onset=0.169, any20=0.342, highpass=0.06
        ),
        "mobile": mobile,
        "churn": replace(mobile, width=0.94, cap=0.16, rain_loss=0.48, highpass=0.43),
        "parcel": replace(
            mobile, cover=0.22, width=1.0, rain_loss=0.83, recharge=0.60, cap=0.31
        ),
        "flash": replace(
            mobile,
            cover=0.10,
            width=0.83,
            cap=0.14,
            rain_loss=0.26,
            recharge=0.29,
            highpass=0.24,
            anchored=False,
        ),
        "speed": replace(
            mobile,
            shift=0.65,
            detail=0.66,
            cap=0.10,
            rain_loss=0.26,
            recharge=0.37,
            anchored=False,
        ),
        "focus": replace(
            mobile,
            shift=0.0,
            detail=0.27,
            cap=0.28,
            cover=0.10,
            width=0.64,
            base=0.12,
            any20=0.371,
        ),
    }
