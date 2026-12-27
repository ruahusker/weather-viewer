"""Hybrid development maps of weak cloud returns and discontinuous rain.

Use a forecast probability for the neighborhood to contain a moderate echo
and its expected wet fraction given that it contains one. For the same
neighborhood probability, a convective plume with a strong tail can have a
smaller footprint and a stronger core than widespread stratiform rain.
No draw or decision uses another forecast hour's simulated reflectivity.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import storm_synthesis
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Rain:
    cut: float = 0.202
    width: float = 0.38
    cover: float = 0.64
    capacity: float = -0.12
    fill: float = 0.42
    pulse: float = 0.32
    turnover: float = 0.50
    band: float = 0.55
    air: float = 0.18
    tail: float = 0.50
    extent: float = 0.34
    shift: float = 0.0
    anchor: int = 0
    edge: bool = False

    def __post_init__(self) -> None:
        if (
            not 0.10 < self.cut < 0.31
            or not 0.16 < self.width < 1.25
            or not -1.0 <= self.capacity <= 1.0
            or self.anchor not in (0, 1)
            or self.edge
            or not all(
                0 <= x <= 1.2
                for x in (
                    self.cover,
                    self.fill,
                    self.pulse,
                    self.turnover,
                    self.band,
                    self.air,
                    self.tail,
                    self.extent,
                    self.shift,
                )
            )
            or self.cover > 1
            or self.band > 1
        ):
            raise ValueError("Invalid rain parameters")

    def predict(
        self,
        w: storm_synthesis.State,
        lead: int,
        reference: np.ndarray,
        previous: np.ndarray,
    ) -> np.ndarray:
        if (
            not 13 <= lead <= 60
            or reference.shape != (3, *w.support.shape)
            or not np.isfinite(reference).all()
        ):
            raise ValueError("Require complete FART reference")
        core = reference[self.anchor]
        p5, p20, p35, _, q5, q20, _, _ = np.moveaxis(w.cover, -1, 0)
        # Disjoint probability heads were learned for area fraction and
        # occurrence. Shrink small denominators towards a neutral mixture.
        conditional = (p20 + 0.014) / np.maximum(q20 + 0.028, p20 + 0.028)
        tail = (p35 + 0.003) / (p20 + 0.018)
        concentrated = ease((tail - 0.16) / 0.24)
        diffuse = ease((conditional - 0.38) / 0.32)
        column = (0.36 * w.forcing + 0.22 * w.air[..., 0] + 0.42 * w.flow).clip(
            -1.3, 1.3
        )
        feed = ease(0.46 + 0.31 * w.flow + 0.27 * w.forcing + 0.20 * w.air[..., 3])
        drying = ease(0.47 - 0.36 * w.flow - 0.34 * w.forcing - 0.21 * w.air[..., 0])
        # Use the same moving field at all intensities. The weak envelope
        # has more large scales than the small unresolvable rain elements.
        s = w.structure
        local = 0.60 * s.forcing + 0.40 * s.anomaly
        structure = 0.45 * s.small + 0.36 * s.medium + 0.19 * s.broad
        structure += self.band * (s.band - structure)
        pulse = s.small - 0.45 * s.medium - 0.55 * s.broad
        texture = structure + self.pulse * pulse + 0.17 * local
        humidity = (
            0.64 * (p5 - 0.340) / 0.077 + 0.36 * (q5 - 0.590) / 0.088 + 0.22 * column
        )
        maximum = 1.42 - self.extent * (0.48 + drying - 0.56 * feed)
        cloud = (
            maximum - np.logaddexp(0.0, maximum - humidity) + structure + 0.15 * local
        )
        k = np.float32(self.shift * np.clip((lead - 36) / 24, -0.75, 1))
        coverage = (p20 - self.cut + k * 0.042) / 0.044
        onset = (q20 - (self.cut * 1.14 + 0.157) + k * 0.063) / 0.058
        signal = (
            self.cover * coverage + (1 - self.cover) * onset
        ) / self.width + self.air * column
        limit = (
            self.capacity
            + self.fill * (diffuse - 0.48)
            - self.tail * (concentrated - 0.33)
            + self.turnover * (feed - drying)
        )
        rain = limit - np.logaddexp(0.0, 2.6 * (limit - signal)) / 2.6 + texture
        # Fade the influence of very remote moderate-echo odds on light dBZ.
        # Keep a rising ramp from 5 to 20 when either field gets stronger.
        ramp = 2.05 * np.tanh(rain / 2.05)
        envelope = np.maximum(ramp + 0.64, cloud)
        weak = 5.0 + 15.0 * envelope / (envelope - ramp)
        strong = 20.0 + 14.9 * np.tanh((0.43 + 0.20 * concentrated) * rain)
        dbz = np.where(rain >= 0, strong, weak)
        # Preserve the chosen 35 dBZ cores. Fade smoothly towards their rim.
        margin = ease((core - 23.5) / 11.5)
        dbz = np.maximum(dbz, core * margin)
        dbz = np.where(core >= 35.0, core, np.minimum(dbz, 34.94))
        raw = np.where(w.support & (dbz >= 5.0), dbz, gen.CLEAR_DBZ)
        out = gen.despeckle_output_dbz(raw)
        return np.where(w.support & (core >= 35.0), core, out).astype("f", copy=False)


def designs() -> dict[str, Rain]:
    base = Rain()
    extra = replace(base, cut=0.185, cover=0.36, capacity=-0.17, turnover=0.28)
    smooth = replace(base, band=0.90, pulse=0.05, turnover=0.32, cover=0.52)
    small = replace(base, cover=0.86, capacity=-0.33, pulse=0.12, width=0.32)
    return {
        "column": base,
        "drier": replace(base, capacity=-0.32, turnover=0.88, air=0.36),
        "burst": extra,
        "convect": replace(
            extra, fill=0.0, tail=0.0, turnover=0.68, shift=0.39, anchor=1
        ),
        "supply": replace(extra, turnover=0.84, pulse=0.0, band=0.79, tail=0.12),
        "tight": small,
        "film": replace(small, cut=0.196, capacity=-0.18, air=0.04, turnover=0.23),
        "layer": smooth,
        "narrow": replace(smooth, cut=0.212, capacity=0.08, shift=0.15),
        "bands": replace(
            smooth, cut=0.190, capacity=-0.27, air=0.42, turnover=0.72, anchor=1
        ),
        "drizzle": replace(
            smooth,
            cut=0.193,
            capacity=-0.13,
            turnover=0.32,
            fill=0.12,
            tail=0.18,
            width=0.73,
            pulse=0.18,
            shift=0.21,
        ),
        "fading": replace(
            small,
            cut=0.19,
            capacity=-0.27,
            tail=0.44,
            turnover=0.46,
            pulse=0.10,
            shift=0.16,
            width=0.64,
        ),
        "wide": replace(
            extra,
            cover=0.56,
            cut=0.194,
            capacity=0.11,
            pulse=0.12,
            width=0.95,
            shift=0.34,
            tail=0.13,
            fill=0.33,
        ),
        "return": replace(
            smooth,
            cut=0.196,
            capacity=-0.35,
            band=0.32,
            pulse=0.55,
            air=0.08,
            width=0.48,
            shift=0.24,
            tail=0.10,
            fill=0.15,
        ),
    }
