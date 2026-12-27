"""Separate weak cloud echoes from moderate rain and convective cores.

Use the response of each forecast column and the upstream supply of water.
At low confidence the exceedance field should retreat. Above the rain
threshold a separate conditional calculation controls the areal fraction
occupied by stronger cores. The small features are a realization, not an
assertion that individual storm cells are predictable at F60.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import storm_synthesis
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Cells:
    cover: float = 0.60
    onset: float = 0.196
    occurrence: float = 0.382
    width: float = 0.6
    saturate: float = 0.32
    turnover: float = 0.32
    energy: float = 0.1
    local: float = 0.15
    shift: float = 0.22
    wet: float = 0.35
    band: float = 0.25
    mist: float = 0.45
    shelter: float = 0.45
    anchor: int = 1
    edge: bool = False

    def __post_init__(self) -> None:
        if (
            not all(
                0 <= k <= 1
                for k in (
                    self.cover,
                    self.turnover,
                    self.energy,
                    self.local,
                    self.shift,
                    self.wet,
                    self.band,
                    self.mist,
                    self.shelter,
                )
            )
            or not 0.05 < self.onset < 0.36
            or not 0.1 < self.occurrence < 0.56
            or not 0.05 < self.width <= 1.2
            or not -0.25 <= self.saturate <= 1
            or self.anchor not in (0, 1, 2, 3)
        ):
            raise ValueError("Invalid threshold or concentration")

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
            or previous.shape != w.support.shape
            or not np.isfinite(reference).all()
            or not np.isfinite(previous).all()
        ):
            raise ValueError("Require complete FART controls")
        p5, p20, p35, _, q5, q20, q35, _ = np.moveaxis(w.cover, -1, 0)
        s = w.structure
        k = np.float32(self.shift * np.clip((lead - 36) / 24, -0.75, 1))
        # Given the footprint, concentrate rain into a smaller share of an
        # intermittent system. The tail identifies embedded, stronger rain.
        moist = (0.45 * w.forcing + 0.22 * w.air[..., 0] + 0.33 * w.flow).clip(
            -1.3, 1.3
        )
        tail = ease((p35 + 0.27 * q35 - 0.041) / 0.087)
        supply = ease(0.36 + 0.37 * w.flow + 0.26 * w.forcing + 0.29 * w.air[..., 3])
        outflow = ease(0.51 - 0.39 * w.flow - 0.27 * w.forcing - 0.19 * w.air[..., 0])
        energy = tail - 0.42
        local = 0.55 * s.forcing + 0.45 * s.anomaly
        t = 0.62 * s.small + 0.28 * s.medium + 0.1 * s.broad
        texture = t + self.band * (s.band - t) + self.local * local
        # Fade unsupported areas without holding an earlier rendered image.
        x = (p20 - (self.onset - k * 0.042)) / 0.044
        y = (q20 - (self.occurrence - k * 0.063)) / 0.058
        weather = (
            self.cover * x + (1 - self.cover) * y
        ) / self.width + self.wet * moist
        cap = (
            self.saturate
            + self.turnover * (0.8 * supply - outflow)
            + self.energy * energy
        )
        index = cap - np.logaddexp(0.0, 2.6 * (cap - weather)) / 2.6 + texture
        # A broader weak-echo footprint is plausible even where the chance
        # of measurable surface precipitation is small. Reward local supply
        # and limit the maximum fill in clouds undergoing dry-air intrusion.
        fog = 0.64 * (p5 - 0.340) / 0.077 + 0.36 * (q5 - 0.590) / 0.088 + 0.22 * moist
        peak = 1.62 - self.mist * (0.65 + outflow - 0.47 * supply)
        veil = peak - np.logaddexp(0.0, peak - fog) + texture
        core = previous if self.anchor == 3 else reference[self.anchor]
        rim = ease((core - 5) / 17)
        veil = np.maximum(veil, rim * 1.9 - 1.0)
        if self.edge:
            # Light-only ablation. Smoothly asymptote below 20 dBZ away
            # from an existing moderate echo and keep the old core exactly.
            light = 5 + 13.4 * np.tanh(0.54 * veil)
            dbz = np.maximum(light, core * (self.shelter + (1 - self.shelter) * rim))
            threshold = 20
        else:
            boundary = np.maximum(index + 0.61, veil)
            light = 5 + 15 * boundary / np.maximum(0.001, boundary - index)
            dbz = np.where(index >= 0, 20 + 14.8 * np.tanh(0.52 * index), light)
            dbz = np.maximum(dbz, core * ease((core - 22) / 13))
            threshold = 35
        # Do not allow pack rounding to cross a reserved threshold.
        raw = np.where(core >= threshold, core, np.minimum(dbz, threshold - 0.05))
        clean = gen.despeckle_output_dbz(
            np.where(w.support & (raw >= 5), raw, gen.CLEAR_DBZ)
        )
        return np.where(w.support & (core >= threshold), core, clean).astype(
            "f", copy=False
        )


def designs() -> dict[str, Cells]:
    base = Cells()
    quiet = replace(base, width=0.33, local=0.1, wet=0.15, shift=0.07, turnover=0.18)
    smaller = replace(quiet, onset=0.213, occurrence=0.399, saturate=0.19, anchor=0)
    rim = replace(base, edge=True, anchor=0)
    high = replace(base, energy=0.64, local=0.35, turnover=0.6, band=0.54, anchor=3)
    thin = replace(
        quiet,
        onset=0.201,
        occurrence=0.387,
        saturate=0.055,
        band=0.60,
        energy=0.19,
        mist=0.61,
        local=0.26,
        turnover=0.40,
    )
    line = replace(
        thin,
        onset=0.189,
        occurrence=0.375,
        cover=0.32,
        wet=0.34,
        shift=0.31,
        width=0.52,
        saturate=0.015,
    )
    return {
        "quiet": quiet,
        "tail": replace(quiet, energy=0.66, turnover=0.43, wet=0.34),
        "break": replace(smaller, saturate=0.04, turnover=0.58, energy=0.5, band=0.5),
        "smaller": smaller,
        "interior": replace(base, cover=0.86, turnover=0.46, anchor=0),
        "high": high,
        "broad": replace(
            high, width=0.45, energy=0.11, saturate=0.45, turnover=0.31, local=0.12
        ),
        "light": rim,
        "haze": replace(rim, mist=0.88, shelter=0.24, band=0.49, local=0.34),
        "cloud": replace(rim, mist=0.12, shelter=0.77, band=0.64, local=0.31),
        "thin": thin,
        "line": line,
        "cool": replace(line, saturate=-0.20, anchor=0, turnover=0.55, band=0.28),
        "clear": replace(line, saturate=-0.18, band=0.83, local=0.12, shift=0.0),
        "rain": replace(thin, saturate=0.24, anchor=1, cover=0.9, shift=0.0),
        "ribbons": replace(
            line, saturate=0.18, band=0.89, width=0.42, local=0.25, anchor=3
        ),
        "fringe": replace(rim, shelter=0.57, mist=0.72, band=0.32),
    }
