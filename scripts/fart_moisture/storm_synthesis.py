"""Development variants for evaporation and advective change in late FART echoes.

Use a projected steering layer and a fractional hour of transport through
the *forecast* moisture gradient. Compare the upstream supply with the
downstream edge. Here both sides of the stencil are at the same valid time.
No future data, radar labels, or prior rendered echoes are required.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import distribution, dry_wake, storm_motion
from scripts.fart_moisture.dry_wake import ease

BASE = ("r27e", "soundings", "P170")


@dataclass
class State:
    support: np.ndarray
    structure: distribution.Structure
    cover: np.ndarray
    air: np.ndarray
    forcing: np.ndarray
    flow: np.ndarray

    @classmethod
    def compute(
        cls,
        support: np.ndarray,
        weather: np.ndarray,
        noise: np.ndarray,
        sharp: np.ndarray,
        cover: np.ndarray,
        air: np.ndarray,
        wind: np.ndarray,
    ) -> State:
        if (
            support.dtype != bool
            or wind.shape != (*support.shape, 2)
            or air.shape != (*support.shape, 4)
            or cover.shape != (*support.shape, 8)
            or not all(np.isfinite(x).all() for x in (wind, air, cover))
        ):
            raise ValueError("Invalid steering inputs")
        s = distribution.Structure.prepare(support, noise, sharp, weather)
        p5, p20 = cover[..., 0], cover[..., 1]
        wetting = (air[..., 1] + 0.5 * air[..., 2] + 0.2 * air[..., 3]).clip(-1.5, 1.5)
        intensity = (
            np.log1p(9.0 * p20)
            + 0.32 * np.log1p(4.0 * p5)
            + 0.26 * np.log1p(8.0 * s.rain)
        )
        moisture = 0.24 * air[..., 0] + 0.1 * wetting
        # Transport only large-scale support for precipitating clouds.
        # Normalize both ends by valid source area. At boundaries lacking
        # either upstream or downstream coverage, decay smoothly to neutral.
        den = cv2.GaussianBlur(support.astype("f"), (0, 0), 2.5)
        stack = np.stack(
            [np.where(support, intensity + moisture, 0.0), support], axis=-1
        )
        smooth = cv2.GaussianBlur(stack, (0, 0), 2.5)
        u = storm_motion.sample(smooth, wind * 0.62)
        d = storm_motion.sample(smooth, -wind * 0.62)
        trust = ease((np.minimum(np.minimum(u[..., 1], d[..., 1]), den) - 0.5) * 2.0)
        signal = trust * (
            u[..., 0] / u[..., 1].clip(0.01) - d[..., 0] / d[..., 1].clip(0.01)
        )
        # A positive value means that the leading edge is feeding from a
        # wetter environment. A negative value is consistent with clearing.
        flow = np.tanh(signal * 2.5)
        return cls(support, s, cover, air, wetting, flow)

    @classmethod
    def from_patch(cls, row: dict) -> State:
        wind = storm_motion.Wind.from_patch(row)
        level = wind.layer("700", 0.83)
        sampler = wind.sampler
        p = row["forecast"][1].astype("f")
        cover = np.concatenate(
            (sampler.interpolate(p), sampler.interpolate(np.roll(p, 4, axis=-1))),
            axis=-1,
        ).clip(0.0, 1.0)
        air = dry_wake.layer(row["columns"].astype("f"), sampler)
        return cls.compute(
            row["support"],
            row["wx"].astype("f"),
            row["noise"].astype("f"),
            row["reference"][2],
            cover,
            air,
            level,
        )


@dataclass(frozen=True)
class Response:
    main: dry_wake.Effect
    drift: float = 0.0
    dry: float = 0.0
    spread: float = 0.0
    confidence: float = 0.0
    cooling: float = 0.0
    trigger: float = 0.0
    pulse: float = 0.0
    organize: float = 0.0

    def __post_init__(self) -> None:
        if any(
            not 0 <= v <= 1.5
            for v in (
                self.drift,
                self.dry,
                self.spread,
                self.confidence,
                self.cooling,
                self.trigger,
                self.pulse,
                self.organize,
            )
        ):
            raise ValueError("Invalid response")

    def predict(self, x: State) -> np.ndarray:
        s = x.structure
        a, b = x.cover[..., 0], x.cover[..., 1]
        guard = ease((b - 0.072) / 0.21)
        # A narrow region of plausible, widespread precipitation is more
        # defensible than speckled moderate echoes throughout the entire
        # uncertain envelope. Vary the texture using the expected area.
        delta = self.drift * x.flow
        if self.dry:
            erosion = ease(
                0.35 - 0.35 * x.forcing - 0.24 * x.air[..., 0] - 0.33 * x.flow
            )
            delta -= self.dry * erosion * (1.0 - 0.7 * guard)
        if self.confidence:
            delta += self.confidence * ((b - 0.18) / 0.15).clip(-1.0, 1.0)
        if self.trigger:
            lift = (
                0.55 * x.air[..., 3] + 0.27 * x.air[..., 2] + 0.18 * x.air[..., 1]
            ).clip(-1.0, 1.0)
            delta += self.trigger * lift
        if self.pulse:
            # Avoid making higher predicted coverage a persistent solid
            # block. Fast-moving mesoscale texture reaches high quantiles
            # even where the surrounding environment evolves slowly.
            perturb = 0.50 * s.small + 0.40 * s.medium + 0.10 * s.broad
            delta += self.pulse * ease((b - 0.055) / 0.145) * (perturb - 0.46)
        if self.organize:
            # Dew point gradients and flow are smooth. Let them modulate
            # the band in preference to a broad static intensity boost.
            pattern = s.medium - 0.35 * s.broad
            delta += (
                self.organize * (0.5 + 0.5 * guard) * (pattern * 0.6 + x.flow * 0.4)
            )
        if self.spread:
            # Let widespread weak echoes have more coherent cores.
            avg = cv2.GaussianBlur(b, (0, 0), 8.0)
            organized = 0.3 * ease((avg - 0.085) / 0.14) + 0.7 * ease(
                (a - 0.15 - 1.0 * b) / 0.22
            )
            w = (self.spread * organized).clip(0.0, 1.0)
            s = replace(s, band=s.band + w * (s.medium - s.band))
        if np.any(delta):
            s = replace(
                s,
                forcing=s.forcing
                + delta.clip(-1.0, 0.85) / max(self.main.texture.forcing, 0.01),
            )
        y = self.main.predict(s, x.cover, x.air)
        if self.cooling:
            # Attenuate returns on a drying back edge with poor support.
            # No 3 km hard mask except the actual model domain and 5 dBZ floor.
            weak = ease((0.29 - b) / 0.24)
            drying = ease(
                0.55 - 0.36 * x.flow - 0.12 * x.air[..., 0] - 0.23 * x.forcing
            )
            isolated = ease((0.46 - a) / 0.32)
            risk = weak * (0.36 + 0.64 * isolated) * drying
            protected = 1.0 - 0.77 * ease((s.sharp - 20.0) / 15.0)
            y = np.maximum(y, 0.0) * (1.0 - self.cooling * risk * protected)
            y = gen.despeckle_output_dbz(
                np.where(x.support & (y >= 5.0), y, gen.CLEAR_DBZ)
            )
        return y


def designs() -> dict[str, Response]:
    v = dry_wake.designs()
    trial = v["candidate"]
    moderate = replace(
        trial.texture, small=0.53, broad=0.13, align=0.52, guidance=0.13, preserve=0.42
    )
    blended = dry_wake.Effect(
        moderate,
        vapor=0.095,
        trend=0.075,
        following=0.075,
        ascent=0.05,
        shield=0.11,
        definite=0.15,
        weight=0.27,
        strict=0.38,
    )
    drift = Response(blended, drift=0.34, spread=0.25, cooling=0.37)
    precise = replace(drift, confidence=0.49, dry=0.21)
    middle = replace(
        trial.texture,
        cutoff=0.15,
        small=0.66,
        broad=0.08,
        align=0.57,
        fringe=2.36,
        weak=1.45,
        preserve=0.3,
        transition=0.43,
        cores=0.55,
        hotspot=1.85,
    )
    wake = Response(
        replace(blended, texture=middle, definite=0.04, weight=0.11),
        drift=0.55,
        confidence=0.32,
        dry=0.065,
        trigger=0.1,
        pulse=0.77,
    )
    return {
        "selected": Response(trial),
        "combined": Response(v["combined"]),
        "flow": Response(trial, drift=0.6),
        "wake": wake,
        "steer": replace(wake, pulse=0.0, confidence=0.13, drift=1.2),
        "fast": replace(wake, pulse=1.4, drift=1.0),
        "pulsed": Response(trial, drift=0.62, pulse=0.96, confidence=0.32),
        "gusty": replace(wake, organize=0.66, pulse=0.3),
        "rotation": replace(
            wake, organize=1.15, pulse=0.1, trigger=0.2, confidence=0.45
        ),
        "shower": replace(
            wake,
            drift=0.62,
            confidence=0.35,
            organize=0.51,
            pulse=1.1,
            main=replace(
                wake.main,
                texture=replace(
                    middle, cutoff=0.134, align=0.45, boost=1.0, small=0.71
                ),
            ),
        ),
        "blended": Response(blended),
        "drift": drift,
        "erosion": replace(drift, drift=0.0, cooling=0.72, dry=0.3),
        "precise": precise,
        "sharp": replace(precise, drift=0.65, dry=0.34, confidence=0.9, trigger=0.12),
        "drizzle": replace(
            precise,
            main=replace(
                blended,
                texture=replace(
                    moderate, cutoff=0.143, slope=5.0, small=0.64, fringe=2.3
                ),
            ),
        ),
        "gust": replace(
            precise,
            main=replace(
                blended,
                texture=replace(
                    moderate,
                    cutoff=0.146,
                    boost=0.96,
                    small=0.57,
                    cores=0.64,
                    hotspot=2.2,
                ),
            ),
            drift=0.53,
            trigger=0.3,
        ),
    }


def predict(row: dict, variants: dict[str, Response]) -> np.ndarray:
    state = State.from_patch(row)
    return np.concatenate(
        [row["reference"], np.stack([v.predict(state) for v in variants.values()])]
    )
