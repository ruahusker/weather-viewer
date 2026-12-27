"""One-hour transport of predicted cloud support and embedded cells.

The donor carries continuous *forecast* fields from the same initialization.
A variable steering height and speed distinguish embedded convection from its
broader rain shield. Use only one prior hour. Rendered reflectivity never
feeds back and the wake of a previous storm has no permanent memory.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from scripts.fart_moisture import (
    storm_labels,
    storm_motion,
    storm_response,
    storm_synthesis,
)
from scripts.fart_moisture.dry_wake import ease


def advected(local: np.ndarray, source: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Mix transported texture without losing contrast at intermediate weights.

    Measure amplitude on the same support for both fields. Where the source
    is missing the operation is an exact identity. No histogram ranking,
    map-wide threshold, or transported precipitation mask is involved.
    """
    if (
        local.ndim != 2
        or local.shape != source.shape
        or local.shape != weight.shape
        or np.any((weight < 0) | (weight > 1))
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Invalid storm memory")
    raw = local + weight * (source - local)
    energy = cv2.boxFilter(np.stack([local * local, raw * raw], axis=-1), -1, (33, 33))
    correction = np.sqrt((energy[..., 0] + 0.04) / (energy[..., 1] + 0.04)).clip(
        0.8, 1.56
    )
    return raw * (1 + ease(weight * 6) * (correction - 1))


@dataclass
class Donor:
    field: np.ndarray

    @classmethod
    def create(cls, w: storm_synthesis.State) -> Donor:
        p = w.cover[..., 1]
        env = w.structure
        readiness = np.log1p(8.0 * p) + 0.17 * w.air[..., 0] + 0.06 * w.forcing
        z = 0.64 * env.small + 0.36 * env.medium
        b = np.stack((w.support, readiness, z, env.band), axis=-1)
        return cls(np.where(w.support[..., None], b, 0.0).astype("f"))


@dataclass
class Flux:
    trust: np.ndarray
    feed: np.ndarray
    pulse: np.ndarray
    organize: np.ndarray
    current: np.ndarray
    shear: np.ndarray

    @classmethod
    def create(
        cls,
        w: storm_synthesis.State,
        source: Donor,
        current: Donor,
        wind: storm_motion.Wind,
    ) -> Flux:
        # Threshold-dependent speeds were examined with paired 2025 radar.
        # Smoothly increase the speed for a large convective fraction.
        b = w.cover[..., 1]
        cores = w.cover[..., 2]
        heavy = ease((cores / (0.025 + b) - 0.04) / 0.31)
        upper = wind.layer("upper")
        low = wind.layer("shallow")
        shear = ease((np.hypot(*(upper - low).transpose(2, 0, 1)) - 4.0) / 18.0)
        displacement = upper * (0.55 + 0.35 * heavy)[..., None]
        # Midpoint backtrace is less sensitive to curved flow around lows.
        den = storm_motion.sample(w.support.astype("f"), displacement * 0.5)
        mid = storm_motion.sample(
            displacement * w.support[..., None], displacement * 0.5
        )
        velocity = np.where(
            (den > 0.98)[..., None], mid / den.clip(0.01)[..., None], displacement
        )
        carried = storm_motion.sample(source.field, velocity)
        trust = ease((carried[..., 0] - 0.70) / 0.30) * w.support
        previous = carried[..., 1:] / carried[..., 0:1].clip(0.01)
        supply = np.tanh(2.2 * (previous[..., 0] - current.field[..., 1]))
        return cls(
            trust,
            supply,
            previous[..., 1],
            previous[..., 2],
            current.field[..., 2],
            shear,
        )


@dataclass(frozen=True)
class Setting:
    rule: storm_response.Adjustment
    motion: float = 0.0
    organize: float = 0.0
    feed: float = 0.0
    variation: float = 0.0
    dry: float = 0.0
    fragment: float = 0.0
    memory: float = 0.0
    survival: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            0.0 <= x <= 1.5
            for x in (
                self.motion,
                self.organize,
                self.feed,
                self.variation,
                self.dry,
                self.fragment,
                self.memory,
                self.survival,
            )
        ):
            raise ValueError("Invalid transport strength")

    def predict(
        self, w: storm_synthesis.State, prob: np.ndarray, f: Flux | None
    ) -> np.ndarray:
        if f is None or not any(
            (
                self.motion,
                self.organize,
                self.feed,
                self.variation,
                self.dry,
                self.fragment,
                self.memory,
                self.survival,
            )
        ):
            return self.rule.predict(w, prob)
        s = w.structure
        p, start, stay = np.moveaxis(prob, -1, 0)
        confidence = ease((p - 0.03) / 0.17)
        survival = ease((stay - 0.24) / 0.42)
        source = f.pulse
        strength = (0.50 + 0.50 * survival) * (1.0 - 0.28 * f.shear)
        moving = f.trust * strength
        displacement = (source - f.current).clip(-2.2, 2.2)
        feed = self.feed * f.feed
        drying = ease((0.1 - start) / 0.075) * ease((-f.feed + 0.08) / 0.62)
        pulse = self.motion * strength * displacement
        growing = self.variation * confidence * (1.0 - survival) * (source - 0.37)
        signal = (feed + pulse + growing - self.dry * drying) * f.trust
        scale = max(self.rule.base.main.texture.forcing, 0.01)
        # Use the already calibrated forcing channel. No probability or dry
        # grid cell is overwritten and there is no fixed patch boundary.
        forcing = s.forcing + signal.clip(-1.2, 1.1) / scale
        organized = s.band + self.organize * moving * (f.organize - s.band)
        if self.memory:
            # Correct the transport of cell-scale anomalies while preserving
            # broad forcing and the original hour-to-hour innovation.
            wgt = (self.memory * moving).clip(0.0, 1.0)
            z = advected(f.current, f.pulse, wgt)
            delta = z - f.current
            organized = advected(organized, f.organize, wgt)
            s = replace(s, small=s.small + delta, medium=s.medium + 0.85 * delta)
        if self.survival:
            # Protect translation into a wetting environment but penalize
            # unsupported cells that remain stationary in strong shear.
            clear = ease((0.55 - stay) / 0.32) * ease((0.18 - start) / 0.13)
            cue = ease((f.feed + 0.5) / 1.0) - clear
            mismatch = np.maximum(0.0, s.organized - 0.35 * f.pulse)
            forcing += (
                self.survival * f.trust * (0.36 * cue - 0.6 * mismatch * clear) / scale
            )
        if self.fragment:
            gap = (f.shear + 1.0 - survival) * 0.5
            organized += self.fragment * f.trust * gap * (s.small - organized)
        new = replace(w, structure=replace(s, band=organized, forcing=forcing))
        return self.rule.predict(new, prob)


def designs() -> dict[str, Setting]:
    rule = storm_response.designs()
    m = rule["move"]
    d = replace(
        rule["detail"], mode="motion", variable=0.76, initiation=0.36, recenter=0.85
    )
    b = replace(m, base=replace(m.base, organize=0.56, pulse=0.26), variable=0.45)
    adv = Setting(b, motion=0.58, organize=0.45, feed=0.14, variation=0.22, dry=0.12)
    gate = Setting(b, feed=0.12, dry=0.18, memory=0.58)
    back = replace(
        d, mode="column", initiation=0.27, limit=0.26, sustain=0.02, variable=0.95
    )
    cellular = replace(
        b, recenter=0.40, initiation=0.15, variable=0.71, sustain=0.08, focus=0.12
    )
    wet = replace(
        b,
        base=replace(b.base, organize=0.38, confidence=0.29, trigger=0.26),
        strength=0.47,
        variable=0.22,
        recenter=0.38,
    )
    return {
        "base": Setting(b),
        "core": Setting(cellular),
        "drying": Setting(back),
        "column": Setting(wet),
        "rain": replace(gate, rule=wet, memory=0.84, survival=0.38, variation=0.21),
        "slow": replace(gate, memory=0.30),
        "mid": gate,
        "sprint": replace(gate, memory=1.10),
        "path": replace(gate, rule=cellular, memory=0.71, variation=0.18),
        "decay": replace(gate, rule=back, memory=0.61, survival=0.37),
        "shear": replace(gate, rule=d, survival=0.45, memory=0.76, variation=0.36),
        "lift": replace(
            gate,
            rule=rule["sector"],
            survival=0.32,
            memory=0.86,
            feed=0.38,
            variation=0.38,
        ),
        "detail": Setting(d),
        "soft": replace(adv, motion=0.25, organize=0.1, feed=0.2),
        "advect": adv,
        "drive": replace(adv, rule=d),
        "rapid": replace(
            adv, motion=1.15, organize=0.83, variation=0.43, fragment=0.43
        ),
        "parcel": replace(
            adv, motion=0.98, feed=0.78, variation=0.52, fragment=0.57, dry=0.34
        ),
        "dry": replace(
            adv,
            rule=replace(d, limit=0.15),
            motion=0.85,
            organize=0.32,
            feed=0.48,
            dry=0.66,
            fragment=0.5,
        ),
        "flow": replace(adv, rule=m, motion=0.62, feed=0.3, variation=0.41),
        "flux": replace(
            adv,
            rule=rule["sector"],
            motion=0.57,
            organize=0.73,
            feed=0.45,
            variation=0.29,
            fragment=0.2,
        ),
        "faded": replace(
            adv, rule=replace(b, mode="column"), variation=0.84, fragment=0.86
        ),
    }


def forecast(
    rows: list[dict],
    models: dict,
    variants: dict,
    selected: storm_synthesis.Response,
    fold: int,
) -> list[np.ndarray]:
    if not rows or not variants or len(rows) > 60:
        raise ValueError("Empty or unsupported chain")
    output = []
    previous = None
    for i, row in enumerate(rows):
        if (
            row["lead"] != rows[0]["lead"] + i
            or row["valid"] != rows[0]["valid"] + i
            or not np.array_equal(row["at"], rows[0]["at"])
            or row["name"] != rows[0]["name"]
        ):
            raise ValueError("Mixed launches or radar footprints")
        w = storm_synthesis.State.from_patch(row)
        wind = storm_motion.Wind.from_patch(row)
        donor = Donor.create(w)
        f = None if previous is None else Flux.create(w, previous, donor, wind)
        x = storm_labels.extract(row)
        modes = {v.rule.mode for v in variants.values()}
        forcing = {
            k: storm_response.channels(x, row["coarse"], wind.sampler, models[k, fold])
            for k in modes
        }
        values = [selected.predict(w)] + [
            v.predict(w, forcing[v.rule.mode], f) for v in variants.values()
        ]
        output.append(np.concatenate([row["reference"], np.stack(values)]))
        previous = donor
    return output
