"""One-hour transport of predicted cloud support and embedded cells.

The donor carries continuous *forecast* fields from the same initialization.
A variable steering height and speed distinguish embedded convection from its
broader rain shield. Use only one prior hour. Rendered reflectivity never
feeds back and the wake of a previous storm has no permanent memory.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scripts.fart_moisture import (
    storm_labels,
    storm_motion,
    storm_response,
    storm_synthesis,
)
from scripts.fart_moisture.dry_wake import ease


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
    return {
        "base": Setting(b),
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
