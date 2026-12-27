"""Bounded alternatives for combining tracked and sharpened dBZ at F04–12.

Only use the current forecast hour. There is no persistence of a launch or
previous echo image. Both clear inputs stay clear. A blended value never
exceeds its two sources, including when only one has an echo.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from pipeline.plains.refl_gen import CLEAR_DBZ, MAX_DBZ, MIN_DBZ


def ease(x: np.ndarray) -> np.ndarray:
    a = np.clip(x, 0.0, 1.0)
    return a * a * (3.0 - 2.0 * a)


@dataclass(frozen=True)
class Blend:
    first: float
    last: float
    power: float = 1.0
    raw: float = 0.0
    core: float = 0.0
    forecast: float = 0.0
    limit: float = 0.0

    def __post_init__(self) -> None:
        if (
            not all(
                0.0 <= x <= 1.0
                for x in (
                    self.first,
                    self.last,
                    self.raw,
                    self.core,
                    self.forecast,
                    self.limit,
                )
            )
            or not 1.0 <= self.power <= 4.0
        ):
            raise ValueError("Invalid short lead combination")

    def predict(
        self,
        h: int,
        tracked: np.ndarray,
        prior: np.ndarray,
        generated: np.ndarray,
        pop: np.ndarray,
        rate: np.ndarray,
    ) -> np.ndarray:
        if not 4 <= h <= 12 or any(
            v.shape != tracked.shape for v in (prior, generated, pop, rate)
        ):
            raise ValueError("Mismatched radar hour or grid")
        a = np.clip(prior, 0.0, MAX_DBZ)
        if self.raw:
            a += self.raw * (np.clip(tracked, 0.0, MAX_DBZ) - a)
        b = np.clip(generated, 0.0, MAX_DBZ)
        # Shift more weight toward the evolving environment after F07.
        weight = self.first + (self.last - self.first) * float(ease((h - 4.0) / 7.0))
        if self.forecast or self.limit:
            support = np.maximum(
                ease((pop - 0.10) / 0.30), ease((rate - 0.002) / 0.023)
            )
            # A new cell gets more weight if the same forecast has water.
            new = ease((b - a) / 16.0)
            weight = weight + self.forecast * (1 - weight) * new * support
            weight = weight * (1.0 - self.limit * (1.0 - support) * new)
        if self.power == 1:
            z = a + weight * (b - a)
        else:
            z = ((1.0 - weight) * a**self.power + weight * b**self.power) ** (
                1.0 / self.power
            )
        if self.core:
            # At strong reflectivities, combine linear reflectivity factors
            # in proportion to the strength of the two forecasts.
            fraction = self.core * ease((np.maximum(a, b) - 23.0) / 13.0)
            use = fraction > 0
            w = weight if np.isscalar(weight) else weight[use]
            linear = (1.0 - w) * 10.0 ** (a[use] / 10.0) + w * 10.0 ** (b[use] / 10.0)
            z[use] += fraction[use] * (10.0 * np.log10(linear) - z[use])
        z = np.round(np.minimum(np.maximum(a, b), z), 2)
        return np.where(z >= MIN_DBZ, z, CLEAR_DBZ).astype("f")


def candidates() -> dict[str, Blend]:
    gradual = Blend(0.15, 0.62, 1.6)
    weather = replace(gradual, forecast=0.47, limit=0.34)
    protected = replace(weather, core=0.58)
    return {
        "linear": Blend(0.2, 0.65),
        "gradual": gradual,
        "cores": replace(gradual, core=0.58),
        "squared": replace(gradual, power=2.0),
        "weather": weather,
        "protected": protected,
        "tracked_core": replace(protected, first=0.10, last=0.44),
        "late": replace(protected, first=0.10, last=0.84),
        "detail": replace(protected, raw=0.46),
        "half": Blend(0.5, 0.5, 1.3, core=0.36),
        "cautious": Blend(0.12, 0.6, 1.22, 0.0, 0.38, 0.2, 0.6),
        "fixed_core": Blend(0.25, 0.25, 2.0, 0.0, 0.8),
    }


@dataclass(frozen=True)
class Retain:
    """Trust coincident detail and selectively restore weakening tracked rain.

    The original composite supplies strong echoes. A smooth taper prevents
    any change to their peak or the addition of new strong cells. Work on
    the published blend so the method can be tested on private samples
    without trying to invert a clipped or rounded neural network output.
    """

    first: float
    last: float
    texture: float
    growth: float
    power: float
    start: int = 5
    end: int = 10
    dry: float = 0.0
    wet: float = 0.0
    wash: float = 0.0

    def __post_init__(self) -> None:
        if (
            not all(
                0.0 <= x <= 1.0
                for x in (
                    self.first,
                    self.last,
                    self.texture,
                    self.growth,
                    self.wet,
                    self.dry,
                    self.wash,
                )
            )
            or not 1 <= self.power <= 4
            or not 4 <= self.start < self.end <= 12
        ):
            raise ValueError("Expected bounded weights and ordered leads")

    def predict(
        self,
        h: int,
        tracked: np.ndarray,
        prior: np.ndarray,
        legacy: np.ndarray,
        pop: np.ndarray,
        rate: np.ndarray,
    ) -> np.ndarray:
        if not 4 <= h <= 12 or any(
            v.shape != tracked.shape for v in (prior, legacy, pop, rate)
        ):
            raise ValueError("Unaligned fields")
        b = np.clip(legacy, 0.0, MAX_DBZ)
        a = np.clip(prior, 0.0, MAX_DBZ)
        if self.texture:
            raw = np.clip(tracked, 0.0, MAX_DBZ)
            # Keep prior detail, while excluding isolated uncorroborated
            # one-pixel returns rejected by the median filter.
            a += self.texture * ease(a / 10.0) * (raw - a)
        ramp = float(ease((h - self.start) / (self.end - self.start)))
        keep = self.first + (self.last - self.first) * ramp
        # Use more of the original sharpener where it produces a core.
        developing = ease((b - a) / 14.0)
        keep = keep * (1 - self.growth * developing)
        if self.wet or self.dry:
            support = np.maximum(
                ease((pop - 0.075) / 0.26), ease((rate - 0.001) / 0.015)
            )
            keep = keep * (1.0 - self.wet * support * developing)
            keep += self.dry * developing * (1.0 - support) * (1.0 - keep)
        if self.power == 1.0:
            z = b + keep * (a - b)
        else:
            z = ((1.0 - keep) * b**self.power + keep * a**self.power) ** (
                1.0 / self.power
            )
        # Smoothly approach a ceiling under the legacy strong-echo range.
        # A return at or above 34 dBZ remains bit-identical in the output.
        z = np.minimum(z, 22.0 + 11.8 * np.tanh(np.maximum(z - 22.0, 0.0) / 11.8))
        w = ease((b - 21.0) / 13.0)
        z += w * (b - z)
        if self.wash:
            z += self.wash * ease(b / 12.0) * (b - z)
        z = np.where(b >= 34.0, b, np.round(np.minimum(z, np.maximum(a, b)), 2))
        return np.where(z >= MIN_DBZ, z, CLEAR_DBZ).astype("f")


def retention() -> dict[str, Retain]:
    base = Retain(0.78, 0.16, 0.52, 0.15, 1.6)
    modest = replace(base, first=0.58, last=0.10)
    test = replace(base, wet=0.38, dry=0.4)
    return {
        "restore": base,
        "geometry": replace(base, texture=0.0),
        "smooth": replace(base, first=0.68, last=0.18, texture=0.2, power=1.1),
        "modest": modest,
        "delayed": replace(base, first=0.92, end=9, last=0.0),
        "early": replace(base, first=0.83, start=6, end=8, last=0.0),
        "texture": replace(base, wash=0.32),
        "moist": test,
        "crisp": replace(test, wash=0.25, texture=0.7, power=1.15),
        "storm": replace(test, first=0.61, last=0.22, texture=0.65, power=1.4),
        "sparse": replace(test, first=0.65, last=0.26, dry=0.82, power=1.05),
        "persistent": replace(
            base, first=0.89, last=0.34, end=12, growth=0.03, power=2.0
        ),
    }


@dataclass(frozen=True)
class Detail:
    """Adjust the background intensity while retaining local echo structure.

    A short-range tracker can capture a rain band that loses intensity on
    sharpening. Restore some of this signal over an area, leaving more of
    the sharpener's small-scale variations. Never synthesize an echo
    outside both inputs. Never alter the sharpener's strongest cores.
    """

    restore: Retain
    small: float
    radius: int
    fade_from: int = 6
    fade_to: int = 10
    texture: float = 0.0

    def __post_init__(self) -> None:
        if (
            not 0 <= self.small <= 1
            or not 0 <= self.texture <= 1
            or not 4 <= self.fade_from < self.fade_to <= 13
            or not 1 <= self.radius <= 5
        ):
            raise ValueError("Expected bounded detail and fade interval")

    def predict(
        self,
        h: int,
        tracked: np.ndarray,
        prior: np.ndarray,
        legacy: np.ndarray,
        pop: np.ndarray,
        rate: np.ndarray,
    ) -> np.ndarray:
        import cv2

        if not (4 <= h <= 12 and legacy.ndim == 2) or any(
            x.shape != legacy.shape for x in (tracked, prior, pop, rate)
        ):
            raise ValueError("Expected aligned 2D forecasts")
        if h >= self.fade_to:
            return legacy.copy()
        weight = float(ease((self.fade_to - h) / (self.fade_to - self.fade_from)))
        b = np.clip(legacy, 0, MAX_DBZ)
        ref = np.clip(
            self.restore.predict(h, tracked, prior, legacy, pop, rate), 0, MAX_DBZ
        )
        delta = ref - b
        # Keep changes bounded within the original forecast range and
        # avoid applying the low-pass correction to a missing echo.
        size = 2 * self.radius + 1
        smooth = cv2.GaussianBlur(delta, (size, size), 0)
        # Restrict detail retention close to threshold to avoid weak noise
        # where the median filter already marked the tracked echo as absent.
        change = delta + self.small * ease(b / 13.0) * (smooth - delta)
        if self.texture:
            a = np.clip(tracked, 0, MAX_DBZ)
            diff = a - cv2.GaussianBlur(a, (size, size), 0)
            change += self.texture * ease(ref / 17.0) * np.clip(diff, -5, 5)
        z = b + change * weight * (1.0 - ease((b - 24.0) / 10.0))
        top = np.maximum(b, np.maximum(tracked, prior))
        z = np.minimum(top, np.minimum(z, np.maximum(ref, b) + 2.0))
        z = np.where(b >= 34.0, b, np.round(np.minimum(z, 33.8), 2))
        return np.where(z >= MIN_DBZ, z, CLEAR_DBZ).astype("f")


def structures() -> dict[str, Detail]:
    r = retention()
    crisp = r["crisp"]
    moving = replace(crisp, wash=0.06, start=6, end=10, last=0.0)
    wet = Detail(moving, 0.48, 3)
    return {
        "taper": Detail(crisp, 0.0, 2),
        "fine": Detail(crisp, 0.78, 3),
        "compact": replace(wet, small=0.32, radius=2),
        "area": wet,
        "dynamic": replace(wet, small=0.8),
        "fast": replace(wet, fade_to=8),
        "soft": replace(wet, restore=r["restore"]),
        "large": replace(wet, small=0.86, radius=5),
        "tracked_detail": replace(wet, texture=0.45),
        "band": replace(wet, small=0.8, texture=0.36, radius=4),
        "band_slow": replace(
            wet, small=0.8, texture=0.36, radius=4, fade_from=7, fade_to=12
        ),
        "band_plain": replace(
            wet, restore=r["restore"], small=0.8, texture=0.36, radius=4
        ),
    }


@dataclass(frozen=True)
class Fringe(Detail):
    """Use same-hour tracked rain below 20 dBZ as a lower bound.

    Missing low returns are limited by the tracker, the local consensus
    and an optional dry-air penalty from FART's own weather forecast.
    The bound fades to zero at F12 and cannot change 20 dBZ membership.
    """

    amount: float = 0.78
    dry_penalty: float = 0.3
    agreement: float = 0.7
    end_weak: int = 12
    start_weak: int = 9

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 4 <= self.start_weak < self.end_weak <= 12 or not all(
            0 <= x <= 1 for x in (self.amount, self.agreement, self.dry_penalty)
        ):
            raise ValueError("Invalid bound on light echoes")

    def predict(
        self,
        h: int,
        tracked: np.ndarray,
        prior: np.ndarray,
        legacy: np.ndarray,
        pop: np.ndarray,
        rate: np.ndarray,
    ) -> np.ndarray:
        z = super().predict(h, tracked, prior, legacy, pop, rate)
        if h >= self.end_weak:
            return z
        a = np.clip(tracked, 0, MAX_DBZ)
        b = np.clip(prior, 0, MAX_DBZ)
        agree = ease(b / 9.0)
        w = self.amount * float(
            ease((self.end_weak - h) / (self.end_weak - self.start_weak))
        )
        support = np.maximum(ease((pop - 0.02) / 0.18), ease((rate - 0.0002) / 0.004))
        w = w * (1 - self.dry_penalty * (1 - support))
        confidence = 1 - self.agreement * (1 - agree)
        # Bound the return under 18 dBZ, even where the tracker alone
        # expects a strong cell. A raw clear cell gets no extra rain.
        floor = 18 * np.tanh(a / 18) * confidence * w
        return np.where(floor >= MIN_DBZ, np.maximum(z, np.round(floor, 2)), z).astype(
            "f"
        )


def fringes() -> dict[str, Detail]:
    band = structures()["band"]
    f = Fringe(**vars(band))
    return {
        "band": band,
        "light": f,
        "modest": replace(f, amount=0.62),
        "dry": replace(f, dry_penalty=0.7),
        "raw": replace(f, agreement=0.18),
        "median": replace(f, agreement=1.0),
        "unconditional": replace(f, dry_penalty=0),
        "broad": replace(f, amount=0.94, agreement=0.26, dry_penalty=0.14),
        "weak": replace(f, amount=0.86, agreement=0.45, dry_penalty=0.48),
        "limited": replace(f, start_weak=8, end_weak=11),
    }
