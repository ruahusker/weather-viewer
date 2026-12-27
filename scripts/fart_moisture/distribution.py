"""Observation-trained 3 km echo synthesis from two different probability targets.

The fraction heads estimate expected area covered. The occurrence heads estimate
whether any echo is present in a 15 km square. Their ratio estimates how much area
an event typically occupies if it happens. Only FART forecasts, its own time-
coherent weather noise and static geography are inputs. Radar is never read.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.special import ndtr

from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import Interpolation

LEVELS = (5.0, 20.0, 35.0, 45.0)


def probabilities(
    layer: np.ndarray, mask: np.ndarray, shape: tuple[int, int], offset: int
) -> np.ndarray:
    if (
        layer.shape != (*mask.shape, 8)
        or not np.isfinite(layer).all()
        or layer.min() < 0
        or layer.max() > 1
    ):
        raise ValueError("Malformed coverage forecast")
    if np.any(layer[..., 4:] < layer[..., :4]) or any(
        np.any(np.diff(layer[..., i : i + 4], axis=-1) > 0) for i in (0, 4)
    ):
        raise ValueError("Non-nested occurrence or coverage")
    sampler = Interpolation(mask, shape, offset)
    area = sampler.interpolate(layer)
    any_echo = sampler.interpolate(np.roll(layer, 4, axis=-1))
    return np.concatenate((area, any_echo), axis=-1).clip(0.0, 1.0)


def normalized(field: np.ndarray, length: float) -> np.ndarray:
    """Remove slowly changing amplitude without using a tile-wide mean."""
    z = cv2.GaussianBlur(field, (0, 0), length)
    n = max(33, int(12 * length) | 1)
    var = cv2.boxFilter(z * z, -1, (n, n))
    return z / np.sqrt(np.maximum(var, 0.0004))


def bands(source: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Stretch texture along coherent gradients in the atmospheric fields.

    The minor axis of the local structure tensor is tangent to a front.
    Symmetric sampling makes a reversal of its sign immaterial. In uniform
    weather the tensor vanishes and no orientation is imposed.
    """

    def smooth(x: np.ndarray, s: float) -> np.ndarray:
        return cv2.GaussianBlur(x, (0, 0), s)

    dy, dx = np.gradient(smooth(source, 2.5))
    diag = smooth(dx * dx - dy * dy, 5.0)
    cross = smooth(2 * dx * dy, 5.0)
    coherence = np.hypot(diag, cross) / (smooth(dx * dx + dy * dy, 5.0) + 0.0001)
    angle = 0.5 * np.arctan2(cross, diag)
    height, width = noise.shape
    row, col = np.indices((height, width), dtype="f")
    ux, uy = -np.sin(angle) * coherence, np.cos(angle) * coherence
    out = noise.copy()
    weight = 1.0
    for d, w in ((1.8, 0.87), (3.6, 0.62), (5.4, 0.36)):
        for k in (-d, d):
            out += w * cv2.remap(
                noise,
                col + k * ux,
                row + k * uy,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        weight += 2 * w
    out /= weight
    oriented = out / np.sqrt(np.maximum(cv2.boxFilter(out * out, -1, (45, 45)), 0.04))
    return noise + coherence * (oriented - noise)


def synthesize(
    p: np.ndarray, quantile: np.ndarray, permitted: np.ndarray
) -> np.ndarray:
    """Invert nested exceedances using a single quantile at every cell."""
    if (
        p.shape != (*permitted.shape, 4)
        or quantile.shape != permitted.shape
        or permitted.dtype != bool
        or not np.isfinite(quantile).all()
        or not np.isfinite(p).all()
        or np.any(np.diff(p, axis=-1) > 1e-6)
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Incompatible reflectivity fields")
    q = quantile.clip(1e-6, 1.0)
    active = permitted & (p[..., 0] >= q)
    out = np.full(q.shape, gen.CLEAR_DBZ, "f")
    if not active.any():
        return out
    a = p[active]
    v = q[active]
    dbz = np.full(len(a), LEVELS[0], "f")
    for j in range(3):
        # Linear interpolation in exceedance probability through the body.
        frac = (a[:, j] - v) / np.maximum(a[:, j] - a[:, j + 1], 1.0e-7)
        dbz += (LEVELS[j + 1] - LEVELS[j]) * np.where(
            v <= a[:, j + 1], 1.0, np.clip(frac, 0, 1)
        )
    dbz += np.clip(5.0 * np.log(np.maximum(a[:, 3] / v, 1.0)), 0.0, 18.0)
    out[active] = dbz
    return gen.despeckle_output_dbz(out)


@dataclass
class Structure:
    support: np.ndarray
    small: np.ndarray
    medium: np.ndarray
    broad: np.ndarray
    anomaly: np.ndarray
    forcing: np.ndarray
    organized: np.ndarray
    sharp: np.ndarray
    band: np.ndarray
    rain: np.ndarray

    @classmethod
    def prepare(
        cls, support: np.ndarray, noise: np.ndarray, sharp: np.ndarray, wx: np.ndarray
    ) -> Structure:
        if (
            support.shape != noise.shape
            or sharp.shape != noise.shape
            or wx.shape != (*noise.shape, 5)
            or support.dtype != bool
            or not np.isfinite(noise).all()
            or not np.isfinite(sharp).all()
            or not np.isfinite(wx[..., :3]).all()
            or np.any(wx[..., :3] < 0.0)
            or np.isinf(wx).any()
        ):
            raise ValueError("Inconsistent structures")
        z = noise.astype("f")
        t = np.maximum(0.0, sharp.astype("f"))
        anomaly = np.clip((t - cv2.GaussianBlur(t, (0, 0), 5.0)) / 13.0, -2.0, 2.0)
        pop, rate, _, rh, omega = np.moveaxis(wx.astype("f"), -1, 0)
        # Rain and humidity can reinforce local maxima. The weather has already
        # entered the probability forecast. Use only the local anomalies here.
        source = (
            np.log1p(pop * 20.0)
            + np.log1p(rate * 120.0)
            + np.nan_to_num(rh, nan=60.0) / 50.0
            - np.clip(np.nan_to_num(omega), -1, 1)
        )
        forcing = np.clip(
            (source - cv2.GaussianBlur(source, (0, 0), 6.0)) * 1.5, -1.5, 1.5
        )
        small = normalized(z, 0.65)
        medium = normalized(z, 1.7)
        rain = np.maximum(pop, 0.1 * (rate / 0.0125).clip(0.0, 3.0))
        return cls(
            support,
            small,
            medium,
            normalized(z, 5.5),
            anomaly,
            forcing,
            np.clip(cv2.GaussianBlur(t, (0, 0), 1.25) / 22.0 - 0.50, -0.50, 1.25),
            t,
            bands(source, 0.6 * small + 0.4 * medium),
            rain,
        )


@dataclass(frozen=True)
class Synthesis:
    cutoff: float = 0.16
    slope: float = 3.0
    power: float = 0.75
    boost: float = 1.0
    weak: float = 1.2
    cores: float = 0.85
    extreme: float = 0.75
    broad: float = 0.35
    small: float = 0.28
    texture: float = 0.0
    forcing: float = 0.0
    occurrence: float = 0.32
    hotspot: float = 0.0
    guidance: float = 0.0
    fringe: float = 0.0
    core_anchor: float = 0.0
    cap: float = 23.0
    preserve: float = 0.75
    align: float = 0.0
    dry: float = 0.0
    transition: float = 0.0

    def __post_init__(self) -> None:
        if not (
            0.01 <= self.cutoff <= 0.5
            and 0 <= self.slope <= 10
            and 0 <= self.power <= 1.0
            and all(
                0 <= v <= 3.0
                for v in (
                    self.boost,
                    self.weak,
                    self.cores,
                    self.extreme,
                    self.forcing,
                    self.texture,
                    self.hotspot,
                    self.guidance,
                    self.fringe,
                )
            )
            and 0 <= self.occurrence <= 1
            and 0 <= self.small <= 1
            and 0 <= self.broad <= 1
            and self.small + self.broad <= 1
            and 0 <= self.core_anchor <= 1
            and 0 <= self.preserve <= 1
            and 15 <= self.cap <= 29
            and 0 <= self.align <= 1
            and 0 <= self.dry <= 1
            and 0 <= self.transition <= 1
        ):
            raise ValueError("Invalid synthesis")

    def target(self, prediction: np.ndarray) -> np.ndarray:
        """Soften conditional echo coverage where a storm is unlikely."""
        if (
            prediction.shape[-1] != 8
            or not np.isfinite(prediction).all()
            or np.any((prediction < 0) | (prediction > 1))
            or np.any(prediction[..., :4] > prediction[..., 4:] + 1e-6)
        ):
            raise ValueError("Invalid prediction")
        p, q = prediction[..., :4], prediction[..., 4:]
        signal = p[..., 1] * (1 - self.occurrence) + q[..., 1] * self.occurrence
        gate = 1.0 / (1.0 + (self.cutoff / np.maximum(signal, 0.001)) ** self.slope)
        scale = np.array((self.weak, 1.0, self.cores, self.extreme), "f")
        amount = p / np.maximum(q, 0.02) ** self.power
        amount *= scale
        amount *= self.boost * gate[..., None]
        if self.hotspot:
            # Require a credible core forecast before using a high conditional
            # intensity. A few hot pixels can otherwise appear in every shower.
            amount[..., 2] *= (p[..., 2] / (p[..., 2] + 0.038)) ** self.hotspot
            amount[..., 3] *= (p[..., 3] / (p[..., 3] + 0.013)) ** self.hotspot
        if self.fringe:
            # Allow a wider weak-echo envelope where there is corroborating
            # support in the 20 dBZ head.
            area5 = p[..., 0]
            edge = (
                self.fringe * area5 * area5 / (area5 + 0.12) * signal / (signal + 0.08)
            )
            amount[..., 0] = np.maximum(amount[..., 0], edge)
        return np.minimum.accumulate(np.clip(amount, 0.0, 1.0), axis=-1)

    def predict(self, structure: Structure, prediction: np.ndarray) -> np.ndarray:
        if prediction.shape != (*structure.support.shape, 8):
            raise ValueError("Bad spatial probability array")
        a, b, c = self.small, 1.0 - self.small - self.broad, self.broad
        scale = (
            a * a + b * b + c * c + 1.6 * a * b + 1.3 * b * c + 0.65 * a * c
        ) ** 0.5
        z = (a * structure.small + b * structure.medium + c * structure.broad) / scale
        if self.align:
            # Keep a component of the original small-scale structure, even
            # for an organized band. Renormalize for correlated components.
            z += self.align * (structure.band - z)
            z /= np.sqrt(1.0 - 0.45 * self.align * (1.0 - self.align))
        z += (
            self.texture * structure.anomaly
            + self.forcing * structure.forcing
            + self.guidance * structure.organized
        )
        target = self.target(prediction)
        if self.dry:
            # Gradual check on weak events. A large atmospheric signal
            # still permits returns aloft where no rain reaches the ground.
            confidence = np.maximum(structure.rain, 0.65 * prediction[..., 1])
            a = np.clip((confidence - 0.035) / 0.115, 0, 1)
            target *= (1.0 - self.dry * (1.0 - a * a * (3.0 - 2.0 * a)))[..., None]
        y = synthesize(target, ndtr(-z), structure.support)
        if self.core_anchor == 0:
            return y
        # A large predicted fraction of 20 dBZ echoes does not imply a
        # convective core. Restrict the sampled tail to places corroborated
        # by the sharp echo network and preserve its strongest returns.
        sharp = structure.sharp
        ceiling = self.cap + 0.46 * sharp
        sampled = np.maximum(y, 0)
        limit = np.maximum(
            0, sampled - 2 * np.logaddexp(0.0, (sampled - ceiling) * 0.5)
        )
        strength = self.preserve + (1 - self.preserve) * np.clip(
            (sharp - 20.0) / 15.0, 0.0, 1.0
        )
        anchored = np.maximum(limit, sharp * strength)
        if self.transition:
            # Smooth the intensity transition into the core and keep the
            # smaller-scale modulation at moderate reflectivities.
            core = np.clip((sharp - 8.0) / 34.0, 0, 1)
            mixed = limit + core * (sharp - limit)
            anchored += self.transition * (mixed - anchored)
        out = sampled + self.core_anchor * (anchored - sampled)
        return gen.despeckle_output_dbz(
            np.where(structure.support & (out >= 5.0), out, gen.CLEAR_DBZ)
        )
