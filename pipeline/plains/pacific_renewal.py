"""Limit deformation of unresolved launch signatures in the private ocean replay.

These are paired transport and memory tests. We retain the circulation solution,
its convergence and the issue-time observed values. We estimate pattern motion
over a larger neighborhood where shear would destroy small-scale information,
and downweight launch contrast whose location becomes uncertain.
"""

from __future__ import annotations

import math

import numpy as np

from . import pacific_reservoir as rv
from . import pacific_transport as tr

VERSION = "r38-pattern-1"
OPTIONS = ("flow", "fade", "both", "phase", "source")
SOURCE_VERSION = "r38-source-1"


def deform(wind: np.ndarray) -> np.ndarray:
    """Maximum absolute eigenvalue of the symmetric gradient per hour."""
    uy, ux = np.gradient(wind[0])
    vy, vx = np.gradient(wind[1])
    return 0.5 * (np.hypot(ux - vy, uy + vx) + np.abs(ux + vy))


def resolve(winds: np.ndarray) -> np.ndarray:
    """Transport patterns with coherent winds, without filtering the echo.

    Velocities are in 12 km cells per hour. Preserve rigid rotation and
    translation. Near strong local convergence or shear, trace with a larger
    portion of the surrounding flow. Each correction is the difference from
    the preceding scale. Broad rotation remains in the coarsest flow.
    """
    if (
        winds.ndim != 4
        or winds.shape[1] != 2
        or min(winds.shape[2:]) < 2
        or winds.dtype.kind != "f"
        or not np.isfinite(winds).all()
    ):
        raise ValueError("Invalid pattern velocity")
    result = winds.copy()
    for hour in range(len(winds)):
        for sigma in (3.0, 7.0, 13.0):
            # Average the *strain* itself, so opposing shear does not cancel.
            rate = tr.smooth(deform(result[hour]), sigma)
            s = np.maximum(0, rate - 0.025) / 0.065
            weight = s * s / (1.0 + s * s)
            for a in result[hour]:
                a += weight * (tr.smooth(a, sigma) - a)
    return result


def memory(path: np.ndarray, hour: int) -> np.ndarray:
    """Reliability of the initial spatial phase at each 12 km departure point.

    The overlap coefficient of a unit-width Gaussian and one deformed by
    a factor s drops symmetrically for stretching and compression. Discard
    folded maps and allow source contrast to fade with lead even in laminar
    flow. A weak cue has neutral odds and makes no independent dry forecast.
    """
    if (
        path.ndim != 3
        or path.shape[0] != 2
        or min(path.shape[1:]) < 2
        or not 1 <= hour <= 18
        or not np.isfinite(path).all()
    ):
        raise ValueError("Invalid departure map or lead")
    s = rv.scale(path)
    reliability = 2 / (s + 1 / s)
    return np.where(s < 100, reliability * math.exp(-(hour - 1) / 14), 0)


def confidence(path: np.ndarray, hour: int) -> np.ndarray:
    """Survival of small, medium and large scales under deformation.

    Use the more compressed principal direction. Once a wavelength becomes
    unresolved in either time direction the original phase is unreliable.
    The three half-lives are hypotheses for a paired retrospective trial.
    """
    if not 1 <= hour <= 18 or path.ndim != 3 or path.shape[0] != 2:
        raise ValueError("Missing pattern trajectory")
    if not np.isfinite(path).all():
        raise ValueError("Invalid pattern trajectory")
    stretch = rv.scale(path)
    ratio = np.maximum(0, stretch**2 - 1)
    return np.stack(
        [
            2 ** (-(hour - 1) / lifetime) * np.exp(-ratio / limit**2)
            for lifetime, limit in ((3, 1.5), (7, 2.5), (15, 4.0))
        ]
    ).astype("f")


def split(value: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Isolate original 3 km information from 15 and 45 km averages.

    Never treat missing satellite data as zero radiance. Sum of components
    equals the observation on valid pixels before transport.
    """
    if value.ndim != 2 or valid.shape != value.shape or not np.isfinite(value).all():
        raise ValueError("Invalid observed pattern")
    weight = valid.astype("f")

    def average(sigma: float) -> np.ndarray:
        cover = tr.smooth(weight, sigma)
        return tr.smooth(value * weight, sigma) / cover.clip(1e-6)

    mid, wide = average(5), average(15)
    return np.stack([value - mid, mid - wide, wide]) * weight


def source_fields(state: np.ndarray, wind: np.ndarray) -> np.ndarray:
    """Follow newly lifted and condensed water on 12 km rain trajectories.

    The first predictor retains short-term memory of condensation. The
    second tells the decoder about current ascent in layers approaching
    saturation. Neither is an echo mask, precipitation amount or PoP.
    """
    from . import pacific_lift as lift
    from . import pacific_spin as spin

    if state.shape != (19, 27, 128, 144) or wind.shape != (19, 2, tr.HEIGHT, tr.WIDTH):
        raise ValueError("Mismatched atmospheric history")
    x, y = tr.grid()[:2]
    out = np.zeros_like(wind, dtype="f")
    keep = math.exp(-0.5)
    for h in range(1, 19):
        z = lift.fields(state[h], state[h - 1])
        dx, dy = spin.back((wind[h] + wind[h - 1]) * 0.5)
        before = tr.sample(out[h - 1, 0], x + dx, y + dy, edge=False)
        # Decay the condensate in linear mass space before encoding.
        out[h, 0] = before * keep + (1 - keep) * np.expm1(z[5])
        out[h, 1] = (z[1:3] * np.exp(-z[3:5].clip(0))).mean(0)
    out[:, 0] = np.log1p(out[:, 0])
    if not np.isfinite(out).all():
        raise ValueError("Invalid lifted water predictors")
    return out


class Phase:
    """Move fine detail independently without modifying the actual circulation."""

    def __init__(self, parent, *, source: bool) -> None:
        from . import pacific_rain_motion as rain

        s = parent.scene
        valid = s.thermal[7] > 0.5
        self.pattern = split(parent.evidence, valid)
        self.paths = rain.displacement(resolve(parent.rain_wind), s.current_age)
        self.gain = [None] + [confidence(self.paths[h], h) for h in range(1, 19)]
        self.fresh = source_fields(s.state, parent.rain_wind) if source else None
        if source:
            # Evolve the synoptic cloud separately from the rain-bearing layer.
            self.cloud = rain.displacement(
                resolve(s.velocity[:, 0] / tr.STRIDE), s.current_age
            )
            self.broad = np.stack([tr.smooth(a * valid, 10) for a in s.thermal[:4]])
            self.broad /= tr.smooth(valid.astype("f"), 10).clip(0.01)

    def support(self, h: int, target) -> np.ndarray:
        w = tr.sample(
            self.gain[h],
            (target.xx - tr.OFFSET) / tr.STRIDE,
            (target.yy - tr.OFFSET) / tr.STRIDE,
        )
        return (
            tr.sample(self.pattern, *target.coords(self.paths[h]), edge=False) * w
        ).sum(0)

    def features(self, parent, h: int, target) -> tuple[np.ndarray, np.ndarray]:
        from . import pacific_bands as bands

        if self.fresh is None:
            raise ValueError("Missing water budget")
        x = (target.xx - tr.OFFSET) / tr.STRIDE
        y = (target.yy - tr.OFFSET) / tr.STRIDE
        s = parent.scene
        at = target.coords(self.cloud[h])
        narrow = tr.sample(s.thermal, *at, edge=False)
        broad = tr.sample(self.broad, *at, edge=False)
        gain = tr.sample(confidence(self.cloud[h], h), x, y)
        cover = narrow[7]
        thermal = (broad + gain[1] * (narrow[:4] - broad)) * cover
        thermal[:2] += tr.sample(parent.growth[h], x, y) * cover
        formed, ascent = tr.sample(self.fresh[h], x, y)
        fine = self.support(h, target)
        # Keep signal and coverage on the same trajectories, with precisely
        # the same decay. Previous radar is an input only at issue time.
        now = s.paths[h, 3] - s.radar_age * s.velocity[0, 3]
        old = now - s.velocity[0, 3]
        echoes = np.concatenate(
            [
                tr.sample(s.radar[:2], *target.coords(now), edge=False),
                tr.sample(s.radar[2:], *target.coords(old), edge=False),
                tr.sample(s.radar[:2], *target.coords(self.paths[h]), edge=False),
            ]
        ) * math.exp(-(h - 1) / 4)
        detail = np.stack(
            [
                *thermal,
                narrow[5] * gain[1],
                narrow[6] * gain[0],
                formed,
                cover,
                fine,
                ascent,
                *echoes,
            ]
        )
        coarse = s.low(h, target)
        coarse[14] = 0
        return bands.encode(detail), bands.encode(coarse)
