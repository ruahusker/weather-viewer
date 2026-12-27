"""Evaluate initiation and clearing without forecasting a persistent echo mask.

Combine the expected fractional echo area with one-hour joint outcomes.
The latter express how often the weather pattern produces new echoes or
sustains rain if it had been present. No preceding observation is supplied
in either arm. All texture travels with FART's generated storm field.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import storm_bands
from scripts.fart_moisture.dry_wake import ease

FITS = {
    "point": "3c2c88e4cb85144a32a491be5116d71a50c7201d13556350a39fac30d12a69f5",
    "path": "0bb8fbc008bae42931f782e663cc40eed396409ad89f9673f8bffb5607503f6f",
}


@dataclass
class Context:
    ribbon: storm_bands.Band
    posterior: np.ndarray
    proximity: np.ndarray
    base: np.ndarray
    shallow: np.ndarray

    @classmethod
    def build(cls, ribbon: storm_bands.Band, posterior: np.ndarray) -> Context:
        b = ribbon.base
        if (
            posterior.shape != (*b.shape, 8)
            or not np.isfinite(posterior).all()
            or posterior.min() < 0
            or posterior.max() > 1
            or np.any(posterior[..., 1] > posterior[..., 0] + 1e-5)
        ):
            raise ValueError("Invalid transition forecast")
        s = ribbon.state.structure
        # Keep a local reference for the shape of an existing system, but
        # avoid dilating every echo by a constant radius or adding a rim.
        amount = ease((b - 5.0) / 20.0)
        extent = cv2.GaussianBlur(amount, (0, 0), 6.0)
        cloud = cv2.GaussianBlur(ease((b - 1.0) / 12.0), (0, 0), 15.0)
        support = np.tanh(2.5 * extent + 1.35 * cloud)
        local = 0.50 * ribbon.anomaly + 0.50 * s.forcing
        shallow = ease(0.54 - 0.48 * ribbon.humidity - 0.36 * ribbon.weather)
        return cls(ribbon, posterior, support, local, shallow)


@dataclass(frozen=True)
class Response:
    onset: float = 0.204
    cap: float = -0.31
    strength: float = 0.57
    physical: float = 0.60
    thermal: float = 0.50
    weak: float = 0.47
    separate: float = 0.58
    line: float = 0.56
    scatter: float = 0.34
    reduction: float = 11.8
    gain: float = 0.95
    exposure: float = 0.35
    lifetime: float = 0.43
    association: float = 0.35
    width: float = 0.68

    def __post_init__(self) -> None:
        if (
            not 0.1 <= self.onset <= 0.3
            or not -1.4 <= self.cap <= 0.45
            or not 0.1 <= self.width <= 1.5
            or not 0 <= self.reduction <= 19
            or not 0 <= self.gain <= 5
            or not all(
                0 <= v <= 1
                for v in (
                    self.strength,
                    self.physical,
                    self.thermal,
                    self.weak,
                    self.separate,
                    self.line,
                    self.scatter,
                    self.exposure,
                    self.lifetime,
                    self.association,
                )
            )
        ):
            raise ValueError("Invalid growth response")

    def apply(self, ctx: Context, lead: int) -> np.ndarray:
        if not 13 <= lead <= 60:
            raise ValueError("Outside forecast period")
        r = ctx.ribbon
        w = r.state
        v = w.structure
        p5, p20, p35, _, q5, q20, _, _ = np.moveaxis(w.cover, -1, 0)
        a, b, h, k, u, t, c, d = np.moveaxis(ctx.posterior, -1, 0)
        # Keep the area and conditional changes separate. Evaluate measured
        # formation and decay rates relative to the estimated base rate.
        m = p20 + self.strength * (b - p20)
        f = p5 + 0.4 * self.strength * (a - p5)
        change = np.tanh((b - k) / 0.032)
        news = np.tanh((t - 0.50 * b) / 0.034)
        stay = np.tanh((d - (0.40 + 0.86 * b)) / 0.097)
        birth = np.tanh((u - 0.50 * a) / 0.052)
        sustain = np.tanh((c - (0.53 + 0.46 * a)) / 0.081)
        # The weak area has its own microphysical support. It is possible
        # for weak precipitation to clear while a narrow core survives.
        margin = self.exposure * np.float32(np.clip((lead - 42) / 25, -0.8, 0.9))
        p = (m - self.onset + 0.029 * margin) / 0.041
        occ = (q20 - (0.152 + 1.15 * self.onset) + 0.052 * margin) / 0.061
        rank = 0.72 * p + 0.28 * occ
        supply = self.physical * r.weather + self.thermal * r.axis
        new = self.lifetime * (0.57 * news + 0.43 * change)
        persist = self.lifetime * (0.72 * stay + 0.28 * change)
        local = ctx.base
        target = 0.70 * ctx.proximity + 0.30 * ease((m - 0.18) / 0.12)
        # In broad, uncertain rain zones, tie the added intensity to the
        # moving structure. In strongly convergent air, favor the diagnosed axis.
        slant = self.line * (r.line - r.neutral) + r.neutral
        patch = 0.44 * v.band + 0.36 * v.medium + 0.20 * v.broad
        shape = 0.65 * slant + 0.35 * patch
        mobile = (1 - self.scatter) * shape + self.scatter * v.small
        texture = mobile + 0.18 * local
        edge = self.association * (target - 0.42)
        gust = ease((p35 - 0.12 * p20 - 0.008) / 0.048)
        x = rank / self.width + 0.55 * supply + new + edge
        limit = (
            self.cap
            + 0.50 * supply
            + 0.33 * new
            + 0.74 * persist
            + edge
            + 0.40 * (0.34 - gust)
        )
        ceiling = limit - np.logaddexp(0.0, 2.6 * (limit - x)) / 2.6
        develop = ceiling + texture
        # Calibrate a separate clear-air threshold and keep a continuous
        # intensity scale below and above 20 dBZ.
        fringe = 0.67 * (f - 0.357) / 0.077 + 0.33 * (q5 - 0.613) / 0.086
        fringe += 0.52 * supply + self.lifetime * (
            0.38 * birth + 0.62 * np.tanh((a - h) / 0.053)
        )
        top = 1.19 - self.weak * (0.35 + ctx.shallow) + self.lifetime * 0.32 * sustain
        top = top + self.separate * (target - 0.6)
        lower = top - np.logaddexp(0.0, top - fringe) + 0.66 * shape + 0.34 * texture
        weak = 3.2 * np.tanh(develop / 3.2)
        zone = np.maximum(weak + 0.80, lower)
        rim = 5 + 15 * zone / (zone - weak)
        plume = 20 + 12.5 * np.tanh(0.5 * develop)
        # Allow forecast loss inside a pre-existing area. Taper the change
        # toward intense returns and preserve every original 35 dBZ core.
        support = ease(0.48 + 0.35 * rank + 0.26 * supply + 0.62 * persist)
        remove = self.reduction * (0.83 * (1 - support) + 0.17 * ctx.shallow)
        rise = self.gain * support
        response = rise - remove + 0.30 * local + 0.66 * persist + 0.24 * supply
        original = r.base + response * (1 - ease((r.base - 19) / 16))
        blend = np.maximum(original, np.where(develop >= 0, plume, rim))
        core = r.base >= 35
        out = np.where(core, r.base, np.minimum(blend, 34.94))
        result = gen.despeckle_output_dbz(
            np.where(w.support & (out >= 5), out, gen.CLEAR_DBZ)
        )
        return np.where(w.support & core, r.base, result).astype("f", copy=False)


def designs() -> dict[str, Response]:
    a = Response()
    b = replace(
        a,
        onset=0.197,
        cap=-0.44,
        reduction=16.0,
        weak=0.68,
        association=0.14,
        lifetime=0.86,
        scatter=0.61,
    )
    c = replace(
        a,
        onset=0.209,
        cap=-0.34,
        reduction=14.6,
        gain=0.55,
        physical=0.24,
        thermal=0.26,
        lifetime=0.85,
        line=0.4,
        scatter=0.64,
        association=0.12,
    )
    d = replace(
        a,
        onset=0.201,
        cap=-0.23,
        reduction=15.5,
        gain=0.23,
        strength=0.88,
        line=0.93,
        association=0.38,
        separate=0.81,
        scatter=0.25,
        width=0.43,
    )
    e = replace(
        c,
        onset=0.195,
        cap=-0.33,
        exposure=0.23,
        reduction=18.0,
        gain=0.18,
        lifetime=0.52,
        scatter=0.77,
        line=0.38,
        weak=0.47,
    )
    return {
        "joint": a,
        "quiet": b,
        "fast": c,
        "envelope": d,
        "rapid": e,
        "direct": replace(e, lifetime=0, strength=0),
        "middle": replace(
            e, onset=0.205, reduction=12.4, scatter=0.84, cap=-0.40, weak=0.40
        ),
        "wet": replace(e, onset=0.182, cap=-0.3, line=0.67, thermal=0.67, scatter=0.59),
        "lean": replace(
            c,
            cap=-0.57,
            scatter=0.83,
            weak=0.81,
            association=0.04,
            physical=0.42,
            thermal=0.7,
        ),
        "sparse": replace(
            b, onset=0.208, scatter=0.76, reduction=18.5, exposure=0.09, gain=0.14
        ),
    }
