"""Constrain late echo growth where the storm environment is uncertain.

The timing forecast and the baseline image are from one FART issue.
Use the local coverage estimates to control the outer envelope separately
from the more intense cells. No access to the previous rendered frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import echo_evolution as ev
from scripts.fart_moisture.dry_wake import ease


@dataclass(frozen=True)
class Extent:
    response: ev.Response
    fringe: float = 7.0
    trim: float = 2.2
    clearing: float = 0.75
    coverage: float = 0.45
    confidence: float = 0.26
    pattern: float = 0.52
    scale: float = 1.5
    shelter: float = 0.45
    early: float = 0.6

    def __post_init__(self) -> None:
        if (
            not 0 < self.fringe <= 20
            or not 0 <= self.trim <= 9
            or not 0.25 < self.coverage < 0.85
            or not 0.10 < self.confidence < 0.45
            or not 0.8 <= self.scale <= 4.0
            or not all(
                0 <= x <= 1
                for x in (self.clearing, self.pattern, self.shelter, self.early)
            )
        ):
            raise ValueError("Invalid weak echo extent")

    def apply(self, ctx: ev.Context, lead: int) -> np.ndarray:
        dbz = self.response.apply(ctx, lead)
        a = ctx.ribbon
        domain = a.state.support
        base = a.base
        wet = dbz >= 5
        keep = base >= 35
        p, q = np.moveaxis(a.state.cover[..., :2], -1, 0)
        # Distinguish confidence over an area from the probability of
        # an isolated wet cell. Fading moisture erodes a weak edge first.
        strength = self.response.strength
        s = p + strength * (ctx.posterior[..., 0] - p)
        t = q + strength * (ctx.posterior[..., 1] - q)
        stable = ease(0.5 + (s - self.coverage) / 0.26)
        deep = ease(0.5 + (t - self.confidence) / 0.14)
        change = np.tanh(0.58 * a.weather + 0.36 * a.axis - 0.5 * ctx.shallow)
        support = 0.65 * stable + 0.35 * deep
        loss = (0.57 - 0.33 * support - 0.39 * self.clearing * change).clip(0, 1)
        original = ease((base - 2.0) / 14.0)
        # Remove scattered additions preferentially. Only judge pixels
        # with an echo. Never bridge across a clear gap at this step.
        extent = cv2.GaussianBlur(ease((dbz - 3) / 19.0), (0, 0), self.scale)
        surface = ease((extent - 0.16) / 0.49)
        exposure = loss + self.pattern * (0.58 - surface)
        gain = np.float32(1 - self.early * max(0.0, (23 - lead) / 11.0))
        penalty = exposure.clip(0, 1.3) * (1 - self.shelter * original)
        # At F13 use a ramp in dBZ for newly added weak echoes. Avoid
        # resampling or moving any strong cores or switching whole patches.
        gate = self.fringe * (1 - ease((dbz - 8) / 13))
        mid = self.trim * (1 - ease((dbz - 19) / 14))
        value = dbz - penalty * (gate + mid)
        prior = np.where(base >= 5, base, 0.0)
        value = prior + gain * (np.where(wet, value, 0.0) - prior)
        out = gen.despeckle_output_dbz(
            np.where(domain & (value >= 5), value, gen.CLEAR_DBZ)
        )
        return np.where(keep, base, out).astype("f", copy=False)


def designs() -> dict[str, Extent]:
    choices = ev.designs()
    normal = Extent(choices["middle"])
    compact = replace(normal, trim=3.1, fringe=12, pattern=0.9, coverage=0.53)
    body = replace(
        choices["middle"],
        scatter=0.61,
        cap=-0.36,
        lifetime=0.74,
        association=0.09,
        line=0.66,
    )
    moderate = replace(compact, response=body, pattern=0.6, trim=1.35, confidence=0.245)
    narrow = replace(
        moderate,
        response=replace(body, onset=0.213, cap=-0.46, strength=0.64),
        fringe=3.6,
        trim=2.3,
        pattern=0.42,
        scale=1.9,
        coverage=0.50,
        shelter=0.80,
    )
    patch = replace(
        narrow,
        response=replace(
            narrow.response,
            scatter=0.46,
            line=0.69,
            cap=-0.54,
            gain=0.36,
            reduction=15.0,
            lifetime=0.48,
        ),
        fringe=2.4,
        trim=3.0,
        pattern=0.82,
        scale=2.9,
        coverage=0.5,
        confidence=0.246,
        shelter=0.51,
    )
    return {
        "narrow": narrow,
        "light": replace(narrow, response=choices["lean"], fringe=3.0, trim=1.85),
        "patch": patch,
        "drift": replace(
            patch,
            fringe=1.3,
            response=replace(
                patch.response,
                scatter=0.53,
                cap=-0.62,
                lifetime=0.92,
                physical=0.45,
                thermal=0.58,
                onset=0.215,
            ),
        ),
        "veer": replace(
            narrow,
            fringe=4.8,
            trim=1.4,
            scale=2.2,
            response=replace(
                narrow.response, reduction=16.0, cap=-0.6, scatter=0.72, onset=0.216
            ),
        ),
        "shower": replace(
            narrow,
            response=replace(
                narrow.response, onset=0.206, cap=-0.38, scatter=0.32, lifetime=0.56
            ),
            trim=4.7,
            fringe=0.85,
            scale=2.4,
            pattern=0.69,
        ),
        "fine": replace(
            narrow,
            response=replace(
                narrow.response,
                onset=0.202,
                cap=-0.45,
                scatter=0.72,
                reduction=12,
                gain=0.75,
                lifetime=0.68,
            ),
            trim=3.3,
            fringe=1.55,
        ),
        "reduce": normal,
        "wide": replace(normal, response=choices["rapid"], pattern=0.75),
        "compact": compact,
        "separate": replace(compact, response=choices["lean"], fringe=9, trim=1.55),
        "moderate": moderate,
        "dense": replace(
            moderate, fringe=16, trim=2.5, scale=2.3, coverage=0.56, shelter=0.35
        ),
        "target": replace(
            moderate,
            response=choices["fast"],
            trim=2.9,
            fringe=17.5,
            scale=3.6,
            coverage=0.61,
            confidence=0.271,
            shelter=0.23,
        ),
        "cluster": replace(
            compact,
            response=replace(body, onset=0.211, thermal=0.6, cap=-0.47, gain=0.56),
            scale=3.1,
            fringe=13,
            trim=1.5,
            shelter=0.64,
        ),
    }
