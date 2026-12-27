"""Private echo experiments with coherent texture and bounded drying.

The three-dimensional changes are computed at forecast time using pressure
profiles from the same issue. Never infer a later position from a radar label.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np

from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import column_change, distribution
from scripts.fart_moisture.field_national import LOCK, SEAL, sha


def ease(x: np.ndarray) -> np.ndarray:
    y = x.clip(0.0, 1.0)
    return y * y * (3.0 - 2.0 * y)


def layer(d: np.ndarray, sampler: Interpolation) -> np.ndarray:
    """Dimensionless evidence. Retain neutral conditions when the profile ends."""
    if (
        d.shape != (*sampler.mask.shape, len(column_change.NAMES))
        or not np.isfinite(d).all()
    ):
        raise ValueError("Unmatched column tendency")
    (
        sat,
        low,
        mid,
        _deficit,
        change,
        parcel,
        imported,
        excess,
        convergence,
        depth,
        _vapor,
        slope,
    ) = np.moveaxis(d, -1, 0)
    valid = sampler.mask & (depth > 0.0)
    # Most pressure levels have much smoother humidity than a cloud. Use a
    # gradual tendency, never a cutoff based on reaching saturation.
    low = np.where(low > 0.0, low, sat)
    mid = np.where(mid > 0.0, mid, sat)
    moisture = (0.52 * low + 0.34 * mid + 0.14 * sat - 0.585) / 0.13
    drying = (0.75 * change + 0.25 * imported) / 0.012
    budget = parcel / 0.012 + np.minimum(excess * 20, 1.0)
    lift = (convergence - 0.004) / 0.022 + np.clip(slope * 8, -0.5, 0.5)
    x = np.zeros((*sampler.mask.shape, 8), "f")
    x[..., :4] = np.where(
        valid[..., None],
        np.stack([moisture, drying, budget, lift], axis=-1).clip(-1.5, 1.5),
        0.0,
    )
    return sampler.interpolate(x)


@dataclass(frozen=True)
class Effect:
    texture: distribution.Synthesis
    vapor: float = 0.0
    trend: float = 0.0
    following: float = 0.0
    ascent: float = 0.0
    shield: float = 0.0
    broad: float = 0.0
    definite: float = 0.0
    strict: float = 0.0
    weight: float = 0.0
    floor: float = 0.0

    def __post_init__(self) -> None:
        if not all(
            0 <= v <= 1
            for v in [
                self.vapor,
                self.trend,
                self.following,
                self.ascent,
                self.shield,
                self.broad,
                self.definite,
                self.strict,
                self.weight,
                self.floor,
            ]
        ):
            raise ValueError("Out of bounds adjustment")

    def predict(
        self, structure: distribution.Structure, p: np.ndarray, air: np.ndarray
    ) -> np.ndarray:
        if air.shape != (*structure.support.shape, 4) or not np.isfinite(air).all():
            raise ValueError("Invalid moisture support")
        a, b, c, d = np.moveaxis(air, -1, 0)
        # Favor deeper saturation, local moistening, or a stream feeding lift.
        # The effect modifies only the map quantile. Occurrence and coverage
        # probabilities remain untouched for later calibration checks.
        signal = p[..., 1]
        delta = (
            a * self.vapor + b * self.trend + c * self.following + d * self.ascent
        ).clip(-0.65, 0.55)
        # Broader support in the weak-echo head distinguishes a thin edge
        # from a rain band when both have the same expected 20 dBZ area.
        if self.shield:
            wet = (p[..., 0] - 0.19 - 1.35 * signal) / 0.17
            delta += self.shield * wet.clip(-1.0, 1.0)
        if self.definite:
            delta += self.definite * np.clip((signal - 0.17) / 0.13, -0.8, 1.0) * 0.6
        local = structure
        if self.broad:
            wet = (p[..., 0] - 0.18 - 1.25 * signal) / 0.20
            # Stratiform weather has a larger correlation length.
            fraction = self.broad * ease(0.6 + 0.6 * wet)
            core = structure.broad
            band = structure.band
            local = replace(local, band=band + fraction * (core - band))
        if np.any(delta):
            local = replace(
                local,
                forcing=structure.forcing + delta / max(self.texture.forcing, 0.01),
            )
        y = self.texture.predict(local, p)
        if self.weight:
            # Reduce unsupported activity with a continuous confidence envelope.
            support = np.maximum(structure.rain * 1.4, signal)
            cloud = ease((p[..., 0] - 0.19) / 0.30)
            confidence = ease((support - 0.035) / 0.12)
            erosion = ease(0.44 - 0.33 * b - 0.18 * c - 0.21 * a - 0.12 * d)
            guard = (1.0 - confidence) * (0.92 - 0.42 * cloud)
            guard = np.maximum(
                guard, self.strict * erosion * ease((0.28 - signal) / 0.18)
            )
            # Strong echoes already supported by the learned sharp model
            # are more resilient than sampled, weak cloud-edge texture.
            protected = np.maximum(0.25, 1.0 - ease((structure.sharp - 12.0) / 24.0))
            z = np.maximum(y, 0.0) * (1.0 - self.weight * guard * protected)
            if self.floor:
                z = np.maximum(z, self.floor * structure.sharp)
            y = gen.despeckle_output_dbz(
                np.where(structure.support & (z >= 5.0), z, gen.CLEAR_DBZ)
            )
        return y


def designs() -> dict[str, Effect]:
    if sha(LOCK) != SEAL:
        raise ValueError("The earlier echo test is missing")
    first = distribution.Synthesis(**json.loads(LOCK.read_bytes())["synthesis"])
    fine = replace(
        first, small=0.33, broad=0.26, align=0.43, texture=0.20, forcing=0.42
    )
    mild = replace(fine, guidance=0.30, transition=0.35, preserve=0.48)
    active = replace(mild, cutoff=0.18, slope=6.5, fringe=1.4, hotspot=2.0, cores=0.47)
    damp = Effect(mild, weight=0.65, strict=0.58, broad=0.50, floor=0.47)
    column = replace(damp, vapor=0.18, trend=0.16, following=0.12, ascent=0.09)
    combined = replace(column, shield=0.21, definite=0.45)
    return {
        "candidate": Effect(first),
        "scale": Effect(fine),
        "guide": Effect(mild),
        "damp": damp,
        "tendency": replace(damp, trend=0.26),
        "column": column,
        "wet": replace(damp, shield=0.21, definite=0.45),
        "combined": combined,
        "active": replace(combined, texture=active),
        "narrow": replace(
            combined, texture=active, definite=0.82, weight=0.86, strict=0.88
        ),
        "low": replace(
            column, texture=active, shield=0.32, vapor=0.28, trend=0.04, broad=0.74
        ),
    }
