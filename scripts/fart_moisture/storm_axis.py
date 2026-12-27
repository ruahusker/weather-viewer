"""Resolve the orientation of wet frontal zones from FART pressure surfaces.

Compute a sign-independent gradient tensor instead of averaging headings
across the 180 degree wrap. Use the local geographic Jacobian for forcing
in physical units, and the two pixel derivatives only for drawing the axis.
Rain can still occur away from a front. Never use model-filled points that
sit below terrain.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.plains import moisture_lift as lift
from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import spatial_air as air
from scripts.fart_moisture.dry_wake import ease


@dataclass
class Axis:
    cosine: np.ndarray
    sine: np.ndarray
    coherence: np.ndarray
    forcing: np.ndarray
    humidity: np.ndarray

    @classmethod
    def read(cls, geom: Geometry, raw: np.ndarray, sampler: Interpolation) -> Axis:
        if (
            raw.shape != (*geom.mask.shape, 31)
            or raw.dtype != np.float32
            or not np.array_equal(sampler.mask, geom.mask)
            or not np.isfinite(raw[..., 0][geom.mask]).all()
        ):
            raise ValueError("Missing projected atmospheric column")
        tensor = np.zeros((*geom.mask.shape, 8), "f")
        for k, factor in ((1, 0.46), (2, 0.40), (3, 0.14)):
            profile, ok = air.state(raw, k, geom.mask)
            pressure = air.LEVELS[k]
            # The two velocity derivatives and temperature gradient are
            # instantaneous. The auxiliary three-hour tendency is unused.
            layer = lift.level(geom, pressure, profile, profile, ok)
            pi = (1000.0 / pressure) ** 0.2854
            gradient = layer.gradient * (100000.0 * pi)
            rate = layer.stretching * (1.08e9 * pi)
            q = layer.moisture / lift.mass_fraction(layer.temperature, pressure).clip(
                0.01
            )
            damp = ease((q - 0.35) / 0.51)
            strength = ease((gradient - 0.36) / 2.0)
            # A signed combination of deformation, convergence and warm
            # advection. This is a proxy for forcing, not vertical velocity.
            signal = (
                0.61 * np.tanh(rate / 0.82)
                + 0.26 * np.tanh(-layer.divergence / 1.2e-5)
                + 0.13 * np.tanh(layer.warm / 1.7e-4)
            )
            row, col = np.gradient(layer.temperature)
            weight = (factor * layer.active).astype("f")
            shape = (0.3 + 0.7 * damp) * strength
            norm = col * col + row * row + 0.0005
            tensor += weight[..., None] * np.stack(
                [
                    shape * (col * col - row * row) / norm,
                    shape * (2.0 * col * row) / norm,
                    shape,
                    damp * signal,
                    damp,
                    np.ones_like(shape),
                    np.zeros_like(shape),
                    np.zeros_like(shape),
                ],
                -1,
            )
        # Keep orientation continuous across adjacent moist layers. Fade
        # rather than extrapolating through a missing mountain or grid edge.
        fields = lift.blur(tensor, 0.9)
        c, s, amp, forcing = np.moveaxis(sampler.interpolate(fields), -1, 0)
        hum, support, _, _ = np.moveaxis(
            sampler.interpolate(np.roll(fields, 4, axis=-1)), -1, 0
        )
        a = np.hypot(c, s)
        angle = 0.5 * np.arctan2(s, c)
        valid = ease(support / 0.5)
        coherence = (a / amp.clip(0.012)).clip(0, 1) * ease(amp / 0.34) * valid
        strength = (forcing / support.clip(0.4)).clip(-1, 1) * valid
        saturation = (hum / support.clip(0.4)).clip(0, 1) * valid
        if not np.isfinite(coherence + strength + saturation).all():
            raise ValueError("Invalid convergence or thermal gradient")
        return cls(np.cos(angle), np.sin(angle), coherence, strength, saturation)

    def organize(self, source: np.ndarray, length: float = 1.0) -> np.ndarray:
        """Smooth the moving perturbation along isotherms in coherent zones."""
        if (
            self.coherence.shape != source.shape
            or not 0.1 <= length <= 3.0
            or source.dtype != np.float32
            or not np.isfinite(source).all()
        ):
            raise ValueError("Unusable texture")
        y, x = np.indices(source.shape, dtype="f")
        out = source.copy()
        total = 1.0
        for reach, wt in ((2.0, 0.9), (4.0, 0.61), (6.0, 0.35), (8.0, 0.15)):
            for d in (reach * length, -reach * length):
                out += wt * cv2.remap(
                    source,
                    x - d * self.sine,
                    y + d * self.cosine,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            total += 2 * wt
        out /= total
        rms = np.sqrt(cv2.boxFilter(out * out, -1, (37, 37)).clip(0.07))
        return source + self.coherence * (out / rms - source)
