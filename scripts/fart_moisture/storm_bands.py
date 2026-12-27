"""Combine a displaced weather texture with the diagnosed thermal axis.

Base uses only FART's published 3 km composite forecast, an observation-
trained precipitation distribution and the forecast columns in this same
launch. Optional frontal terms can be removed without changing the fitted
probabilities, pressure inputs, random field or existing radar cores.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from pipeline.plains.kinematics import Geometry
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import lift, storm_axis, storm_synthesis
from scripts.fart_moisture.diagnostics import AREA
from scripts.fart_moisture.dry_wake import ease


@dataclass
class Band:
    state: storm_synthesis.State
    base: np.ndarray
    line: np.ndarray
    neutral: np.ndarray
    weather: np.ndarray
    axis: np.ndarray
    humidity: np.ndarray
    anomaly: np.ndarray

    @classmethod
    def build(
        cls, state: storm_synthesis.State, base: np.ndarray, axis: storm_axis.Axis
    ) -> Band:
        if (
            state.support.shape != base.shape
            or axis.coherence.shape != base.shape
            or not np.isfinite(base).all()
        ):
            raise ValueError("Unmatched forecast shape")
        s = state.structure
        # Gaps inside a broad system must be allowed even with high moisture.
        neutral = 0.46 * s.medium + 0.30 * s.small + 0.24 * s.broad
        band = axis.organize(neutral, length=1.40)
        original = base.astype("f", copy=False)
        a = np.maximum(0, original)
        anomaly = (a - cv2.GaussianBlur(a, (0, 0), 5.0)) / 12.0
        wet = 0.45 * state.forcing + 0.32 * state.flow + 0.23 * state.air[..., 0]
        return cls(
            state,
            original,
            band,
            neutral,
            wet.clip(-1.25, 1.25),
            axis.forcing,
            axis.humidity,
            anomaly.clip(-1.5, 1.5),
        )

    @classmethod
    def patch(cls, row: dict, state: storm_synthesis.State) -> Band:
        wide = lift.geometry_at(tuple(map(int, row["at"])))
        g = Geometry(*(getattr(wide, k)[AREA] for k in Geometry.__dataclass_fields__))
        raw = row["air"].astype("f")
        raw[..., 0] += 925.0
        f = storm_axis.Axis.read(
            g,
            raw,
            Interpolation(
                row["coarse"], row["support"].shape, row["support"].shape[0] // 2 % 5
            ),
        )
        return cls.build(state, row["reference"][0], f)


@dataclass(frozen=True)
class Bands:
    margin: float = 0.56
    cut: float = 0.206
    focus: float = -0.30
    width: float = 0.45
    organize: float = 0.81
    front: float = 0.67
    drying: float = 0.22
    shelf: float = 0.43
    erosion: float = 5.5
    recovery: float = 1.7
    isolate: float = 0.28
    quiet: float = 0.25
    cooling: float = 0.52

    def __post_init__(self) -> None:
        if (
            not 0.1 <= self.cut <= 0.28
            or not -1.3 <= self.focus <= 0.48
            or not 0.15 < self.width <= 1.5
            or not 0 <= self.front <= 2.5
            or not 0 <= self.erosion <= 14
            or not 0 <= self.recovery <= 9
            or not all(
                0 <= v <= 1.0
                for v in (
                    self.margin,
                    self.organize,
                    self.drying,
                    self.shelf,
                    self.isolate,
                    self.quiet,
                    self.cooling,
                )
            )
        ):
            raise ValueError("Invalid frontal response")

    def apply(self, b: Band, lead: int) -> np.ndarray:
        if not 13 <= lead <= 60:
            raise ValueError("Outside research window")
        w = b.state
        s = w.structure
        p5, p20, p35, _, q5, q20, _, _ = np.moveaxis(w.cover, -1, 0)
        a = self.organize
        # Three distinct components: deformation along isotherms, moisture
        # tendency in the wind, and small-scale emergence within a band.
        broad = b.neutral + a * (b.line - b.neutral)
        fine = 0.43 * s.small + 0.33 * s.medium + 0.24 * s.band
        detail = self.isolate * (s.small - 0.5 * s.medium - 0.5 * s.broad)
        texture = self.margin * broad + (1 - self.margin) * fine + detail
        local = 0.11 * b.anomaly + 0.15 * s.forcing
        axis = self.front * b.axis
        weather = b.weather + self.cooling * (b.humidity - 0.43)
        feed = (0.27 * weather + axis).clip(-1.4, 1.4)
        dry = ease(0.48 - 0.55 * weather - axis)
        support = ease(0.44 + 0.51 * weather + axis)
        # Center the moderate response on forecast probability, not at a
        # fixed geographical boundary. Reduce fill in more intermittent air.
        trend = np.float32(self.quiet * np.clip((lead - 36) / 24, -0.75, 1))
        x = (p20 - self.cut + 0.042 * trend) / 0.044
        y = (q20 - (1.14 * self.cut + 0.157) + 0.063 * trend) / 0.058
        k = 0.62 * x + 0.38 * y
        cell = ease((p35 - 0.08 * p20 - 0.017) / 0.056)
        top = self.focus + 0.32 * (support - dry) + 0.28 * (0.4 - cell)
        rain = k / self.width + feed
        rain = top - np.logaddexp(0.0, 2.6 * (top - rain)) / 2.6 + texture + local
        # Keep clear gaps in a weak system, especially if the moist
        # layer is shallow and weakening. The saturation function avoids
        # broad solid shields where coarse-area probability approaches one.
        weak = 0.62 * (p5 - 0.348) / 0.077 + 0.38 * (q5 - 0.599) / 0.088
        cap = 1.27 - self.shelf * (0.79 + dry - 0.41 * support)
        cloud = (
            cap
            - np.logaddexp(0.0, cap - weak - feed)
            + 0.70 * broad
            + 0.30 * texture
            + local
        )
        cloud -= self.drying * ease(0.8 - 0.42 * w.air[..., 0] - 0.60 * support)
        tail = 2.92 * np.tanh(rain / 2.92)
        veil = np.maximum(cloud, tail + 0.79)
        low = 5 + 15 * veil / (veil - tail)
        moderate = 20.0 + 11.0 * np.tanh((0.45 + 0.1 * cell) * rain)
        # In very dry air erode the outermost part first. As the local
        # profile moistens permit a bounded increase in surviving echoes.
        agree = ease(0.50 + 0.36 * k)
        erosion = self.erosion * (0.73 * (1 - agree) + 0.27 * dry)
        growth = self.recovery * (0.73 * agree + 0.27 * support)
        surface = b.base + (growth - erosion + 0.40 * local) * (
            1 - ease((b.base - 19.0) / 16.0)
        )
        out = np.maximum(surface, np.where(rain >= 0, moderate, low))
        high = b.base >= 35.0
        merged = np.where(high, b.base, np.minimum(out, 34.94))
        dbz = gen.despeckle_output_dbz(
            np.where(w.support & (merged >= 5), merged, gen.CLEAR_DBZ)
        )
        return np.where(w.support & high, b.base, dbz).astype("f", copy=False)


def designs() -> dict[str, Bands]:
    x = Bands()
    clear = replace(
        x, erosion=9.0, recovery=1.0, focus=-0.33, margin=0.30, isolate=0.34, quiet=0.15
    )
    coast = replace(
        clear,
        organize=1.0,
        margin=0.84,
        front=1.22,
        shelf=0.68,
        drying=0.37,
        focus=-0.23,
        cut=0.198,
    )
    core = replace(
        x,
        margin=0.75,
        organize=1.0,
        front=0.42,
        cut=0.216,
        quiet=0.12,
        erosion=10.0,
        recovery=0.62,
        isolate=0.18,
    )
    return {
        "thermal": x,
        "cloud": replace(x, margin=0.81, focus=-0.46, erosion=4.6, isolate=0.12),
        "clear": clear,
        "coast": coast,
        "core": core,
        "deep": replace(
            clear, cut=0.195, focus=-0.38, front=1.35, organize=0.94, width=0.72
        ),
        "lift": replace(
            core, cut=0.205, focus=-0.2, front=1.7, margin=0.69, erosion=8.3
        ),
        "bands": replace(
            coast,
            cut=0.203,
            front=0.70,
            quiet=0.40,
            margin=0.55,
            focus=-0.38,
            erosion=11.5,
        ),
        "upper": replace(
            x,
            cut=0.202,
            margin=0.99,
            organize=1.0,
            focus=-0.38,
            shelf=0.74,
            drying=0.48,
        ),
        "omit": replace(x, organize=0.0, front=0.0),
    }
