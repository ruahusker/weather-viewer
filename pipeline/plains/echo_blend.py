"""Combine tracked radar echoes with a forecast that has no radar footprint."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from .domain import mask
from .echo_anchor import preserve
from .echo_domain import OpenForecast, interpolate, smoothstep
from .storm_features import ECHO_KEYS, STORM_LEADS, atmosphere

if TYPE_CHECKING:
    from .motion import Nowcast
    from .storm_live import Evolution


DECAY = 1.0
CORE_WEIGHT = 1.0
RADAR_POWER = 1.65
# Chosen on the 2025 development replays. Apply the very same rule in the
# paired radar evaluation and on the full grid at publication time.
ANCHOR = {"start": 13.0, "rise": 0.80, "detail": 8.0}


def trust(
    grid: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    launch: np.ndarray,
) -> np.ndarray:
    """Reduce radar influence where spatial predictors include missing gates.

    A clear observation is a valid input. Confidence depends on neighborhood
    coverage, never on whether precipitation happens to be present. In
    particular the outer 12 cells lack parts of the 25-cell launch history.
    """
    valid = np.isfinite(launch)
    if valid.shape != (len(rows), len(ECHO_KEYS)) or cols.shape != rows.shape:
        raise ValueError("Inconsistent echo geometry")
    support = np.zeros(grid.shape, np.float32)
    weights = np.empty(launch.shape, np.float32)
    for k in range(len(ECHO_KEYS)):
        support[rows, cols] = valid[:, k]
        history = cv2.blur(support, (25, 25), borderType=cv2.BORDER_CONSTANT)
        core = smoothstep((history - 0.80) / 0.19)
        # A broad influence surface avoids a transition at a fixed gate range.
        regional = cv2.blur(core * support, (81, 81), borderType=cv2.BORDER_CONSTANT)
        regional = cv2.blur(regional, (41, 41), borderType=cv2.BORDER_CONSTANT)
        weight = smoothstep((regional - 0.32) / 0.64) * core
        if k == 2:
            # A truncated base history can look like a growing arc wherever
            # the volume mosaic has ended. Never use those edge estimates.
            weight[rows, cols] *= np.where(
                valid[:, 0], 1, smoothstep((history[rows, cols] - 0.985) / 0.015)
            )
        weights[:, k] = np.where(valid[:, k], weight[rows, cols], 0)
    return weights


def mix(
    radar: np.ndarray,
    sky: np.ndarray,
    weight: np.ndarray,
    h: int,
    *,
    decay: float = DECAY,
    core_weight: float = CORE_WEIGHT,
    power: float = RADAR_POWER,
) -> np.ndarray:
    """Let FART's evolving environment participate even inside a radar mosaic."""
    if (
        sky.ndim != 2
        or sky.shape[1] != len(ECHO_KEYS)
        or radar.shape != sky.shape
        or radar.shape != weight.shape
        or h not in STORM_LEADS
        or not 0 <= decay <= 1
        or not 0 <= core_weight <= 1
        or not 0.25 <= power <= 4
        or np.any((weight < 0) | (weight > 1))
        or not np.isfinite(sky).all()
        or not np.isfinite(weight).all()
    ):
        raise ValueError("Unaligned echo blending inputs")
    keep = weight * (1 - decay * h / 12) ** power
    resolved = np.where(np.isfinite(radar), radar, sky)
    if core_weight == 0:
        result = interpolate(sky, resolved, keep)
    else:
        # Averaging logarithmic dBZ with a clear forecast can erase a compact
        # strong return. Near a core, also combine the linear reflectivity
        # factors. Taper both at weak echoes and when one source barely counts.
        a, b = np.maximum(sky, 0), np.maximum(resolved, 0)
        result = a + keep * (b - a)
        fraction = smoothstep((np.maximum(a, b) - 16) / 19)
        fraction *= smoothstep(4 * np.minimum(keep, 1 - keep))
        use = fraction > 0
        u, v, w = a[use], b[use], keep[use]
        z = (1 - w) * np.power(10, u / 10) + w * np.power(10, v / 10)
        result[use] += core_weight * fraction[use] * (10 * np.log10(z) - result[use])
        result = np.where(result >= 5, result, -32)
    result[:, 1] = np.minimum(result[:, 1], result[:, 0])
    return np.around(result, 2)


def combine(
    radar: np.ndarray,
    sky: np.ndarray,
    confidence: np.ndarray,
    h: int,
    contrast: np.ndarray,
) -> np.ndarray:
    """Use the tracked forecast at this lead to retain supported storm cores."""
    plain = mix(radar, sky, confidence, h)
    return preserve(radar, plain, confidence, h, contrast, **ANCHOR)


class Continental:
    """Forecast every cell independently of the coverage of the launch radar."""

    def __init__(
        self,
        folder: Path,
        motion: Nowcast,
        wide: np.ndarray | None,
        now: int,
        points: np.ndarray,
        local: np.ndarray,
        initial: np.ndarray,
        radar: Evolution | None,
    ) -> None:
        self.now, self.first, self.sites = now, initial, points[local]
        self.radar = radar
        observed = None
        if radar is not None and wide is not None:
            observed = np.zeros(mask().shape, dtype=bool)
            observed[radar.y, radar.x] = np.isfinite(radar.launch).any(axis=1)
        self.open = OpenForecast(folder, self.sites, points, motion, wide, observed=observed)
        self.confidence = None if radar is None else trust(mask(), radar.y, radar.x, radar.launch)
        self.stats: dict[str, dict] = {}
        self.extent: dict[str, dict] = {}

    def fields(self, h: int, core: np.ndarray, upper: np.ndarray) -> dict[str, np.ndarray]:
        weather = atmosphere(self.now, h, self.first, core, upper, self.sites)
        background = self.open.fields(h, weather)
        if self.radar is None:
            fields = dict(zip(ECHO_KEYS, background.T, strict=True))
            self.stats[str(h)] = {}
        else:
            fields = self.radar.fields(
                h,
                core,
                upper,
                background=background,
                confidence=self.confidence,
                contrast=self.open.contrast,
            )
            self.stats[str(h)] = self.radar.stats[str(h)]
        record = {}
        for k, name in enumerate(ECHO_KEYS):
            v = fields[name]
            if not np.isfinite(v).all() or len(v) != self.open.cells:
                raise ValueError(f"Incomplete {name} simulation")
            source = np.zeros(len(v), bool)
            if self.radar is not None:
                source[self.radar.use] = np.isfinite(self.radar.launch[:, k])
            record[name] = {
                "cells": len(v),
                "radar_context": int(source.sum()),
                "outside_5": int(((v >= 5) & ~source).sum()),
                "outside_20": int(((v >= 20) & ~source).sum()),
            }
        self.extent[str(h)] = record
        return fields
