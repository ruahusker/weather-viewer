"""Wet-bulb rain/snow partition and hourly integrated snowfall for FART.

No external precipitation or snow maps enter the calculation. These maps
describe new fallen snow before settling or melting on the ground.
"""

from __future__ import annotations

import mmap
from multiprocessing import get_context

import numpy as np

from ..weather_indices import snow_ratio
from .columns import PRESSURES

TOP = int(np.flatnonzero(PRESSURES == 500)[0]) + 1
SLOTS = 25
DISPLAY_INCHES = 0.01


def snow_fraction(wet_bulb_c: np.ndarray) -> np.ndarray:
    """Wang et al. (2019), eq. 1, wet-bulb temperature relative to freezing.

    A two-phase estimate of the conditional snow share. It cannot resolve
    elevated melting layers, freezing rain or sleet as separate species.
    https://repository.library.noaa.gov/view/noaa/54993/noaa_54993_DS1.pdf#page=4
    """
    exponent = 2.0 * (wet_bulb_c + 3.97)
    return 1.0 / (1.0 + 6.99e-5 * np.exp(np.clip(exponent, -80, 80)))


def warmest_k(ground: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Warmest 2 m to 500 hPa air in the same column as the forecast sounding."""
    valid = (PRESSURES[:TOP] < ground[:, :1]) & (
        levels[:, :TOP, 4] > ground[:, 5, None]
    )
    k = np.where(valid, levels[:, :TOP, 0], -np.inf).max(1)
    return np.maximum(k, ground[:, 1]) + 273.15


class SnowWindows:
    """Ordered ring of cumulative liquid snow and variable-ratio snowfall.

    Each Linux render worker already computes the full temperature column.
    Share only the two running sums, keeping full precision until map packing.
    Processing of pressure levels and map encoding can still run concurrently.
    """

    def __init__(self, cells: int) -> None:
        if cells <= 0:
            raise ValueError("Missing snow grid")
        ctx = get_context("fork")
        self.ready = ctx.Condition()
        self.done = ctx.RawValue("i", 0)
        self.shared = mmap.mmap(-1, SLOTS * 2 * cells * np.dtype(np.float32).itemsize)
        self.sums = np.ndarray((SLOTS, 2, cells), dtype=np.float32, buffer=self.shared)
        self.sums[0].fill(0)

    def advance(
        self, h: int, liquid: np.ndarray, warmest: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Publish a cumulative endpoint after all its inputs are ready."""
        if (
            h <= 0
            or liquid.shape != self.sums.shape[2:]
            or warmest.shape != liquid.shape
        ):
            raise ValueError("Invalid hour or snow arrays")
        if (
            not np.isfinite(liquid).all()
            or (liquid < 0).any()
            or not np.isfinite(warmest).all()
        ):
            raise ValueError("Invalid snowfall inputs")
        increment = liquid * snow_ratio(warmest)
        result = {}
        with self.ready:
            if not self.ready.wait_for(lambda: self.done.value >= h - 1, timeout=160):
                raise TimeoutError("Previous snowfall hour did not complete")
            if self.done.value != h - 1:
                raise ValueError("Duplicate snowfall hour")
            last = self.sums[(h - 1) % SLOTS]
            row = self.sums[h % SLOTS]
            np.add(last[0], liquid, out=row[0])
            np.add(last[1], increment, out=row[1])
            # Return independent arrays so later workers can reuse ring slots.
            result["snow_10to1_total"] = row[0] * 10
            result["kuchera_total"] = row[1].copy()
            for width in (6, 12, 24):
                if h < width:
                    continue
                earlier = self.sums[(h - width) % SLOTS]
                result[f"snow_10to1_{width}hr"] = (row[0] - earlier[0]) * 10
                result[f"kuchera_{width}hr"] = row[1] - earlier[1]
            self.done.value = h
            self.ready.notify_all()
        return result

    def update(
        self,
        h: int,
        fields: dict[str, np.ndarray],
        previous_wet: np.ndarray | None,
        warmest: np.ndarray,
    ) -> None:
        """Partition hourly QPF using the mean of wet-bulb endpoint snow shares."""
        if previous_wet is None:
            raise ValueError("Missing start of precipitation interval")
        first = snow_fraction((previous_wet - 32) / 1.8)
        last = snow_fraction((fields["wet_bulb_2m"] - 32) / 1.8)
        fraction = (first + last) * 0.5
        water = np.maximum(fields["precip"], 0.0)
        # A weak trace of expected QPF is present over much of the grid.
        # Suppress the percentage shading there, retaining all water in sums.
        fields["frozen_pct"] = np.where(water >= DISPLAY_INCHES, 100 * fraction, np.nan)
        fields.update(self.advance(h, water * fraction, warmest))
        if h >= 12:
            fields["snow10_12hr"] = np.maximum(fields["precip_12h"], 0.0) * 10
