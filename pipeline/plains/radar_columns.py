"""Short-range guidance from observed multi-elevation radar columns.

The echo top is the highest 18 dBZ crossing above local ground. VIL uses
the layer-mean linear reflectivity factor (56 dBZ cap). The hail estimate
uses the original Witt et al. SHI conversion and FART's own 0 and -20 C
heights at analysis time. No existing radar products are used as input.

https://www.weather.gov/media/mdl/StumpfHAIL2004.pdf
https://repository.library.noaa.gov/view/noaa/6653/noaa_6653_DS1.pdf
https://journals.ametsoc.org/view/journals/mwre/150/10/MWR-D-21-0329.1.xml
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter

from .domain import mask
from .motion import STEP_MINUTES, Nowcast, positions, project
from .sensors import CORE, PAD, domestic_coverage
from .volume import NO_ECHO, SweepStack, Volumes

ECHO_FIELDS = ("reflectivity", "refl_1km")
METRICS = (*ECHO_FIELDS, "echo_tops", "vil", "hail")
TOP_DBZ = 18.0
FEET = 1 / 0.3048


def melting_levels(
    ground: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Highest downward temperature crossings in metres MSL, including inversions."""
    z0 = ground[:, 5]
    z = np.column_stack((z0, upper[..., 4]))
    t = np.column_stack((ground[:, 1], upper[..., 0]))
    above = np.column_stack((np.ones(len(z), bool), upper[..., 4] > z0[:, None]))
    index = np.arange(len(t))

    def crossing(target: float) -> np.ndarray:
        # Find the uppermost contiguous transition from warm to cold. Replace
        # underground anchors with the surface so they cannot create a layer.
        x = np.where(above, t, t[:, :1]) - target
        heights = np.where(above, z, z0[:, None])
        warm = x > 0
        k = len(x[0]) - 1 - warm[:, ::-1].argmax(axis=1)
        j = np.minimum(k + 1, len(x[0]) - 1)
        weight = x[index, k] / np.maximum(x[index, k] - x[index, j], 1e-5)
        value = heights[index, k] + weight.clip(0, 1) * (
            heights[index, j] - heights[index, k]
        )
        return np.where(warm[:, -1], np.nan, np.where(warm.any(axis=1), value, z0))

    return crossing(0), crossing(-20)


def linear_z(dbz: np.ndarray) -> np.ndarray:
    return np.where(dbz <= NO_ECHO, 0.0, 10.0 ** (0.1 * dbz))


def at_km(column: SweepStack, height: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Interpolate bracketing beams in linear Z. A single beam must intersect 1 km."""
    dbz = column.dbz
    ok = np.isfinite(dbz) & (height > 0)
    gap = height - 1000
    row = np.arange(len(column.ids))
    above = np.where(ok & (gap >= 0), gap, np.inf)
    below = np.where(ok & (gap <= 0), -gap, np.inf)
    j, k = above.argmin(0), below.argmin(0)
    upper, lower = above[j, row], below[k, row]
    bracket = (upper + lower) <= 2000
    # Half-power footprint from the WSR-88D's approximately one-degree beam.
    tolerance = column.distance * np.tan(np.deg2rad(0.475))
    index = np.where(upper < lower, j, k)
    estimate = np.where(np.minimum(upper, lower) <= tolerance, dbz[index, row], np.nan)
    r = row[bracket]
    weight = lower[r] / np.maximum(upper[r] + lower[r], 1e-6)
    mean = signal[k[r], r] * (1 - weight) + signal[j[r], r] * weight
    estimate[r] = np.maximum(NO_ECHO, 10 * np.log10(mean.clip(1e-5)))
    return estimate.astype(np.float32)


def metrics(
    column: SweepStack, terrain: np.ndarray, freezing: np.ndarray, cold: np.ndarray
) -> dict[str, np.ndarray]:
    """Compute diagnostics separately at each radar before combining radars."""
    z = column.z
    height = z - terrain
    dbz = column.dbz
    good = np.isfinite(dbz) & (height > 0)
    samples = good.sum(0)
    base = np.min(np.where(good, height, np.inf), axis=0)
    ceiling = np.max(np.where(good, height, -np.inf), axis=0)
    source = (samples >= 2) & (base <= 4500)
    deep = source & (samples >= 3) & (ceiling >= 3000)
    peak = np.max(np.where(good, dbz, -np.inf), axis=0)
    # Interpolate a crossing only between actual adjacent, ordered beams.
    # Over a cone of silence the highest measured return is a lower bound.
    visible = good & (dbz >= TOP_DBZ)
    top = np.max(np.where(visible, height, 0.0), axis=0)
    dz = np.diff(z, axis=0)
    adjacent = good[1:] & good[:-1] & (dz > 0) & (dz <= 5000)
    crosses = adjacent & visible[:-1] & ~visible[1:]
    fraction = (dbz[:-1] - TOP_DBZ) / np.maximum(dbz[:-1] - dbz[1:], 1e-4)
    crossings = height[:-1] + fraction.clip(0, 1) * dz
    top = np.maximum(top, np.max(np.where(crosses, crossings, 0), axis=0))

    signal = linear_z(dbz)
    mean = np.minimum((signal[:-1] + signal[1:]) * 0.5, 10**5.6)
    integral = 3.44e-6 * mean ** (4 / 7) * dz
    liquid = np.where(adjacent, integral, 0.0).sum(axis=0)

    # Severe hail index. Taper kinetic energy between 40 and 50 dBZ and
    # thermal weight from the highest freezing level to the -20 degree level.
    thermal = np.clip((z - freezing) / np.maximum(cold - freezing, 1.0), 0, 1)
    weight = np.clip((dbz - 40) / 10, 0, 1)
    energy = 5.0e-6 * 10 ** (0.084 * dbz) * weight * thermal
    shi = 0.1 * np.where(adjacent, (energy[:-1] + energy[1:]) * 0.5 * dz, 0).sum(0)
    # 2.54 * sqrt(SHI) mm converted to inches.
    hail = 0.1 * np.sqrt(shi)
    return {
        "reflectivity": np.where(source, peak, np.nan),
        "refl_1km": at_km(column, height, signal),
        "echo_tops": np.where(deep, top * FEET, np.nan),
        "vil": np.where(deep, liquid, np.nan),
        "hail": np.where(deep & (ceiling + terrain > freezing), hail, np.nan),
    }


def mosaic(
    volumes: Volumes, ground: np.ndarray, upper: np.ndarray
) -> dict[str, np.ndarray]:
    """Use the highest valid estimate in overlaps. Leave unsampled cells missing."""
    freezing, cold = melting_levels(ground, upper)
    result = {k: np.full(len(ground), np.nan, np.float32) for k in METRICS}
    for column in volumes.sites.values():
        i = column.ids
        values = metrics(column, ground[i, 5], freezing[i], cold[i])
        for name, v in values.items():
            result[name][i] = np.fmax(result[name][i], v)
    # Remove isolated nonmeteorological returns. Do not turn unobserved
    # locations into measurements of zero or overwrite an unsampled beam.
    for k in ECHO_FIELDS:
        support = np.zeros(mask().shape, np.float32)
        support[mask()] = result[k] >= 5
        nearby = uniform_filter(support, 3, mode="constant")[mask()] >= 2.5 / 9
        isolated = ~nearby & np.isfinite(result[k])
        result[k][isolated] = NO_ECHO
        if k == "reflectivity":
            for key in ("echo_tops", "vil", "hail"):
                result[key][isolated & np.isfinite(result[key])] = 0
    return result


@dataclass
class RadarColumns:
    """Use radar motion measured from two successive FART base sweeps."""

    data: dict[str, np.ndarray]
    coverage: dict[str, dict[str, float]]

    def fields(self, h: int, motion: Nowcast) -> dict[str, np.ndarray]:
        if h < 0 or h > 3 or (h and motion.radar is None):
            return {}
        out = {}
        coverage = {}
        if h:
            position = positions(motion.radar, h * (60 / STEP_MINUTES))
            known = np.isfinite(motion.previous.dbz[CORE]) & np.isfinite(
                motion.latest.dbz[CORE]
            )
        for name, values in self.data.items():
            field = values
            if h:
                src = np.full(mask().shape, np.nan, np.float32)
                src[mask()] = values
                src[~known] = np.nan
                data = np.pad(src, PAD, constant_values=np.nan)
                field = project(data, position, name in ECHO_FIELDS)[CORE][mask()]
            coverage[name] = round(domestic_coverage(field), 5)
            if coverage[name] >= 0.20:
                out[name] = field
        self.coverage[str(h)] = coverage
        return out
