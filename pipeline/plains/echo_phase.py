"""A conditional echo-type map for FART's short-range radar guidance.

Adapt the modified Bourgouin diagnostics of Birk et al. (2021), equations
1–9, to the reported levels of the local sounding. Scores can sum above 100.
Do not assign a type when two equally likely phases compete. These scores
are separate from the trained ASOS present-weather probabilities.
https://repository.library.noaa.gov/view/noaa/60066/noaa_60066_DS1.pdf
"""

from __future__ import annotations

import numpy as np

from .columns import GRAVITY, PRESSURES
from .layers import profile
from .thermo import K, saturation, wet_bulb


def ice_fraction(temperature: np.ndarray) -> np.ndarray:
    """Fraction with initial ice for a generating layer's coldest temperature."""
    t = np.clip(temperature.astype(np.float64), -15, -7)
    percent = np.polyval([-0.065, -3.1544, -56.414, -449.6, -1308.0], t)
    return np.where(
        t <= -15, 1.0, np.where(t >= -7, 0.0, np.clip(percent / 100, 0, 1))
    ).astype(np.float32)


def source(
    temperature: np.ndarray, dewpoint: np.ndarray, height: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Find contiguous moist layers deeper than 1 km below a major dry gap."""
    ice_pressure = np.where(
        temperature < 0,
        6.112 * np.exp(22.46 * temperature / (272.62 + temperature)),
        saturation(temperature + K),
    )
    moist = saturation(np.minimum(dewpoint, temperature) + K) > 0.75 * ice_pressure
    n, levels = temperature.shape
    top = np.full(n, -1, dtype=np.int16)
    cold = np.full(n, np.inf, np.float32)
    eligible = np.ones(n, bool)
    start = height[:, 0].copy()
    minimum = temperature[:, 0].copy()
    for j in range(1, levels):
        changed = moist[:, j] != moist[:, j - 1]
        start = np.where(changed, height[:, j], start)
        minimum = np.where(
            changed, temperature[:, j], np.minimum(minimum, temperature[:, j])
        )
        depth = height[:, j] - start
        eligible &= moist[:, j] | (depth <= 1500)
        use = eligible & moist[:, j] & (depth > 1000)
        cold[use] = np.minimum(cold[use], minimum[use])
        top[use] = j
    return top, ice_fraction(cold)


def energy(
    wet: np.ndarray, z: np.ndarray, top: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate wet-bulb energy, splitting linearly at every freezing crossing."""
    a, b = wet[:, :-1], wet[:, 1:]
    dz = np.maximum(0, np.diff(z, axis=1))
    valid = np.arange(a.shape[1]) < top[:, None]
    factor = valid * (0.5 * GRAVITY / K) * dz
    # At a sign change, the two triangular areas partition the segment.
    length = np.maximum(np.abs(a) + np.abs(b), 1e-6)
    positive = np.maximum(a, 0.0) + np.maximum(b, 0.0)
    negative = np.maximum(-a, 0.0) + np.maximum(-b, 0.0)
    melting = factor * positive**2 / length
    freezing = factor * negative**2 / length
    # Limit refreezing to cold layers below actual melting, excluding the
    # original cloud ice region above the highest melting layer.
    warm_aloft = np.maximum.accumulate((melting > 0)[:, ::-1], axis=1)[:, ::-1]
    below = np.column_stack((warm_aloft[:, 1:], np.zeros(len(wet), bool))) | (b > 0)
    refreeze = np.where(below, freezing, 0.0).sum(1)
    # Count both triangular edges of an elevated warm nose. The first
    # surface-warm to cold segment has no pre-existing cold layer beneath.
    colder = np.maximum.accumulate(freezing > 0, axis=1)
    lower_cold = np.column_stack((np.zeros(len(wet), bool), colder[:, :-1])) | (a < 0)
    elevated = np.where(lower_cold, melting, 0).sum(1)
    return melting.sum(1), refreeze, elevated


def dominant(
    surface: np.ndarray,
    ice: np.ndarray,
    melt: np.ndarray,
    refreeze: np.ndarray,
    elevated: np.ndarray,
) -> np.ndarray:
    """Rain, snow, pellets and freezing rain in the common WX palette order."""
    snow = ice * np.clip(1540 * np.exp(-0.29 * melt), 0, 100)
    pellets = ice * np.where(
        elevated > 0, np.clip(2.3 * refreeze - 42 * np.log1p(elevated) + 3, 0, 100), 0
    )
    liquid = np.clip(-2.1 * refreeze + 0.2 * melt + 458, 0, 100) * np.minimum(
        melt / 5, 1
    )
    liquid = (1 - ice) * 100 + ice * liquid
    scores = np.column_stack(
        (
            np.where(surface > 0, liquid, 0),
            snow,
            pellets,
            np.where(surface <= 0, liquid, 0),
        )
    )
    maximum = scores.max(1)
    unique = np.sum(scores == maximum[:, None], axis=1) == 1
    return np.where(unique & (maximum >= 50), scores.argmax(1), -1).astype(np.int8)


def classify(ground: np.ndarray, layers: np.ndarray, dbz: np.ndarray) -> np.ndarray:
    """Use the viewer's color bins for the radar intensity at typed echoes."""
    from ..config import PTYPE_BINS, PTYPE_DBZ_MIN, PTYPE_DBZ_STEP

    # Classify the same stored reflectivity the viewer uses at bin boundaries.
    dbz = np.rint(dbz * 100) / 100
    result = np.full(len(ground), np.nan, np.float32)
    use = np.flatnonzero(dbz >= PTYPE_DBZ_MIN)
    if not len(use):
        return result
    g, levels = ground[use], layers[use]
    t, d, z = (profile(g, levels, k) for k in (0, 1, 4))
    pressure = np.column_stack((g[:, 0], np.minimum(g[:, :1], PRESSURES)))
    z = np.maximum.accumulate(z, axis=1)
    top, ice = source(t, d, z)
    wet = wet_bulb(t, d, pressure)
    kind = dominant(wet[:, 0], ice, *energy(wet, z, top))
    keep = (top >= 0) & (kind >= 0)
    step = np.floor((dbz[use[keep]] - PTYPE_DBZ_MIN) / PTYPE_DBZ_STEP)
    result[use[keep]] = kind[keep] * PTYPE_BINS + step.clip(0, PTYPE_BINS - 1) + 0.5
    return result
