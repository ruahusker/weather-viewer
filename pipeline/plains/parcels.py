"""Starting states for buoyancy calculations on observed or predicted columns.

All layers are relative to the local surface or a stated pressure. Neither
the station pressure adjustment nor the parcel choice uses outside analyses.
"""

from __future__ import annotations

import numpy as np

from .columns import PRESSURES, RD
from .thermo import (
    EPSILON,
    KAPPA,
    K,
    ascent,
    condensation,
    lift,
    mixing,
    virtual,
    wet_bulb,
)


def equivalent(p: np.ndarray, t: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Bolton equivalent potential temperature (all temperatures in kelvins)."""
    r = mixing(d, p)
    vapor = p * r / (EPSILON + r)
    lcl, _ = condensation(t, d, p)
    dry = t * (1000 / (p - vapor)) ** KAPPA * (t / lcl) ** (0.28 * r)
    return dry * np.exp(r * (1 + 0.448 * r) * (3036 / lcl - 1.78))


def starters(ground: np.ndarray, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lowest 100 mb mix, maximum theta-e in 300 mb, and 700–500 mb minimum."""
    p0 = ground[:, 0]
    temp = ground[:, 1] + K
    dew = np.minimum(temp, ground[:, 2] + K)
    p = p0
    theta = temp * (1000 / p0) ** KAPPA
    water = mixing(dew, p0)
    sum_theta = np.zeros_like(temp)
    sum_water = np.zeros_like(temp)
    peak = equivalent(p, temp, dew)
    lowest = np.full_like(peak, np.inf)
    unstable = np.column_stack([p0, temp, dew])
    down = np.full_like(unstable, np.nan)
    for j, pressure in enumerate(PRESSURES):
        if pressure < 400:
            break
        above = pressure < p0
        new_p = np.minimum(pressure, p0)
        t = np.where(above, levels[:, j, 0] + K, temp)
        d = np.minimum(t, np.where(above, levels[:, j, 1] + K, dew))
        e = equivalent(new_p, t, d)
        # A tie keeps the lower level, including the surface.
        use = above & (pressure >= p0 - 300) & (e > peak)
        peak = np.where(use, e, peak)
        unstable[use, 0] = pressure
        unstable[use, 1] = t[use]
        unstable[use, 2] = d[use]
        if 500 <= pressure <= 700:
            use = above & (e < lowest)
            lowest = np.where(use, e, lowest)
            down[use, 0] = pressure
            down[use, 1] = t[use]
            down[use, 2] = d[use]
        # Pressure-weighted trapezoids with a fractional final interval.
        if pressure >= 600:
            next_theta = t * (1000 / new_p) ** KAPPA
            next_water = mixing(d, new_p)
            delta = np.maximum(0, p - np.maximum(new_p, p0 - 100))
            portion = 0.5 * delta / np.maximum(0.001, p - new_p)
            sum_theta += np.where(delta > 0, delta * (theta + portion * (next_theta - theta)), 0.0)
            sum_water += np.where(delta > 0, delta * (water + portion * (next_water - water)), 0.0)
            p, theta, water = new_p, next_theta, next_water
    mixed_t = (sum_theta / 100) * (p0 / 1000) ** KAPPA
    r = sum_water / 100
    log_vapor = np.log(np.maximum(0.000001, p0 * r / (EPSILON + r)) / 6.112)
    mixed_d = K + 243.5 * log_vapor / (17.67 - log_vapor)
    mixed = np.column_stack([p0, mixed_t, np.minimum(mixed_t, mixed_d)])
    return mixed, unstable, down


def downward(ground: np.ndarray, levels: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Negative buoyancy available to a saturated parcel descending to ground."""
    p, t, d = origin.T
    parcel = wet_bulb(t - K, d - K, p) + K
    energy = np.zeros_like(p)
    difference = virtual(t, mixing(d, p)) - virtual(parcel, mixing(parcel, p))
    for i in range(int(np.flatnonzero(PRESSURES == 500)[0]) - 1, -2, -1):
        if i >= 0:
            pressure = PRESSURES[i]
            above = pressure < ground[:, 0]
            new_p = np.where(above, np.maximum(pressure, p), p)
            temp = levels[:, i, 0] + K
            dew = np.minimum(temp, levels[:, i, 1] + K)
        else:
            new_p = ground[:, 0]
            temp = ground[:, 1] + K
            dew = np.minimum(temp, ground[:, 2] + K)
        parcel = ascent(parcel, p, new_p)
        diff = virtual(temp, mixing(dew, new_p)) - virtual(parcel, mixing(parcel, new_p))
        diff = np.where(new_p > p, diff, difference)
        energy += 0.5 * RD * np.log(new_p / p) * (difference + diff)
        difference, p = diff, new_p
    return np.maximum(0.0, energy)


def extended(ground: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Replace the lowest 100 mb with the mixed parcel at its starting pressure.

    Subdivide the long first integration step using log-pressure interpolation
    between that parcel and the first level above the mixed layer. A single
    step can lose the inhibition or miss a shallow positive buoyancy layer.
    """
    mixed, unstable, down = starters(ground, levels)
    # Keep each pressure and variable contiguous across all the columns,
    # matching the order in which lift consumes the mixed layer.
    p0 = ground[:, 0]
    first = np.argmax(PRESSURES[:, None] < p0 - 100, axis=0)
    upper = levels[np.arange(len(first)), first, :2].T
    ratio = np.log(p0 / PRESSURES[:, None]) / np.log(p0 / PRESSURES[first])
    start = mixed[:, 1:3].T - K
    sub = start + ratio[:, None, :] * (upper - start)
    environment = np.where(
        PRESSURES[:, None, None] >= p0 - 100, sub, levels[:, :, :2].transpose(1, 2, 0)
    )
    ml = lift(*mixed.T, environment.transpose(2, 0, 1))
    mu = lift(*unstable.T, levels)
    return {
        "mlcape": ml["cape"],
        "mlcin": ml["cin"],
        "mucape": mu["cape"],
        "mucin": mu["cin"],
        "dcape": downward(ground, levels, down),
    }
