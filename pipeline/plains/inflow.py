"""Effective storm-relative helicity from forecast soundings.

Follow Thompson et al. (2007) and the SHARPpy most-unstable parcel screen.
Use the first contiguous layer with CAPE >= 100 J/kg and CIN > -250 J/kg.
Endpoints are the first and last qualifying sampled parcel origins.
https://www.atmos.albany.edu/daes/atmclasses/atm401/spring_2016/ppts_pdfs/Thompson_et_al_2007.pdf
https://sharppy.github.io/SHARPpy/_modules/sharppy/sharptab/params.html#effective_inflow_layer
"""

from __future__ import annotations

import numpy as np

from .columns import PRESSURES
from .layers import MPS_PER_KNOT, helicity, profile
from .thermo import K, lift


def qualifies(cape: np.ndarray, cin: np.ndarray) -> np.ndarray:
    return (cape >= 100.0) & (cin > -250.0)


def bounds(valid: np.ndarray, above: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Locate a single contiguous layer, skipping below-ground levels."""
    if valid.shape != above.shape or valid.ndim != 2:
        raise ValueError("Mismatched effective inflow layers")
    good = valid & above
    # A disjoint elevated layer may never extend the first one.
    active = good.cumsum(axis=1) > 0
    ended = np.maximum.accumulate(active & above & ~good, axis=1)
    active = good & ~ended
    ix = np.arange(active.shape[1])
    return active.argmax(axis=1), np.max(np.where(active, ix, 0), axis=1)


def integrate(
    ground: np.ndarray, levels: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """Signed line integral of the storm-relative wind in the inflow layer."""
    if ((low < 0) | (high < low) | (high > len(PRESSURES))).any():
        raise ValueError("Invalid inflow endpoints")
    storm = helicity(ground, levels, trace=True)
    u = (profile(ground, levels, 2) - storm["right_u_kt"][:, None]) * MPS_PER_KNOT
    v = (profile(ground, levels, 3) - storm["right_v_kt"][:, None]) * MPS_PER_KNOT
    srh = u[:, 1:] * v[:, :-1] - u[:, :-1] * v[:, 1:]
    indices = np.arange(len(PRESSURES))
    return np.where((indices >= low[:, None]) & (indices < high[:, None]), srh, 0).sum(
        1
    )


def sampled(
    ground: np.ndarray, levels: np.ndarray, surface: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lift from successive origins with the sounding viewer parcel integrator."""
    above = np.column_stack((np.ones(len(ground), bool), PRESSURES < ground[:, :1]))
    good = np.zeros_like(above)
    good[:, 0] = surface
    # Stop after the first qualifying layer closes. Batch four origins to
    # amortize the pressure loop. The top level has no layer above it for CAPE.
    active = np.ones(len(ground), bool)
    seen = surface.copy()
    for i in range(0, len(PRESSURES) - 1, 4):
        stop = min(i + 4, len(PRESSURES) - 1)
        block = slice(i + 1, stop + 1)
        rows, cols = np.where(above[:, block] & active[:, None])
        for j in range(0, len(rows), 8192):
            r = rows[j : j + 8192]
            c = cols[j : j + 8192] + i
            temperature = levels[r, c, 0] + K
            dewpoint = np.minimum(temperature, levels[r, c, 1] + K)
            result = lift(PRESSURES[c], temperature, dewpoint, levels[r, :, :2])
            good[r, c + 1] = qualifies(result["cape"], result["cin"])
        for k in range(i + 1, stop + 1):
            seen |= good[:, k]
            active &= ~(seen & above[:, k] & ~good[:, k])
        if not active.any():
            break
    return bounds(good, above)


def effective(
    ground: np.ndarray, levels: np.ndarray, fields: dict[str, np.ndarray]
) -> np.ndarray:
    """Zero contribution when no effective layer spans at least two levels."""
    result = np.zeros(len(ground), np.float32)
    rows = np.flatnonzero(qualifies(fields["mucape"], fields["mucin"]))
    if len(rows):
        g = ground[rows]
        x = levels[rows]
        low, high = sampled(g, x, qualifies(fields["cape"][rows], fields["cin"][rows]))
        use = high > low
        if use.any():
            result[rows[use]] = integrate(g[use], x[use], low[use], high[use])
    return result
