"""Low-level wind and freezing diagnostics computed from one forecast sounding.

Height is above the local terrain. Each measurement or forecast anchor is a
point on the hodograph, including the surface wind. No storm tracks, motion
vectors, or environmental values are read from external analyses.
"""

from __future__ import annotations

import numpy as np

from .columns import PRESSURES

MPS_PER_KNOT = 1852 / 3600
FEET_PER_METRE = 1 / 0.3048


def profile(ground: np.ndarray, levels: np.ndarray, field: int) -> np.ndarray:
    """Prefix the surface value and give below-ground intervals zero depth."""
    start = ground[:, field + 1 : field + 2]
    return np.column_stack((start, np.where(PRESSURES < ground[:, :1], levels[..., field], start)))


def freezing(ground: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """First 0°C crossing from the ground up, feet AGL. Ignore elevated warm layers."""
    t = profile(ground, levels, 0)
    z = profile(ground, levels, 4) - ground[:, 5:6]
    cold = t <= 0
    i = np.arange(len(t))
    j = cold.argmax(axis=1)
    k = np.maximum(j - 1, 0)
    frac = t[i, k] / np.maximum(t[i, k] - t[i, j], 1e-5)
    crossing = z[i, k] + (z[i, j] - z[i, k]) * frac.clip(0, 1)
    missing = (~np.isfinite(t + z)).cumsum(axis=1)[i, j] > 0
    return np.where(cold.any(axis=1) & ~missing, crossing * FEET_PER_METRE, np.nan)


def integrate(x: np.ndarray) -> np.ndarray:
    return np.column_stack((np.zeros(len(x), dtype=x.dtype), x.cumsum(axis=1)))


def helicity(ground: np.ndarray, levels: np.ndarray, trace: bool = False) -> dict[str, np.ndarray]:
    """Bunkers right mover and signed hodograph area in two layers.

    Integrate wind with respect to pressure with interpolated boundaries,
    using the 0–500 m and 5500–6000 m winds to find the shear direction.
    In the degenerate zero-shear limit use the layer mean. Use linear
    height interpolation for partial segments in the SRH integral itself.
    """
    z = profile(ground, levels, 4) - ground[:, 5:6]
    p = np.column_stack((ground[:, 0], np.minimum(ground[:, :1], PRESSURES)))
    u, v = (profile(ground, levels, k) * MPS_PER_KNOT for k in (2, 3))
    i = np.arange(len(p))
    top = np.array([500, 1000, 3000, 5500, 6000])
    j = np.stack([(z >= h).argmax(axis=1) for h in top])
    k = np.maximum(j - 1, 0)
    f = np.clip((top[:, None] - z[i, k]) / np.maximum(z[i, j] - z[i, k], 0.01), 0, 1)
    pt = p[i, k] + f * (p[i, j] - p[i, k])
    partial = 0.5 * (p[i, k] - pt)
    dp = 0.5 * (p[:, :-1] - p[:, 1:])
    log_f = np.log(p[i, k] / pt) / np.maximum(np.log(p[i, k] / p[i, j]), 1e-7)

    def means(wind: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        area = integrate(dp * (wind[:, :-1] + wind[:, 1:]))
        edge = wind[i, k] + log_f * (wind[i, j] - wind[i, k])
        total = area[i, k] + partial * (wind[i, k] + edge)
        averages = total / np.maximum(p[:, 0] - pt, 0.01)
        head = (total[-1] - total[-2]) / np.maximum(pt[-2] - pt[-1], 0.01)
        return averages[-1], head - averages[0]

    um, du = means(u)
    vm, dv = means(v)
    length = np.hypot(du, dv)
    deviation = np.where(length > 1e-4, 7.5 / length.clip(1e-4), 0)
    cu = um + dv * deviation
    cv = vm - du * deviation
    segment = u[:, 1:] * v[:, :-1] - u[:, :-1] * v[:, 1:]
    area = integrate(segment)
    ok = (j[-1] > 0) & np.isfinite(cu + cv)
    result = {}
    for n, name in ((1, "srh_01km"), (2, "srh_03km")):
        a, b, frac = k[n], j[n], f[n]
        end_u = u[i, a] + frac * (u[i, b] - u[i, a])
        end_v = v[i, a] + frac * (v[i, b] - v[i, a])
        raw = area[i, a] + frac * (area[i, b] - area[i, a])
        srh = raw - cv * (end_u - u[:, 0]) + cu * (end_v - v[:, 0])
        result[name] = np.where(ok & (b > 0), srh, np.nan)
    if trace:
        result["right_u_kt"] = np.where(ok, cu / MPS_PER_KNOT, np.nan)
        result["right_v_kt"] = np.where(ok, cv / MPS_PER_KNOT, np.nan)
    return result
