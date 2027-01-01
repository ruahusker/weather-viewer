"""Private r37 Pacific reflectivity conditioning. Reuse r36c's trained V4 decoder."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def ocean_grid() -> np.ndarray:
    """Taper field changes within 30 km of protected land and the map edge."""
    from . import extended_grid as eg
    from .marine_interpolation import pacific_distance

    protected = np.zeros_like(eg.mask())
    protected[eg.INNER] = eg.core.mask()
    lon, lat = eg.grid()
    distance = pacific_distance(eg.mask(), eg.terrain(), protected, lon, lat)
    taper = np.minimum.reduce(
        [(51 - lat) / 2, (lat - 27) / 2, (lon + 141) / 3, (-115 - lon) / 2]
    )
    return np.clip(distance / 30.0, 0, 1) * taper.clip(0, 1)


def sample_ocean(ocean: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    from . import extended_grid as eg

    x, y = eg.transform().transform(lon, lat)
    row = np.floor((eg.TOP - y) / eg.SPACING)
    col = np.floor((x - eg.LEFT) / eg.SPACING)
    return map_coordinates(ocean, [row, col], order=0, mode="constant", cval=0)


def condition(cond: np.ndarray, weight: np.ndarray, lead: int) -> np.ndarray:
    """Condition echo formation on local lift and saturation before sampling.

    Channels follow build_cond_channels_v2 and extract_atmos_v2_physics.
    The native-grid derivatives are already in earth-relative coordinates.
    Both low-level moisture flux convergence and upper divergence support
    rising motion. A dry mid-level layer weakens the rain-rate anchor.
    Coefficients are a bounded hypothesis to test, not fitted parameters.
    """
    if cond.shape != (31, *weight.shape) or weight.ndim != 2:
        raise ValueError("Expected V4 channels and matching 2D ocean weights")
    out = cond.copy()
    if lead <= 0 or lead > 18 or not weight.any():
        return out
    wet, saturated = cond[14], cond[15]
    mfc = 0.55 * cond[20] + 0.45 * cond[22]
    lift = np.tanh(3.0 * mfc + 1.4 * cond[19] - 2.5 * cond[25] + 0.35 * cond[21])
    # A missing diagnostic bundle must leave the base forecast intact.
    valid = (cond[13:27] != 0).any(0) & np.isfinite(cond[13:27]).all(0)
    signal = 0.58 * lift + 0.48 * (saturated - 0.48) + 0.32 * (wet - 0.45)
    factor = 1.0 + weight.clip(0, 1) * valid * min(1.0, lead / 4.0) * gaussian_filter(
        np.where(valid, signal, 0.0), 3.0
    ).clip(-0.78, 0.32)
    mask = factor != 1.0
    out[5, mask] = (cond[5, mask] * factor[mask]).clip(0.0, 1.0)
    # Marshall-Palmer uses rate / probability. Update intensity as well as area.
    rate = np.expm1(3.0 * cond[6, mask])
    out[6, mask] = np.log1p(rate * factor[mask] ** 2).clip(0.0, np.log(81.0)) / 3.0
    return out


def combine(old: np.ndarray, new: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Keep the existing map exactly outside the test, including missing cells."""
    w = np.clip(weight, 0, 1)
    eligible = (w > 0) & np.isfinite(old) & np.isfinite(new)
    strength = np.maximum(old, 0) * (1 - w) + np.maximum(new, 0) * w
    return np.where(eligible, np.where(strength >= 5, strength, -32.0), old).astype(
        np.float32
    )
