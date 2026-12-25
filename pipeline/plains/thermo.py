"""Surface parcel and column diagnostics from FART's own forecast.

Units are hPa, degrees Celsius, knots and metres internally. Integrals end
at 200 hPa, the highest forecast level. These estimates inherit the limited
vertical and horizontal resolution of the sounding network.
"""

from __future__ import annotations

import numpy as np

from .columns import GRAVITY, PRESSURES, RD
from .layers import freezing, helicity

EPSILON = 0.621957
CP = RD * 3.5
KAPPA = RD / CP
LV = 2.50084e6
RV = 461.5231
TRIPLE = 273.16
HEAT_DIFFERENCE = 4219.4 - 1860.078
FEET = 3.280839895
K = 273.15


def saturation(temp_k: np.ndarray) -> np.ndarray:
    """Liquid-water vapor pressure (hPa), allowing latent heat to vary with temperature.

    Integrate Clausius-Clapeyron using the liquid and vapor heat capacities
    (Ambaum 2020). A profile may pass through very cold layers above 500 mb.
    """
    ratio = TRIPLE / temp_k
    return 6.112 * np.exp(
        (LV / (TRIPLE * RV)) * (1 - ratio) - (HEAT_DIFFERENCE / RV) * (ratio - 1 - np.log(ratio))
    )


def mixing(temp_k: np.ndarray, pressure: np.ndarray) -> np.ndarray:
    """Mixing ratio at saturation over water, in kg/kg."""
    vapor = saturation(temp_k)
    return EPSILON * vapor / np.maximum(pressure - vapor, 1.0)


def virtual(t: np.ndarray, w: np.ndarray) -> np.ndarray:
    return t * (1 + w / EPSILON) / (1 + w)


def slope(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Pseudoadiabatic dT/d(ln p). Condensate falls out of the lifted parcel."""
    w = LV * mixing(t, p)
    return (RD * t + w) / (CP + (LV * EPSILON / RD) * w / (t * t))


def ascent(t: np.ndarray, bottom: np.ndarray, top: np.ndarray) -> np.ndarray:
    """Fourth-order Runge–Kutta step between successive pressure surfaces."""
    delta = np.log(top / bottom)
    half = np.sqrt(top * bottom)
    a = slope(t, bottom)
    b = slope(t + 0.5 * delta * a, half)
    c = slope(t + 0.5 * delta * b, half)
    d = slope(t + delta * c, top)
    return t + (delta / 6.0) * (a + 2.0 * b + 2.0 * c + d)


def condensation(t: np.ndarray, dew: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bolton LCL approximation for a parcel that starts at the surface."""
    dew = np.minimum(dew, t)
    tl = 1 / (1 / (dew - 56.0) + np.log(t / dew) / 800.0) + 56.0
    pl = p * (tl / t) ** (1 / KAPPA)
    return tl, np.minimum(p, pl)


def wet_bulb(t_c: np.ndarray, d_c: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Normand's rule. Return the saturated parcel from its LCL to the starting pressure."""
    dew = np.minimum(t_c, d_c)
    parcel, pressure = condensation(t_c + K, dew + K, p)
    ratio = (p / pressure) ** 0.25
    for _ in range(4):
        next_p = pressure * ratio
        parcel = ascent(parcel, pressure, next_p)
        pressure = next_p
    return np.clip(parcel - K, dew, t_c)


def apparent(t: np.ndarray, humidity: np.ndarray, wind: np.ndarray) -> np.ndarray:
    """NWS wind chill and WPC heat index, in °F, with observed-style 10 m wind in mph."""
    v = np.maximum(wind, 0) ** 0.16
    chill = 35.74 + 0.6215 * t - 35.75 * v + 0.4275 * t * v
    r = humidity
    basic = 0.5 * (t + 0.5 * (t + 61 + 1.2 * (t - 68) + 0.094 * r))
    # Rothfusz polynomial, including low- and high-humidity adjustments.
    heat = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * r
        - 0.22475541 * t * r
        - 0.00683783 * t * t
        - 0.05481717 * r * r
        + 0.00122874 * t * t * r
        + 0.00085282 * t * r * r
        - 0.00000199 * t * t * r * r
    )
    dry = ((13 - r) / 4) * np.sqrt(np.maximum(0, 1 - np.abs(t - 95) / 17))
    heat -= np.where((r < 13) & (t >= 80) & (t <= 112), dry, 0)
    heat += np.where((r > 85) & (t >= 80) & (t <= 87), (r - 85) * (87 - t) / 50, 0)
    value = np.where((t <= 50) & (wind > 3), chill, np.where(basic >= 80, heat, t))
    return np.where(np.isfinite(t + r + wind), value, np.nan)


def shear(ground: np.ndarray, levels: np.ndarray, depth: int) -> np.ndarray:
    """Magnitude of the wind change between the surface and a specified height AGL."""
    heights = levels[..., 4]
    top = ground[:, 5:6] + depth
    found = heights >= top
    j = found.argmax(axis=1)
    i = np.arange(len(ground))
    upper = levels[i, j]
    lower = levels[i, np.maximum(j - 1, 0)]
    lower = np.where(((j == 0) | ~np.isfinite(lower[:, 4]))[:, None], ground[:, 1:], lower)
    r = np.clip((top[:, 0] - lower[:, 4]) / np.maximum(upper[:, 4] - lower[:, 4], 1.0), 0, 1)
    wind = lower[:, 2:4] + r[:, None] * (upper[:, 2:4] - lower[:, 2:4])
    return np.where(found.any(axis=1), np.hypot(*(wind - ground[:, 3:5]).T), np.nan)


def diagnostics(ground: np.ndarray, levels: np.ndarray, trace: bool = False) -> dict[str, np.ndarray]:
    """Integrate virtual-temperature buoyancy with fractional zero crossings.

    Use the first free-convection level at or above condensation and the
    highest equilibrium level. A parcel still buoyant at the top contributes
    only its energy through 200 hPa. Below-ground intervals have zero depth.
    """
    p0 = ground[:, 0]
    t0 = ground[:, 1] + K
    d0 = np.minimum(ground[:, 2] + K, t0)
    out = lift(p0, t0, d0, levels, ground_z=ground[:, 5], trace=trace)
    out.update(
        {
            "shear_01km": shear(ground, levels, 1000),
            "shear_03km": shear(ground, levels, 3000),
            "shear_06km": shear(ground, levels, 6000),
            "frzlvl": freezing(ground, levels),
            **helicity(ground, levels, trace),
        }
    )
    return out


def lift(
    p0: np.ndarray,
    t0: np.ndarray,
    d0: np.ndarray,
    levels: np.ndarray,
    ground_z: np.ndarray | None = None,
    trace: bool = False,
) -> dict[str, np.ndarray]:
    """Lift a parcel from its initial pressure and temperatures in kelvins."""
    w0 = mixing(d0, p0)
    tl, pl = condensation(t0, d0, p0)
    p, parcel, water = p0, t0, w0
    zeros = np.zeros_like(p0)
    work, lower_work, upper_work, column = (zeros.copy() for _ in range(4))
    out = {}
    low_work = np.full_like(p0, -np.inf)
    z = ground_z
    found = np.zeros(len(p0), dtype=bool)
    diff = zeros.copy()
    states = [t0 - K] if trace else None
    for i, pressure in enumerate(PRESSURES):
        above = pressure < p0
        new_p = np.where(above, pressure, p0)
        temp = np.where(above, levels[:, i, 0] + K, t0)
        dew = np.minimum(temp, np.where(above, levels[:, i, 1] + K, d0))
        new_water = mixing(dew, new_p)
        if ground_z is not None:
            column += 0.5 * (water + new_water) * (p - new_p)
        # Integrate the moist path only above the LCL, starting at the
        # condensation temperature when a layer contains the transition.
        moist = ascent(np.where(p > pl, tl, parcel), np.minimum(p, pl), np.minimum(new_p, pl))
        dry = t0 * (new_p / p0) ** KAPPA
        parcel = np.where(new_p >= pl, dry, moist)
        vapor = np.where(new_p >= pl, w0, mixing(parcel, new_p))
        new_diff = virtual(parcel, vapor) - virtual(temp, new_water)
        # Log-pressure distance increases upward. Use the exact integral
        # of the linearly changing buoyancy inside each layer.
        dx = np.log(p / new_p)
        change = new_diff - diff
        cross = (-diff / np.where(np.abs(change) > 1.0e-8, change, 1.0)).clip(0, 1)
        start = (np.log(p / pl) / np.maximum(dx, 1e-6)).clip(0, 1)
        left = np.maximum(start, np.where(diff <= 0, cross, 0.0))
        right = np.where(new_diff <= 0, cross, 1.0)
        positive = (new_p < pl) & (dx > 0) & ((diff > 0) | (new_diff > 0)) & (right > left)
        lo = work + RD * dx * left * (diff + 0.5 * left * change)
        hi = work + RD * dx * right * (diff + 0.5 * right * change)
        lower_work = np.where(positive & ~found, lo, lower_work)
        upper_work = np.where(positive, hi, upper_work)
        if ground_z is not None:
            # End the low-level integral exactly 3 km above local terrain,
            # accounting for layers intersecting that height or either zero.
            new_z = np.where(above, levels[:, i, 4], ground_z)
            cut = np.minimum(right, ((ground_z + 3000 - z) / np.maximum(new_z - z, 0.01)).clip(0, 1))
            top = work + RD * dx * cut * (diff + 0.5 * cut * change)
            low_work = np.where(positive & (cut > left), top, low_work)
            z = new_z
        found |= positive
        work += 0.5 * RD * dx * (diff + new_diff)
        if pressure == 500:
            out["lifted_index"] = temp - parcel
        if trace:
            states.append(parcel - K)
        water, p, diff = new_water, new_p, new_diff
    cape = np.maximum(upper_work - lower_work, 0.0)
    out.update(
        cape=cape,
        cin=np.where(cape > 0, np.minimum(lower_work, 0.0), 0.0),
    )
    if ground_z is not None:
        out["pwat"] = column * (100 / (GRAVITY * 25.4))
        out["cape_03km"] = np.maximum(low_work - lower_work, 0.0)
        out["lcl"] = np.maximum(0.0, t0 - tl) * (CP / GRAVITY) * FEET
    if trace:
        out.update(parcel=np.stack(states, axis=1), lcl_hpa=pl)
    return out
