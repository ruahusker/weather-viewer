"""Test buoy forecasts offshore with explicit limits on where they may apply.

The caller supplies projected kilometer coordinates and distance to land. Both
land and the original verification area must have zero distance. The function
returns a new array and has no publisher or forecast data dependencies.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def pacific_distance(active: np.ndarray, elevation: np.ndarray, protected: np.ndarray,
                     longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Kilometers inside connected Pacific water, with zero influence on land.

    Retain the actual verification footprint. The rectangular bounding box
    includes coastal water and is unsuitable as a land mask.
    """
    from scipy.ndimage import distance_transform_edt, label

    water = active & ~protected & (elevation == 0) & (longitude < -114) & (latitude > 24)
    labels, _ = label(water)
    seeds = water & (longitude < -124) & (latitude > 32) & (latitude < 38)
    if not seeds.any():
        return np.zeros(active.shape, np.float32)
    ocean = labels == np.bincount(labels[seeds]).argmax()
    return (distance_transform_edt(ocean) * 3.0).astype(np.float32)


def _ramp(fraction: np.ndarray) -> np.ndarray:
    t = np.clip(fraction, 0, 1)
    return t * t * (3 - 2 * t)


def _kernel(distance: np.ndarray, radius: float) -> np.ndarray:
    """Matérn covariance with a length scale in km."""
    r = distance * (np.sqrt(3) / radius)
    return (1 + r) * np.exp(-r)


def _estimate(
    sites: np.ndarray,
    reports: np.ndarray,
    cells: np.ndarray,
    coast: np.ndarray,
    radius: float,
    result: np.ndarray,
) -> None:
    """Ordinary kriging with a small nugget and a smooth return to the background."""
    n = len(sites)
    if n < 3:
        return
    gram = np.ones((n + 1, n + 1))
    gram[-1, -1] = 0
    gram[:-1, :-1] = _kernel(cdist(sites, sites), radius) + 0.025 * np.eye(n)
    rhs = np.vstack((reports, np.zeros((1, reports.shape[1]))))
    coeff = np.linalg.solve(gram, rhs)
    lower = reports.min(axis=0)
    upper = reports.max(axis=0)
    for i in range(0, len(cells), 16384):
        take = slice(i, i + 16384)
        distance = cdist(cells[take], sites)
        weight = _ramp(coast[take] / 45) * _ramp((500 - distance.min(axis=1)) / 275)
        ix = weight > 0
        if not ix.any():
            continue
        predicted = _kernel(distance[ix], radius) @ coeff[:-1] + coeff[-1]
        # Do not invent a deeper storm center than the available predictions.
        predicted = np.clip(predicted, lower, upper)
        if reports.shape[1] == 2:
            speed = np.linalg.norm(predicted, axis=1)
            bound = np.max(np.linalg.norm(reports, axis=1))
            predicted *= np.minimum(1, bound / np.maximum(speed, 1e-9))[:, None]
        block = result[take]
        block[ix] += weight[ix, None] * (predicted - block[ix])


def offshore(
    stations_km: np.ndarray,
    forecast: np.ndarray,
    cells_km: np.ndarray,
    distance_to_land_km: np.ndarray,
    background: np.ndarray,
    *,
    pressure_radius_km: float = 270.0,
) -> np.ndarray:
    """Interpolate pressure (hPa) and wind components (m/s) at one forecast hour.

    A station with no pressure can still supply a wind vector and vice versa.
    The background remains unchanged if fewer than three sites report a field.
    A longer pressure correlation length changes the spatial weights only.
    Wind weights, the 500 km limit and the coast transition remain fixed.
    """
    if (
        stations_km.shape != (len(forecast), 2)
        or forecast.shape != (len(stations_km), 3)
        or cells_km.shape != (len(background), 2)
        or background.shape != (len(cells_km), 3)
        or distance_to_land_km.shape != (len(cells_km),)
        or np.any(distance_to_land_km < 0)
        or not np.isfinite(pressure_radius_km)
        or pressure_radius_km <= 0
        or not all(np.isfinite(x).all() for x in (stations_km, cells_km, distance_to_land_km))
        or not np.issubdtype(background.dtype, np.floating)
        or np.isinf(background).any()
        or len(np.unique(stations_km, axis=0)) != len(stations_km)
    ):
        raise ValueError("Invalid offshore grid or station coordinates")
    result = background.copy()
    p = forecast[:, 0]
    wind = forecast[:, 1:]
    good_p = np.isfinite(p) & (p >= 900) & (p <= 1060)
    good_wind = np.isfinite(wind).all(axis=1) & (np.hypot(*wind.T) <= 65.001)
    for keep, cols, radius in (
        (good_p, slice(0, 1), pressure_radius_km),
        (good_wind, slice(1, 3), 160),
    ):
        _estimate(
            stations_km[keep], forecast[keep, cols], cells_km,
            distance_to_land_km, radius, result[:, cols],
        )
    return result
