"""Geolocate raw NEXRAD Archive II reflectivity on FART's model grid.

Use the actual range and azimuth of each sweep. This file reads no Level III
products and needs no external analysis of winds, terrain or freezing levels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.ndimage import maximum_filter1d

from .domain import PROJECTED, grid, mask, terrain
from .grids import indices

LOG = logging.getLogger(__name__)
EARTH = 6371000.0
EFFECTIVE = EARTH * 4 / 3
MAX_DISTANCE = 190000
MIN_DISTANCE = 3750
NO_ECHO = -32.0


def beam(
    distance: np.ndarray, degrees: np.ndarray, altitude: float
) -> tuple[np.ndarray, np.ndarray]:
    """Slant range and MSL height from arc length, standard 4/3-earth refraction."""
    angle = np.deg2rad(np.asarray(degrees, dtype=np.float64))
    arc = distance.astype(np.float64) / EFFECTIVE
    norm = np.cos(angle + arc)
    slant = EFFECTIVE * np.sin(arc) / norm
    height = EFFECTIVE * (np.cos(angle) / norm - 1) + altitude
    return slant.astype(np.float32), height.astype(np.float32)


def rays(angles: np.ndarray, bearing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest radial including north wraparound. Reject azimuth holes."""
    order = np.argsort(angles)
    bins = angles[order]
    other = np.searchsorted(bins, bearing) % len(bins)
    left = np.abs((bins[other - 1] - bearing + 180) % 360 - 180)
    right = np.abs((bins[other] - bearing + 180) % 360 - 180)
    return order[np.where(right < left, other, other - 1)], np.minimum(
        left, right
    ) < 1.25


@lru_cache(maxsize=1)
def centers() -> tuple[np.ndarray, np.ndarray]:
    return tuple(np.radians(a) for a in grid())


def local(
    latitude: float, longitude: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Limit spherical calculations to cells within nominal volume coverage."""
    x, y = PROJECTED.transform().transform(longitude, latitude)
    row = int((PROJECTED.TOP - y) / PROJECTED.SPACING)
    col = int((x - PROJECTED.LEFT) / PROJECTED.SPACING)
    margin = int(MAX_DISTANCE / PROJECTED.SPACING * 1.2) + 2
    region = np.s_[
        max(0, row - margin) : max(0, row + margin + 1),
        max(0, col - margin) : max(0, col + margin + 1),
    ]
    lon, lat = (a[region].astype(np.float64) for a in centers())
    center = np.deg2rad(latitude)
    delta = lon - np.deg2rad(longitude)
    a = (
        np.sin((lat - center) * 0.5) ** 2
        + np.cos(center) * np.cos(lat) * np.sin(delta * 0.5) ** 2
    )
    distance = 2 * EARTH * np.arcsin(np.sqrt(a))
    use = mask()[region] & (distance >= MIN_DISTANCE) & (distance <= MAX_DISTANCE)
    bearing = (
        np.degrees(
            np.arctan2(
                np.sin(delta[use]) * np.cos(lat[use]),
                np.cos(center) * np.sin(lat[use])
                - np.sin(center) * np.cos(lat[use]) * np.cos(delta[use]),
            )
        )
        % 360
    )
    return (
        indices()[region][use],
        distance[use].astype(np.float32),
        bearing.astype(np.float32),
    )


def tilts(radar: Any) -> list[int]:
    """Prefer a dual-pol scan at each angle, avoiding split cuts and repeated low sweeps."""
    selected = []
    for i, scan in enumerate(radar.scan_info()):
        moments = scan["moments"]
        if "REF" not in moments or scan["nrays"] < 330:
            continue
        angles = radar.get_elevation_angles([i])
        elevation = float(np.median(angles))
        if not 0.05 <= elevation <= 22 or np.ptp(angles) > 0.6:
            continue
        selected.append((elevation, "RHO" in moments, i))
    chosen = []
    for angle, dual, i in sorted(selected):
        if chosen and angle - chosen[-1][0] < 0.22:
            if (dual, i) > chosen[-1][1:]:
                chosen[-1] = (angle, dual, i)
        else:
            chosen.append((angle, dual, i))
    return [i for _, _, i in chosen]


def reflectivity(radar: Any, i: int, size: int, dual: bool) -> np.ndarray:
    """Quality-control signal, preserving strong hail returns at low correlation."""
    values = (
        radar.get_data("REF", size, [i]).filled(NO_ECHO).astype(np.float32, copy=False)
    )
    # Filtering acts in native 250 m range gates before gridding at 3 km.
    if dual:
        rho = radar.get_data("RHO", size, [i]).filled(1.0)
        values[(rho < 0.78) & (values < 50)] = NO_ECHO
    values[(values < -32) | (values > 85)] = np.nan
    return maximum_filter1d(values, 5, axis=1, mode="nearest")


@dataclass
class SweepStack:
    """One station's beam samples. First axis is height, second axis is location."""

    ids: np.ndarray
    distance: np.ndarray
    z: np.ndarray
    dbz: np.ndarray
    meta: dict


def sample(radar: Any, meta: dict) -> SweepStack | None:
    """Locate a complete scan, excluding samples below the local ground."""
    ids, distance, bearing = local(meta["lat"], meta["lon"])
    levels = tilts(radar)
    if not len(ids) or len(levels) < 3:
        return None
    topography = terrain()[mask()][ids]
    shape = (len(levels), len(ids))
    dbz = np.full(shape, np.nan, np.float32)
    z = np.empty(shape, np.float32)
    scans = radar.scan_info()
    for j, i in enumerate(levels):
        angles = radar.get_azimuth_angles([i])
        rows, good = rays(angles, bearing)
        elevation = radar.get_elevation_angles([i])[rows]
        slant, z[j] = beam(distance, elevation, meta["z"])
        ranges = radar.get_range(i, "REF")
        if len(ranges) < 2 or np.any(np.diff(ranges) <= 0):
            continue
        gate = np.rint((slant - ranges[0]) / (ranges[1] - ranges[0])).astype(int)
        good &= (gate >= 0) & (gate < len(ranges)) & (z[j] > topography)
        dual = "RHO" in scans[i]["moments"]
        size = min(len(ranges), int(gate.max()) + 4)
        data = reflectivity(radar, i, size, dual)
        dbz[j, good] = data[rows[good], gate[good]]
    return SweepStack(ids, distance, z, dbz, {**meta, "tilts": len(levels)})


class Volumes:
    """Receive the same validated Level II objects as the Doppler wind calculation."""

    def __init__(self, cutoff: datetime) -> None:
        self.cutoff = cutoff
        self.sites: dict[str, SweepStack] = {}

    def collect(self, site: str, radar: Any, meta: dict) -> None:
        start, end = (datetime.fromisoformat(meta[k]) for k in ("start", "end"))
        if not (
            start < end <= self.cutoff
            and 450 <= (self.cutoff - start).total_seconds() <= 1200
        ):
            return
        if site in self.sites or not (
            19 < meta["lat"] < 55 and -130 < meta["lon"] < -65
        ):
            return
        try:
            stack = sample(radar, meta)
        except (ValueError, TypeError, IndexError, KeyError, OSError, EOFError) as exc:
            LOG.warning("No usable reflectivity volume at %s: %s", site, exc)
            return
        if stack is not None:
            self.sites[site] = stack
