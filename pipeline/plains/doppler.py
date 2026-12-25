"""Bounded, local wind corrections based on measured radial velocities.

Estimate horizontal winds at the heights of our pressure maps and compare
them with our time-zero field at each radar. Spread only the departures.
Retain a single set of spatial adjustments and small lead-dependent gains
so plotted profiles and pressure-level maps use exactly the same winds.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .archive import catalog
from .coverage import NATIONAL
from .doppler_data import read
from .doppler_fit import at_height, fit
from .interpolation import matrix, xy
from .products import direction
from .records import coordinates
from .sensors import RADARS, radar_files

if TYPE_CHECKING:
    from .volume import SweepStack, Volumes

LOG = logging.getLogger(__name__)
SITES = (
    "KARX",
    "KDDC",
    "KDMX",
    "KDVN",
    "KEAX",
    "KFSD",
    "KGLD",
    "KICT",
    "KLNX",
    "KLSX",
    "KOAX",
    "KSGF",
    "KTWX",
    "KUEX",
)
if NATIONAL:
    SITES = tuple(RADARS)
VERSION = 1
LIMIT = 16.0
MAX_GAIN = 0.7
RADIUS = 60.0
LEVELS = (925, 850, 700)
LAST = 6


def observe(
    now: datetime, volumes: Volumes | None = None, *, velocity_data: bool = True
) -> tuple[list[dict], np.ndarray]:
    """Use the same complete volume criteria as the archive."""
    workers = int(os.environ.get("WX_PLAINS_RADAR_WORKERS", "1"))
    if not 1 <= workers <= 3:
        raise ValueError("Use one to three radar workers")
    if (workers == 1 or not velocity_data or volumes is None or volumes.sites
            or "fork" not in multiprocessing.get_all_start_methods()):
        return _observe_sites(SITES, now, volumes, velocity_data)
    # Each task returns only a compact sampled sweep and the accepted wind
    # profile. Apply in site order, independent of which radar finished first.
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as pool:
            decoded = list(pool.map(partial(_decode, now, volumes.cutoff), SITES))
    except (BrokenProcessPool, OSError):
        LOG.exception("Parallel radar processing unavailable, decoding serially")
        return _observe_sites(SITES, now, volumes, velocity_data)
    sensors, profiles = [], []
    for site, (accepted, winds, stack) in zip(SITES, decoded, strict=True):
        if stack is not None:
            volumes.sites[site] = stack
        sensors.extend(accepted)
        profiles.extend(winds)
    return sensors, np.array(profiles, dtype=np.float32)


def _decode(now: datetime, cutoff: datetime, site: str) -> tuple[list[dict], np.ndarray, SweepStack | None]:
    from .volume import Volumes

    volumes = Volumes(cutoff)
    accepted, winds = _observe_sites((site,), now, volumes, True)
    return accepted, winds, volumes.sites.get(site)


def _observe_sites(
    sites: tuple[str, ...], now: datetime, volumes: Volumes | None, velocity_data: bool
) -> tuple[list[dict], np.ndarray]:
    sensors = []
    winds = []
    for site in sites:
        for path in radar_files(site, now):
            start = datetime.strptime(path.stem[-13:], "%Y%m%d_%H%M").replace(
                tzinfo=UTC
            )
            if (now - start).total_seconds() < 450:
                continue
            try:
                if volumes is not None:
                    rings, meta = read(
                        path, now, reflectivity=partial(volumes.collect, site), velocity_data=velocity_data
                    )
                    if not velocity_data:
                        if site in volumes.sites:
                            break
                        continue
                else:
                    rings, meta = read(path, now)
                if (now - datetime.fromisoformat(meta["start"])).total_seconds() < 450:
                    continue
                profile = fit(rings)
            except ValueError:
                continue
            except (
                OSError,
                IndexError,
                KeyError,
                EOFError,
                TypeError,
                struct.error,
            ) as exc:
                LOG.warning("Cannot decode radial velocity at %s: %s", site, exc)
                continue
            if np.isfinite(profile[:, 0]).any():
                sensors.append({"site": site, **meta})
                winds.append(profile)
            break
    return sensors, np.array(winds, dtype=np.float32)


def interpolate(points: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Use exactly the mapping used for upper-air charts."""
    w = matrix(coordinates(catalog()["balloons"]), points, k=13, softness=1.15)
    return (w @ anchors[:, :3, 2:].reshape(len(anchors), -1)).reshape(len(points), 3, 3)


def anomalies(
    ground: np.ndarray, profiles: np.ndarray, reference: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vector departures, confidence weighted and capped before spreading."""
    measurements = np.stack(
        [
            at_height(w, p[:, 2] - z)
            for w, p, z in zip(profiles, reference, ground, strict=True)
        ]
    )
    diff = measurements[:, :, :2] - reference[:, :, :2]
    size = np.linalg.norm(diff, axis=-1)
    # Large discrepancies often occur with biological scatterers or mixed beams.
    quality = measurements[:, :, 2] * np.clip((40.0 - size) / 14.0, 0.0, 1.0)
    amplitude = quality * (LIMIT / np.maximum(size, LIMIT))
    shifted = np.where(
        np.isfinite(amplitude[:, :, None]), diff * amplitude[:, :, None], 0.0
    )
    return shifted.astype(np.float32), np.isfinite(amplitude) & (amplitude > 0)


def influence(distance: np.ndarray) -> np.ndarray:
    """Local Gaussian, ending smoothly at twice the radius."""
    r = distance / RADIUS
    taper = np.clip(4.0 - 2 * r, 0.0, 1.0)
    return np.exp(-0.5 * r**2) * taper**2 * (3.0 - 2.0 * taper)


@dataclass
class Response:
    gain: np.ndarray
    info: dict

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                version=VERSION,
                gain=self.gain,
                info=json.dumps(self.info, allow_nan=False),
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Response:
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != VERSION:
                raise ValueError("Unknown Doppler correction format")
            model = cls(z["gain"], json.loads(str(z["info"])))
        g = model.gain
        if (
            g.shape != (LAST + 1, 3)
            or not np.all((g >= 0) & (g <= MAX_GAIN))
            or np.any(np.diff(g, axis=0) > 1e-5)
        ):
            raise ValueError("Invalid wind correction")
        return model

    def current(
        self, now: datetime, anchors: np.ndarray, points: np.ndarray, *, volumes: Volumes | None = None
    ) -> tuple[np.ndarray | None, list[dict]]:
        sensors, profiles = observe(now, volumes) if volumes is not None else observe(now)
        if not sensors:
            return None, []
        locations = np.array(
            [[r["lon"], r["lat"], r["z"]] for r in sensors], np.float32
        )
        reference = interpolate(locations, anchors)
        delta, ok = anomalies(locations[:, 2], profiles, reference)
        active = ok & (self.gain[0] > 0)
        if not active.any():
            return None, []
        reports = []
        for i, r in enumerate(sensors):
            if active[i].any():
                observed = at_height(profiles[i], reference[i, :, 2] - locations[i, 2])
                readings = []
                for j, pressure in enumerate(LEVELS):
                    if active[i, j]:
                        u, v = observed[j, :2]
                        heading = float(direction(u, v))
                        readings.append(
                            {
                                "mb": pressure,
                                "kt": round(float(np.hypot(u, v)), 1),
                                "from": round(heading) % 360
                                if np.isfinite(heading)
                                else None,
                                "through": int(np.flatnonzero(self.gain[:, j])[-1]),
                            }
                        )
                reports.append({**r, "levels": readings})
        output = np.empty((len(points), 3, 2), np.float32)
        for i in range(0, len(points), 8192):
            reg = slice(i, i + 8192)
            d = np.linalg.norm(xy(points[reg])[:, None] - xy(locations)[None], axis=-1)
            weights = influence(d)
            mass = weights @ ok
            f = (weights @ delta.reshape(len(locations), 6)).reshape(-1, 3, 2)
            output[reg] = f / np.maximum(1.0, mass[..., None])
        LOG.info(
            "Accepted velocity profiles from %d radars at %d pressure levels",
            len(reports),
            active.sum(),
        )
        return output, reports
