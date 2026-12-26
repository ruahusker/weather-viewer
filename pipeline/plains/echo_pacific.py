"""Additional GOES-19 observations upstream of the western forecast boundary.

Retain the normal cloud-motion trajectories. Extend the *input* grid using
more pixels from the same two GOES-19 C13/C09 full-disk scans. Neither the
published footprint nor the verified continental forecast is changed here.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta

import numpy as np
import requests

from . import echo_full_disk as disk
from .echo_domain import OpenForecast, forecast, smoothstep
from .storm_features import STORM_LEADS

from . import echo_environment as env
from . import extended_grid as grid
from .sensors import PAD, brightness

LOG = logging.getLogger(__name__)

# 18 cells per 20-minute step, for at most 36 steps, plus the cloud filters.
# The published grid is already surrounded by PAD cells. Keep the additional
# width divisible by four to align the optical-flow and trajectory lattices.
WEST = 720
EXTRA = WEST - PAD
OVERLAP = 160
HEIGHT = grid.HEIGHT + 2 * PAD


def strip_coordinates() -> tuple[np.ndarray, np.ndarray]:
    """Centers for the new strip only, in the existing native cell coordinates."""
    x = grid.LEFT + grid.SPACING * (np.arange(-WEST, -PAD) + 0.5)
    y = grid.TOP - grid.SPACING * (np.arange(-PAD, grid.HEIGHT + PAD) + 0.5)
    return grid.transform(True).transform(*np.meshgrid(x, y))


def sample(
    original: np.ndarray,
    points: np.ndarray,
    supplemental: np.ndarray,
) -> np.ndarray:
    """Fill the unmeasured fraction of a western upstream sample.

    The original features are already tapered to zero at the satellite edge.
    Add only the missing fraction. Do not reinterpret absent measurements as
    zero-temperature clouds or borrow features from another part of the map.
    """
    if (
        points.shape != (len(original), 2)
        or original.shape != (len(points), env.SKY)
        or supplemental.shape != (HEIGHT, EXTRA + OVERLAP, env.SKY)
        or not np.isfinite(points).all()
        or not np.isfinite(original).all()
    ):
        raise ValueError("Invalid Pacific cloud sample")
    # The original 36-cell taper is defined by Clouds. Keep the contribution
    # continuous even if some measurements are missing within that taper.
    x = points[:, 0]
    use = (x < 36) & (original[:, -1] < 1) & (x > -EXTRA - 1)
    if not np.any(use):
        return original
    translated = points[use].astype("f", copy=True)
    translated[:, 0] += EXTRA
    added = env.sample(supplemental, translated)
    if not np.isfinite(added).all():
        raise ValueError("Non-finite extra Pacific cell")
    end = np.clip((36 - x[use]) / 6, 0, 1)
    gain = (1 - original[use, -1]).clip(0, 1) * end * end * (3 - 2 * end)
    updated = original.copy()
    updated[use] += gain[:, None] * added
    return updated


class Pacific:
    """Build a western supplement from identical, time-matched scan pairs."""

    def __init__(self, strip: np.ndarray, normal: np.ndarray) -> None:
        if (
            strip.shape != (2, 2, HEIGHT, EXTRA)
            or normal.shape != (2, 2, HEIGHT, grid.WIDTH + 2 * PAD)
            or np.isinf(strip).any()
        ):
            raise ValueError("Incorrect Pacific strip geometry")
        # Reuse the measured overlap for gradients and motion. No extrapolated
        # or fabricated pixels are introduced at the old sector boundary.
        pair = np.concatenate((strip, normal[..., :OVERLAP]), axis=3)
        self.fields = env.Clouds(*pair, minutes=20).fields

    def upstream(self, current: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Read targets in the original frame's padded upstream coordinates."""
        return sample(current, points, self.fields)


def offshore_weight(land: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Protect land and every measured gate, including observed clear air."""
    import cv2

    if land.shape != observed.shape or land.ndim != 2:
        raise ValueError("Inconsistent Pacific coverage masks")
    water = ~(land | observed)
    distance = cv2.distanceTransform(water.astype("u1"), cv2.DIST_L2, 5)
    # Reach full influence after 90 km without creating a radar-range ring.
    return smoothstep(distance / 30)


def collect_strip(now: datetime, scan: dict, budget: float = 16.0) -> np.ndarray | None:
    """Read only the original four approved granules, preserving the normal fallback."""
    from netCDF4 import Dataset

    deadline = time.monotonic() + budget
    prefix = (now - timedelta(hours=1)).strftime("ABI-L2-CMIPF/%Y/%j/%H/")
    try:
        files = [prefix + key for key in scan["files"]]
        pairs = disk.select(files, now)
        if len(files) != 4 or [key for pair in pairs for key in pair] != files:
            raise ValueError("Mismatched Pacific scan pair")
        coords = strip_coordinates()
        frames = []
        with requests.Session() as session:
            for key, band, end in zip(files, disk.BANDS * 2, scan["ends"], strict=True):
                data = disk.fetch(session, deadline, key)
                with Dataset("pacific.nc", "r", memory=data) as ds:
                    if ds.platform_ID != "G19" or datetime.fromisoformat(ds.time_coverage_end) != datetime.fromisoformat(end):
                        raise ValueError("Pacific channel does not match the launch scan")
                    frames.append(brightness(ds, *coords, (band,))[0])
                del data
        strip = np.stack(frames).reshape(2, 2, HEIGHT, EXTRA)
        coverage = np.isfinite(strip).all(axis=(0, 1)).mean()
        if coverage <= 0 or time.monotonic() >= deadline:
            raise ValueError("No timely Pacific observations")
        scan.update(pacific_columns=EXTRA, pacific_coverage=round(float(coverage), 5))
        return strip
    except (requests.RequestException, OSError, RuntimeError, ValueError, AttributeError, KeyError, TypeError) as exc:
        LOG.warning("Optional Pacific strip unavailable: %.160s", exc)
        return None


class Offshore:
    """Add upstream measurements to the validated cloud predictor only where eligible."""

    def __init__(
        self, original: OpenForecast, strip: np.ndarray, normal: np.ndarray, observed: np.ndarray
    ) -> None:
        domain = grid.mask()
        land = (grid.terrain() != 0) & domain
        protected = land[domain]
        protected[grid.domestic_cells()] = True
        land[domain] = protected
        self.water = offshore_weight(land, observed)[domain]
        self.pacific = Pacific(strip, normal)
        self.original = original
        self.cells = original.cells
        self.clouds = original.clouds
        self.contrast = original.contrast
        self.recovered: dict[str, int] = {}

    def fields(self, h: int, weather: np.ndarray) -> np.ndarray:
        """Use the original station projection, inference, response and radar blend."""
        base = self.original
        if h not in STORM_LEADS or h != base.lead + 1:
            raise ValueError("Out-of-order Pacific cloud forecast")
        base.lead = h
        im = base.clouds
        upstream = im.source(base.locations, h)
        result = np.empty((base.cells, 3), np.float32)
        recovered = 0
        for a, weights, distant in base.parts:
            past = env.sample(im.fields, upstream[a])
            weight = self.water[a] * distant
            take = (weight > 0) & (upstream[a, 0] < 36) & (past[:, -1] < 1)
            if np.any(take):
                old = past[take]
                new = self.pacific.upstream(old, upstream[a][take])
                recovered += int(np.count_nonzero(new[:, -1] > old[:, -1]))
                past[take] = old + weight[take, None] * (new - old)
            sky = np.column_stack((env.sample(im.fields, base.locations[a]), past))
            x = env.features(weights @ weather, h, sky).astype("f2")
            result[a] = forecast(
                base.models, base.cuts[:, h - 1], x, distant,
                response=base.response[h - 1], contrast=base.contrast[a],
            )
        if not np.isfinite(result).all():
            raise ValueError("Incomplete Pacific cloud forecast")
        self.recovered[str(h)] = recovered
        return result
