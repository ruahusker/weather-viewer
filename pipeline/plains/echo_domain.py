"""Forecast simulated echoes across the continental grid, including radar gaps."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial import cKDTree

from . import echo_background as model
from . import echo_environment as env
from . import echo_full_disk, echo_pacific, extended_grid
from .domain import mask
from .echo_texture import cloud_rank, intensity
from .interpolation import xy
from .sensors import PAD
from .storm_features import STORM_LEADS, projection

if TYPE_CHECKING:
    from .motion import Nowcast


def observe(motion: Nowcast, wide: np.ndarray | None) -> env.Clouds | None:
    """Prefer the two local sector scans, supplementing edges from the same spacecraft."""
    a, b = motion.previous, motion.latest
    if a is not None and b is not None and a.info.get("goes") and b.info.get("goes"):
        old, new = (datetime.fromisoformat(s.info["goes"]["end"]) for s in (a, b))
        minutes = (new - old).total_seconds() / 60
        if 10 <= minutes <= 32:
            if wide is not None:
                if abs(minutes - 20) > 2:
                    return env.Clouds(*wide, 20)
                both = echo_full_disk.merge(np.stack((a.abi, b.abi)), wide)
                return env.Clouds(*both, minutes)
            return env.Clouds(a.abi, b.abi, minutes)
    return env.Clouds(*wide, 20) if wide is not None else None


def smoothstep(value: np.ndarray) -> np.ndarray:
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


def offshore_weight(land: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Protect land and every measured gate, including observed clear air."""
    import cv2

    if land.shape != observed.shape or land.ndim != 2:
        raise ValueError("Inconsistent Pacific coverage masks")
    water = ~(land | observed)
    distance = cv2.distanceTransform(water.astype("u1"), cv2.DIST_L2, 5)
    # Reach full influence after 90 km without creating a radar-range ring.
    return smoothstep(distance / 30)


def interpolate(a: np.ndarray, b: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Blend display intensities, treating clear air as zero and keeping it distinct."""
    v = np.maximum(a, 0) * (1 - weight) + np.maximum(b, 0) * weight
    return np.where(v >= 5, v, -32)


LOCAL_DETAIL = 1.45
REMOTE_DETAIL = 1.10


def forecast(
    models: list[model.Background],
    cuts: np.ndarray,
    x: np.ndarray,
    distant: np.ndarray,
    *,
    response: np.ndarray,
    contrast: np.ndarray | None = None,
) -> np.ndarray:
    """Use cloud-only estimates where station forecasts would extrapolate over oceans."""
    rank = cloud_rank(x)
    if contrast is not None:
        if contrast.shape != rank.shape:
            raise ValueError("Incorrect cloud contrast geometry")
        contrast[:] = 1 - 2 * rank
    support = model.support(x).astype("f")
    weight = distant * support
    local, remote = weight < 1, weight > 0
    result = np.zeros((len(x), 3), np.float32)
    if local.any():
        p = model.predict(models, x[local], response=response)
        result[local] = model.decode(p, cuts, support[local], rank[local], LOCAL_DETAIL)
    if remote.any():
        p = model.predict(models, x[remote], offshore=True)
        v = intensity(p, cuts[2], rank[remote], REMOTE_DETAIL)
        result[remote] = interpolate(result[remote], v, weight[remote, None])
    result[:, 1] = np.minimum(result[:, 0], result[:, 1])
    return np.around(result, 2)


class OpenForecast:
    """Use a fixed station projection and one shared cloud analysis per issue."""

    def __init__(
        self,
        folder: Path,
        sites: np.ndarray,
        points: np.ndarray,
        motion: Nowcast,
        wide: np.ndarray | None = None,
        *,
        pilot: bool = False,
        observed: np.ndarray | None = None,
    ) -> None:
        self.models = model.read_models(folder, pilot=pilot)
        self.cuts = model.read_cuts(folder)
        self.response = model.read_response(folder)
        self.pacific: echo_pacific.Pacific | None = None
        self.recovered: dict[str, int] = {}
        if wide is not None and wide.shape[-1] == echo_pacific.EXTRA + extended_grid.WIDTH + 2 * PAD:
            west, wide = np.split(wide, [echo_pacific.EXTRA], axis=-1)
            if observed is not None and np.isfinite(west).any():
                domain = extended_grid.mask()
                land = (extended_grid.terrain() != 0) & domain
                # Keep the original verification footprint even for sites
                # on flat coasts and lakes, where elevation alone is ambiguous.
                protected = land[domain]
                protected[extended_grid.domestic_cells()] = True
                land[domain] = protected
                self.water = offshore_weight(land, observed)[domain]
                self.pacific = echo_pacific.Pacific(west, wide)
        self.clouds = observe(motion, wide)
        self.lead = 0
        self.cells = len(points)
        self.contrast = np.zeros(self.cells, np.float32)
        rows, cols = np.nonzero(mask())
        if len(rows) != self.cells:
            raise ValueError("Misaligned simulation grid")
        self.locations = np.column_stack((cols, rows)).astype("f") + PAD
        # Retain sparse weights, not the full national set of predictors.
        # This also bounds the temporary distance arrays for the tree query.
        self.parts = []
        tree = cKDTree(xy(sites))
        for i in range(0, self.cells, 32768):
            a = slice(i, min(i + 32768, self.cells))
            km = tree.query(xy(points[a]), k=[4])[0].astype("f").ravel()
            self.parts.append((a, projection(sites, points[a]), smoothstep((km - 145) / 180)))

    def fields(self, h: int, weather: np.ndarray) -> np.ndarray:
        if h not in STORM_LEADS or h != self.lead + 1:
            raise ValueError("Out-of-order cloud forecast")
        self.lead = h
        im = self.clouds
        upstream = im.source(self.locations, h) if im is not None else None
        result = np.empty((self.cells, 3), np.float32)
        recovered = 0
        for a, weights, distant in self.parts:
            sky = None
            if im is not None:
                past = env.sample(im.fields, upstream[a])
                if self.pacific is not None:
                    weight = self.water[a] * distant
                    take = (weight > 0) & (upstream[a, 0] < 36) & (past[:, -1] < 1)
                    if np.any(take):
                        old = past[take]
                        new = self.pacific.upstream(old, upstream[a][take])
                        recovered += int(np.count_nonzero(new[:, -1] > old[:, -1]))
                        past[take] = old + weight[take, None] * (new - old)
                sky = np.column_stack((env.sample(im.fields, self.locations[a]), past))
            x = env.features(weights @ weather, h, sky).astype("f2")
            result[a] = forecast(
                self.models,
                self.cuts[:, h - 1],
                x,
                distant,
                response=self.response[h - 1],
                contrast=self.contrast[a],
            )
        if not np.isfinite(result).all():
            raise ValueError("Incomplete cloud forecast")
        if self.pacific is not None:
            self.recovered[str(h)] = recovered
        return result
