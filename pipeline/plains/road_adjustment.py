"""Small-scale temperature and humidity adjustments from roadside and rural air.

Estimate each instrument's departure from surrounding routine airport reports,
account for the time-of-day bias measured on earlier data and spread the
remaining signal over several distances. Compare rural readings with airport
observations at the estimated observation time. No pavement data or road
condition predictions enter it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import hads
from .archive import catalog
from .interpolation import SURFACE_NEIGHBORS, matrix, xy
from .records import basis, coordinates
from .rwis import ORDER, STATIONS

SITES = coordinates(STATIONS)
RURAL = coordinates(hads.STATIONS)
AIRPORTS = coordinates(catalog()["surface"])
LEADS = np.array([0, 1, 2, 3, 6])
MAX_LEAD = int(LEADS[-1])
CAP = np.array([3.5, 4], np.float32)
# A shallow lapse adjustment for the observation residual only. The
# forecast grid itself uses its own learned, weather-dependent response.
LAPSE = np.array([-0.008, -0.005], np.float32)
WIDTHS = (14, 32, 55)
INPUTS = 20
VERSION = 1


def clock(hours: np.ndarray) -> np.ndarray:
    return basis(hours)[:, [0, 1, 2, 5, 6, 7, 8, 11, 12, 13, 14]]


def apply_matrix(projection: csr_matrix, field: np.ndarray) -> np.ndarray:
    """Apply one sparse spatial map to a stack of frames and variables."""
    n, stations, variables = field.shape
    raw = field.transpose(1, 0, 2).reshape(stations, -1)
    return (projection @ raw).reshape(-1, n, variables).transpose(1, 0, 2)


class Background:
    """Estimate what a thermometer would read from surrounding airport reports."""

    def __init__(self, sites: np.ndarray, points: np.ndarray) -> None:
        self.proj = matrix(sites, points, k=SURFACE_NEIGHBORS, adaptive=True)
        self.dz = (points[:, 2] - self.proj @ sites[:, 2]).clip(-220, 220)
        self.distance = cKDTree(xy(sites)).query(xy(points))[0].astype(np.float32)

    def estimate(self, surface: np.ndarray) -> np.ndarray:
        w = apply_matrix(self.proj, np.isfinite(surface).astype(np.float32))
        estimate = apply_matrix(self.proj, np.nan_to_num(surface)) / np.maximum(w, 0.5)
        estimate[..., :2] += self.dz[None, :, None] * LAPSE
        return np.where(w > 0.65, estimate, np.nan)


def background(
    interpolator: Background,
    surface: np.ndarray,
    data: np.ndarray,
    previous: np.ndarray | None = None,
) -> np.ndarray:
    """Compare delayed rural instruments with the air observed near their report time.

    Routine reports usually occur just before the hour. Interpolate only between
    measurements already available at launch. When a prior report is absent,
    drop the affected rural departure.
    """
    present = interpolator.estimate(surface[..., :2])
    if previous is None:
        return present
    prior = interpolator.estimate(previous[..., :2])
    weight = ((data[..., 2:3] - 7) / 60).clip(0, 1)
    return present + weight * (prior - present)


def anomalies(data: np.ndarray, background: np.ndarray, rural: bool = False) -> np.ndarray:
    """Reject disagreement with neighbors and observations outside the time window."""
    residual = data[..., :2] - background[..., :2]
    lo, hi = (hads.MIN_AGE, hads.MAX_AGE) if rural else (4, 30)
    ok = (data[..., 2, None] >= lo) & (data[..., 2, None] <= hi) & (np.abs(residual) < [13, 16])
    return np.where(ok, residual, np.nan).astype(np.float32)


class Influence:
    def __init__(self, points: np.ndarray, distance: np.ndarray, sources: np.ndarray = SITES) -> None:
        """Taper to zero at airports, preserving the current measured analysis."""
        self.space = -np.expm1(-((distance / 16.0) ** 2))
        # Limit to nearby stations and smooth the edge of the support.
        ranges = cKDTree(xy(points)).sparse_distance_matrix(
            cKDTree(xy(sources)), 99, output_type="coo_matrix"
        )
        r = ranges.data
        taper = np.clip((99 - r) / 24, 0, 1) ** 2
        source = xy(sources)[ranges.col]
        delta = xy(points)[ranges.row] - source
        weights = [np.exp(-0.5 * (r / scale) ** 2) * taper for scale in WIDTHS]
        weights += [weights[1] * delta[:, i] / 32 for i in (0, 1)]
        self.filters = [
            csr_matrix((w.astype(np.float32), (ranges.row, ranges.col)), shape=ranges.shape)
            for w in weights
        ]

    def features(
        self, residual: np.ndarray, trust: np.ndarray, wind: np.ndarray, now: np.ndarray
    ) -> np.ndarray:
        weights = np.isfinite(residual) * trust
        signal = weights * np.nan_to_num(residual).clip(-9, 9)
        base = np.concatenate((signal, weights), axis=-1)
        joined = []
        for i, filt in enumerate(self.filters):
            if i < 3:
                out = apply_matrix(filt, base)
                mass = out[..., 2:]
                if i == 1:
                    middle = mass
                joined.append(out[..., :2] / (0.5 + mass))
            else:
                component = np.nan_to_num(wind[..., i - 3 : i - 2]).clip(-24, 24) / 10
                joined.append(apply_matrix(filt, signal) / (0.5 + middle) * component)
        local, area = joined[:2]
        cycle = clock(now)
        extra = [area * cycle[:, j, None, None] for j in (1, 2, 3, 4)]
        features = np.concatenate([*joined, *extra, local * (self.space[None, :, None] - 0.8)], axis=-1)
        return features * self.space[None, :, None]


@dataclass
class Adjustment:
    site: np.ndarray
    trust: np.ndarray
    coef: np.ndarray
    gain: np.ndarray
    info: dict
    rural: bool = False

    @property
    def sites(self) -> np.ndarray:
        return RURAL if self.rural else SITES

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(
                f,
                site=self.site,
                trust=self.trust,
                coef=self.coef,
                gain=self.gain,
                info=json.dumps(self.info),
                version=VERSION,
                order=hads.ORDER if self.rural else ORDER,
                rural=self.rural,
            )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Adjustment:
        with np.load(path, allow_pickle=False) as z:
            rural = bool(z["rural"]) if "rural" in z else False
            if int(z["version"]) != VERSION or str(z["order"]) != (hads.ORDER if rural else ORDER):
                raise ValueError("Changed thermometer input contract")
            count = len(RURAL) if rural else len(SITES)
            for key, shape in (
                ("site", (count, 11, 2)),
                ("trust", (count, 2)),
                ("coef", (MAX_LEAD + 1, INPUTS, 2)),
                ("gain", (MAX_LEAD + 1, 2)),
            ):
                arr = z[key]
                if arr.shape != shape or not np.isfinite(arr).all():
                    raise ValueError(f"Invalid RWIS {key}")
            if any(np.any((z[key] < 0) | (z[key] > 1)) for key in ("trust", "gain")):
                raise ValueError("Invalid RWIS influence")
            return cls(z["site"], z["trust"], z["coef"], z["gain"], json.loads(str(z["info"])), rural)

    def departures(self, data: np.ndarray, reference: np.ndarray, now: np.ndarray) -> np.ndarray:
        bias = np.einsum("tc,sck->tsk", clock(now), self.site, optimize=True)
        return anomalies(data, reference, self.rural) - np.clip(bias, -4, 4)

    def estimate(self, x: np.ndarray, h: int) -> np.ndarray:
        return self.gain[h] * (x @ self.coef[h]).clip(-CAP, CAP)


class Correction:
    """Use the same report filtering and mapping at grid cells and control sites."""

    def __init__(
        self,
        model: Adjustment,
        surface: np.ndarray,
        data: np.ndarray,
        times: np.ndarray,
        points: np.ndarray,
        airports: np.ndarray = AIRPORTS,
        previous: np.ndarray | None = None,
    ) -> None:
        self.model = model
        if model.rural != (previous is not None):
            raise ValueError("Inconsistent thermometer history")
        road = Background(airports, model.sites)
        target = Background(airports, points)
        initial = background(road, surface, data, previous)
        residual = model.departures(data, initial, times)
        self.usable = np.isfinite(residual[..., 0]) & (model.trust[:, 0] > 0)
        wind = target.estimate(surface[..., :4])[..., 2:4]
        self.features = Influence(points, target.distance, model.sites).features(
            residual, model.trust, wind, times
        )

    def apply(self, f: np.ndarray, h: int) -> np.ndarray:
        from .forecast import constrain

        if h > MAX_LEAD or not self.model.gain[h].any():
            return f
        result = f.copy()
        shift = self.model.estimate(self.features, h)
        if f.ndim == 2 and len(shift) != 1:
            raise ValueError("Ambiguous sensor time")
        result[..., :2] += shift[0] if f.ndim == 2 else shift
        return constrain(result)
