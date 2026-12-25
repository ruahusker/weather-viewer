"""Issue-time predictors for simulated reflectivity without local radar.

Use FART's own station forecast and vertical environment plus two measured
IR window and water vapor scans. Follow the observed cloud motion upstream,
retaining the stationary view as a separate input. No radar field, distance
to a radar, observed outcome or other forecast system is an input here.
"""

from __future__ import annotations

import cv2
import numpy as np

from .motion import STEP_MINUTES, velocity
from .storm_features import STEPS, STORM_LEADS, WEATHER_CHANNELS

VERSION = 2
AIR = WEATHER_CHANNELS + 2
SKY = 16
CHANNELS = AIR + 2 * SKY


def sample(data: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Bilinear samples at arbitrary coordinates, including full national batches."""
    if points.ndim != 2 or points.shape[1] != 2 or len(points) > 3_000_000:
        raise ValueError("Expected a grid of source positions")
    if not len(points):
        return np.empty((0, *data.shape[2:]), np.float32)
    # OpenCV requires both dimensions to be smaller than 32767.
    remap = np.zeros(((len(points) + 127) // 128, 128, 2), np.float32)
    remap.reshape(-1, 2)[: len(points)] = points
    out = cv2.remap(
        data,
        remap,
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return out.reshape((-1, *data.shape[2:]))[: len(points)]


def _average(values: np.ndarray, n: int) -> np.ndarray:
    return cv2.blur(values, (n, n), borderType=cv2.BORDER_CONSTANT)


def _flow(older: np.ndarray, latest: np.ndarray, minutes: float) -> np.ndarray:
    """Recover cloud displacement in 3 km cells per 20 minutes."""

    # Estimate motion on the 6 km lattice. Sample the meteorology at 3 km.
    def reduce_grid(a: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(a, (5, 5), 1)[::2, ::2]

    flows = [
        velocity(reduce_grid(a), reduce_grid(b), False, minutes, width=23, smoothing=7.0)
        for a, b in zip(older, latest, strict=True)
    ]
    v = 2 * (0.7 * flows[0] + 0.3 * flows[1])
    v /= np.maximum(1, np.hypot(v[..., 0], v[..., 1]) / 18)[..., None]
    return v.astype("f")


class Clouds:
    """A common ABI analysis for any lead, independent of radar availability."""

    def __init__(self, earlier: np.ndarray, latest: np.ndarray, minutes: float) -> None:
        if (
            earlier.ndim != 3
            or earlier.shape[0] != 2
            or earlier.shape != latest.shape
            or not 10 <= minutes <= 32
        ):
            raise ValueError("Mismatched satellite scans")
        # Match the archived one-degree brightness temperature precision.
        old, new = (
            np.where(np.isfinite(a), np.rint(a).clip(-127, 90), np.nan).astype("f")
            for a in (earlier, latest)
        )
        self.flow = _flow(old, new, minutes)
        self.measured = np.isfinite(old).all(0) & np.isfinite(new).all(0)
        self.shape = new.shape[1:]
        ok = np.isfinite(new).all(0)
        ir = np.where(ok, new[0], 0)
        wv = np.where(ok, new[1], 0)
        known = ok.astype("f")
        small = _average(known, 11).clip(1e-4, 1)
        broad = _average(known, 41).clip(1e-4, 1)
        mean = _average(ir, 11) / small
        texture = np.sqrt(np.maximum(0, _average(ir * ir, 11) / small - mean * mean))
        cold = cv2.erode(np.where(ok, ir, 90), np.ones((11, 11), np.uint8))
        y, x = np.indices(self.shape, np.float32)
        delta = cv2.remap(
            self.flow, x * 0.5, y * 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        gain = minutes / STEP_MINUTES
        x += gain * delta[..., 0]
        y += gain * delta[..., 1]
        trends = []
        for before, current in zip(old, new, strict=True):
            past = cv2.remap(
                before,
                x,
                y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=float("nan"),
            )
            cooling = np.nan_to_num(past - current, nan=0.0).clip(-30, 30) / gain
            trends.append(_average(cooling, 5))
        self.fields = np.empty((*self.shape, SKY), np.float32)
        # Normalize each physical quantity. Missing satellite data has its own
        # indicator and cannot become a cold cloud or an observed zero echo.
        for k, feature in enumerate(
            (
                (ir + 20) / 25,
                (wv + 45) / 15,
                (ir - wv - 20) / 20,
                (mean + 20) / 25,
                (ir - mean) / 6,
                texture / 6,
                (mean - cold) / 12,
                (_average(ir, 41) / broad + 20) / 25,
                (_average(wv, 41) / broad + 45) / 15,
                (_average((ir < -38).astype("f"), 41) / broad),
                trends[0] / 6,
                trends[1] / 4,
                delta[..., 0] / 6,
                delta[..., 1] / 6,
                np.hypot(delta[..., 0], delta[..., 1]) / 6,
                broad,
            )
        ):
            self.fields[..., k] = np.where(ok, feature, 0).clip(-6, 6)
        if not np.isfinite(self.fields).all():
            raise ValueError("Invalid satellite features")
        # Taper an upstream view as it leaves the sector. Otherwise the last
        # pixel of a satellite scan creates a line in the forecast.
        support = cv2.distanceTransform(np.pad(ok, 1).astype("u1"), cv2.DIST_L2, 5)[1:-1, 1:-1]
        edge = np.clip(support / 36, 0, 1)
        edge = edge * edge * (3 - 2 * edge)
        partial = edge < 1
        self.fields[partial] *= edge[partial, None]

    def displacement(self, lead: int) -> np.ndarray:
        """Transport cloud texture with the larger, longer-lived motion patterns.

        Small variations in observed local motion cannot be held constant for
        twelve hours. Their repeated application stretches a cloud into long
        streaks. Filter the velocity on a scale that increases with the lead,
        then trace the air back through this field on a 12 km lattice. The
        satellite measurements themselves remain at their original resolution.
        """
        if lead not in STORM_LEADS:
            raise ValueError("Unsupported satellite lead")
        coverage = self.measured[::4, ::4].astype("f")
        v = np.empty((*coverage.shape, 3), np.float32)
        v[..., :2] = self.flow[::2, ::2] * coverage[..., None]
        v[..., 2] = coverage
        width = 8 * lead + 1
        for _ in range(3):
            v = _average(v, width)
        field = v[..., :2] / np.maximum(v[..., 2:], 0.04)
        y, x = np.indices(coverage.shape, np.float32)
        origin = np.stack((x, y), axis=-1)
        pos = origin.copy()
        for _ in range(STEPS * lead):
            pos += 0.25 * cv2.remap(
                field, pos, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
        return 4 * (pos - origin)

    def source(self, points: np.ndarray, lead: int) -> np.ndarray:
        """Trace cloud paths back to the latest scan without resampling echoes."""
        if lead not in STORM_LEADS:
            raise ValueError("Unsupported satellite lead")
        return points.astype("f") + sample(self.displacement(lead), points * 0.25)

    def features(self, points: np.ndarray, lead: int) -> np.ndarray:
        """Keep local and upwind cloud evidence separate for missing-scan handling."""
        upstream = self.source(points, lead)
        return np.column_stack((sample(self.fields, points), sample(self.fields, upstream)))


def features(weather: np.ndarray, lead: int, sky: np.ndarray | None) -> np.ndarray:
    """Combine the FART station projection and optional cloud information."""
    if lead not in STORM_LEADS or weather.shape != (len(weather), WEATHER_CHANNELS):
        raise ValueError("Invalid station environment")
    x = np.zeros((len(weather), CHANNELS), np.float32)
    x[:, :WEATHER_CHANNELS] = weather
    x[:, WEATHER_CHANNELS:AIR] = (lead / 12, np.exp(-lead / 3))
    if sky is not None:
        if sky.shape != (len(weather), 2 * SKY):
            raise ValueError("Mismatched cloud features")
        x[:, AIR:] = sky
    if not np.isfinite(x).all():
        raise ValueError("Non-finite reflectivity forecast predictors")
    return x
