"""Local radar histories and the broader FART environment for echo evolution.

There are two separate views of each pixel. One describes the target and its
surroundings now, the other describes the air arriving on the measured motion
field. Neither view imposes a minimum current echo for a future return.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from .interpolation import xy
from .motion import STEP_MINUTES, project
from .observations import KT_MPH

ECHO_KEYS = ("reflectivity", "refl_1km", "base_echo")
STORM_LEADS = tuple(range(1, 13))
STEPS = int(60 / STEP_MINUTES)
RADAR_CHANNELS = 25
WEATHER_CHANNELS = 40
CHANNELS = RADAR_CHANNELS * 2 + WEATHER_CHANNELS + 8
VERSION = 2


def mean(a: np.ndarray, size: int) -> np.ndarray:
    return cv2.blur(a, (size, size), borderType=cv2.BORDER_CONSTANT)


def history(initial: np.ndarray, lagged: np.ndarray) -> np.ndarray:
    """Measure 3, 9, 33 and 75 km structure and change along the prior track."""
    parts = []
    for k in range(3):
        raw = initial[..., k]
        good = np.isfinite(raw).astype("f")
        v = np.nan_to_num(raw, nan=0).clip(0, 75)
        parts.extend((v, good, mean(v, 3), mean(v, 11)))
        if k == 1:
            continue
        parts.extend(
            (
                cv2.dilate(v, np.ones((5, 5), np.uint8)),
                mean((v >= 20).astype("f"), 11),
                mean((v >= 35).astype("f"), 11),
                mean(v, 25),
                mean(good, 25),
            )
        )
    old = np.nan_to_num(lagged, nan=0).clip(0, 75)
    current = np.nan_to_num(initial[..., 2], nan=0).clip(0, 75)
    parts.extend(
        (
            mean(current - old, 5),
            mean(current - old, 17),
            mean(np.isfinite(lagged).astype("f"), 11),
        )
    )
    if len(parts) != RADAR_CHANNELS:
        raise ValueError("Unexpected radar feature count")
    return np.stack(parts, axis=-1)


def projection(sites: np.ndarray, points: np.ndarray) -> csr_matrix:
    """Smooth the station-scale environment without mixing it with radar pixels."""
    if len(sites) < 8:
        raise ValueError("Need eight or more FART stations")
    tree = cKDTree(xy(sites))
    k = 8
    d, idx = tree.query(xy(points), k=k)
    r = d / np.maximum(d[:, -1:], 1)
    w = (1 - r * r) ** 2 / (1 + (d / 42) ** 2)
    w /= np.maximum(w.sum(1, keepdims=True), 1.0e-12)
    return csr_matrix(
        (
            w.ravel().astype("f"),
            idx.ravel().astype("i4"),
            np.arange(0, k * len(points) + 1, k, dtype=np.int32),
        ),
        shape=(len(points), len(sites)),
    )


def atmosphere(
    issued: int,
    h: int,
    initial: np.ndarray,
    core: np.ndarray,
    upper: np.ndarray,
    sites: np.ndarray,
) -> np.ndarray:
    """Use FART's own station predictions, thermodynamic profile and wind changes."""
    if h not in STORM_LEADS or len(core) != len(sites):
        raise ValueError("Invalid storm forecast hour or station alignment")
    # Convert surface mph to knots for shear against the balloon winds.
    (
        t,
        td,
        u,
        v,
        speed,
        peak,
        mslp,
        sky,
        vis,
        sigma,
        pop,
        amount,
        snow,
        thunder,
        _,
        _,
        _,
        pop6,
    ) = core.T
    u, v = u / KT_MPH, v / KT_MPH
    low, mid, high = upper[:, 1], upper[:, 2], upper[:, 3]
    ts = (t - 32) / 1.8
    ds = (td - 32) / 1.8
    clock = (issued + h + sites[:, 0] / 15) * np.pi / 12
    season = (issued + h) * 2 * np.pi / (24 * 365.2425)
    features = [
        ts,
        ds,
        ts - ds,
        u,
        v,
        speed,
        peak,
        mslp,
        sky,
        vis,
        sigma,
        np.log1p(50 * pop),
        np.log1p(20 * amount),
        snow,
        np.log1p(200 * thunder),
        np.log1p(30 * pop6),
    ]
    features.extend((core[:, k] - initial[:, k]) for k in (0, 1, 2, 3, 6, 7))
    features.extend(
        (
            low[:, 0] - high[:, 0],
            low[:, 0] - low[:, 1],
            mid[:, 0] - mid[:, 1],
            high[:, 0] - high[:, 1],
            low[:, 1] - high[:, 0],
            ts - high[:, 0],
            mid[:, 0],
            mid[:, 2],
            mid[:, 3],
            high[:, 2] - u,
            high[:, 3] - v,
            np.hypot(high[:, 2] - u, high[:, 3] - v),
            sites[:, 2],
            sites[:, 1],
            np.sin(clock),
            np.cos(clock),
            np.full(len(t), np.sin(season)),
            np.full(len(t), np.cos(season)),
        )
    )
    if len(features) != WEATHER_CHANNELS:
        raise ValueError("Unexpected FART feature count")
    x = np.column_stack(features).astype("f")
    if not np.isfinite(x).all():
        raise ValueError("Missing FART environment")
    return x


class RadarHistory:
    """Advect the source coordinates in 20-minute increments, reusing past steps."""

    def __init__(
        self,
        old: np.ndarray,
        base: np.ndarray,
        flow: np.ndarray,
        composite: np.ndarray,
        km: np.ndarray,
    ) -> None:
        if (
            base.ndim != 2
            or any(a.shape != base.shape for a in (old, composite, km))
            or flow.shape != (*base.shape, 2)
            or not np.isfinite(flow).all()
        ):
            raise ValueError("Unaligned radar inputs")
        self.flow = np.ascontiguousarray(flow, dtype=np.float32)
        known = np.isfinite(old) & np.isfinite(base)
        self.initial = np.where(
            known[..., None], np.dstack([composite, km, base]), np.nan
        ).astype("f")
        self.origin = np.stack(
            np.meshgrid(
                np.arange(base.shape[1], dtype="f"), np.arange(base.shape[0], dtype="f")
            ),
            -1,
        )
        self.pos = self.origin
        self.lead = 0
        self.context = history(
            self.initial, project(old, self.origin + self.flow, True)
        )

    def advance(self, h: int) -> np.ndarray:
        """Pure motion provides a benchmark and an input, never the output constraint."""
        if h not in STORM_LEADS or h < self.lead:
            raise ValueError("Echo leads must advance in order")
        for _ in range((h - self.lead) * STEPS):
            self.pos = self.pos + cv2.remap(
                self.flow,
                self.pos,
                None,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
        self.lead = h
        return np.stack(
            [project(self.initial[..., k], self.pos, True) for k in range(3)], axis=-1
        )

    def features(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        weather: np.ndarray,
        baseline: np.ndarray,
        size: int = 49152,
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """Bound temporary allocations on the full national grid."""
        if not self.lead or size < 1 or weather.shape != (len(rows), WEATHER_CHANNELS):
            raise ValueError("Missing echo lead or atmospheric features")
        height, width = self.origin.shape[:2]
        h = self.lead
        for i in range(0, len(rows), size):
            a = slice(i, min(i + size, len(rows)))
            y, x = rows[a], cols[a]
            pos = self.pos[y, x]
            j, k = (np.rint(pos).astype("i4")).T
            inside = (j >= 0) & (j < width) & (k >= 0) & (k < height)
            upstream = self.context[k.clip(0, height - 1), j.clip(0, width - 1)]
            upstream[~inside] = 0
            moved = baseline[y, x]
            for src, offset in enumerate((0, 9, 13)):
                upstream[:, offset] = np.nan_to_num(moved[:, src], nan=0).clip(0, 75)
                upstream[:, offset + 1] = np.isfinite(moved[:, src])
            delta = (pos - self.origin[y, x]) / (h * STEPS)
            features = np.empty((len(y), CHANNELS), np.float32)
            features[:, :RADAR_CHANNELS] = self.context[y, x]
            features[:, RADAR_CHANNELS : 2 * RADAR_CHANNELS] = upstream
            features[:, 2 * RADAR_CHANNELS : -8] = weather[a]
            features[:, -8:-6] = delta
            features[:, -6:-4] = self.flow[y, x]
            features[:, -4] = inside
            features[:, -3:] = (h, np.exp(-h / 2.5), float(h <= 3))
            yield a, features
