"""Estimate precipitation motion and organized changes from successive radar scans.

Use centered, overlap-only cross correlation in projected coordinates.
A missing beam is excluded from correlation even when the other hour
contains a return. The fallback steering vector comes from balloons.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from scripts.fart_agent import files as f
from scripts.fart_agent.environment import Air, blur, coordinates

RADIUS = 32
SEARCH = 32
STEP = 22
MIN_DBZ = 5
RMAX = 53
SPEED = 100


@dataclass
class Echo:
    rain: np.ndarray
    lower: np.ndarray
    flow: np.ndarray
    confidence: np.ndarray
    slope: np.ndarray
    measured: np.ndarray
    old: np.ndarray


def rain(dbz: np.ndarray) -> np.ndarray:
    """Rain-equivalent marker in mm/h, preserving missing and clear separately."""
    capped = np.minimum(dbz, RMAX)
    rate = (10 ** (capped * 0.1) / 300) ** (1 / 1.4)
    return np.where(dbz < MIN_DBZ, 0, rate).astype("f")


def intensity(rate: np.ndarray) -> np.ndarray:
    """Inverse of the common bulk marker. Never draw a sub-threshold return."""
    if np.any(rate < 0) or not np.isfinite(rate).all():
        raise ValueError("Unphysical falling water")
    dbz = 10 * np.log10(300 * np.maximum(rate, 1.0e-8) ** 1.4)
    return np.where(dbz >= MIN_DBZ - 1.0e-5, np.minimum(62, dbz), -32).astype("f")


def weighted(a: np.ndarray, sigma: float) -> np.ndarray:
    if not np.isfinite(a).any() or np.isinf(a).any():
        raise ValueError("Missing field")
    valid = np.isfinite(a)
    w = blur(valid.astype("f"), sigma)
    value = blur(np.where(valid, a, 0.0), sigma) / np.maximum(w, 1.0e-5)
    return np.where(w > 0.08, value, np.nan)


def supported(a: np.ndarray) -> np.ndarray:
    """Smooth the edge into the unobserved halo. The original mask stays separate."""
    seen = np.isfinite(a)
    distance, index = distance_transform_edt(~seen, return_indices=True)
    smooth = weighted(a, 4)
    near = smooth[tuple(index)]
    if not np.isfinite(near).all():
        # Isolated valid cells may have no reliable neighborhood estimate.
        near = np.where(np.isfinite(near), near, a[tuple(index)])
    return np.where(seen, a, near * np.exp(-distance / 35)).astype("f")


def correlate(source: np.ndarray, target: np.ndarray, prior: np.ndarray) -> tuple:
    """Horizontal and vertical motion in km/h, with reliability from overlap."""
    old = np.isfinite(source).astype("f")
    new = np.isfinite(target).astype("f")
    a = np.nan_to_num(source)
    b = np.nan_to_num(target)
    if b.shape != (2 * RADIUS, 2 * RADIUS) or a.shape != (2 * (RADIUS + SEARCH),) * 2:
        raise ValueError("Incorrect tracking geometry")
    use = target[np.isfinite(target)]
    if use.size < b.size * 0.28 or np.std(use) < 2 or np.mean(use >= 12) < 0.03:
        return prior, 0.0

    def dots(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(p, q, cv2.TM_CCORR)

    overlap = np.rint(dots(old, new))
    n = np.maximum(1, overlap)
    aa, bb = dots(a, new), dots(old, b)
    sx = dots(a * a, new) - aa * aa / n
    sy = dots(old, b * b) - bb * bb / n
    corr = (dots(a, b) - aa * bb / n) / np.sqrt(np.maximum(sx, 1) * np.maximum(sy, 1))
    dy, dx = np.indices(corr.shape, dtype="f")
    u, v = (SEARCH - dx) * f.RES, (SEARCH - dy) * f.RES
    dist = (u - prior[0]) ** 2 + (v - prior[1]) ** 2
    good = (
        (overlap > 0.55 * use.size)
        & (sx > 4 * n)
        & (sy > 4 * n)
        & (u * u + v * v <= SPEED * SPEED)
    )
    metric = np.where(
        good, corr - 0.065 * dist / 70**2 + 0.07 * overlap / use.size, -np.inf
    )
    if not np.isfinite(metric).any():
        return prior, 0.0
    i, j = np.unravel_index(metric.argmax(), metric.shape)
    flow = np.array([u[i, j], v[i, j]], dtype="f")
    quality = np.clip((corr[i, j] - 0.12) / 0.53, 0, 1) * np.sqrt(n[i, j] / b.size)
    return flow, float(quality)


def flow(previous: np.ndarray, current: np.ndarray, steering: np.ndarray) -> tuple:
    a, b = [
        np.where(np.isfinite(v), np.maximum(v, 0).clip(0, 50), np.nan).astype("f")
        for v in [previous, current]
    ]
    edge = RADIUS + SEARCH
    centers = np.arange(edge, f.SIZE - edge + 1, STEP)
    anchors = np.empty((3, len(centers), len(centers)), dtype="f")
    for i, y in enumerate(centers):
        for j, x in enumerate(centers):
            v, q = correlate(
                a[y - edge : y + edge, x - edge : x + edge],
                b[y - RADIUS : y + RADIUS, x - RADIUS : x + RADIUS],
                steering[:, y, x],
            )
            anchors[:, i, j] = *v, q
    gx, gy = coordinates()

    def expand(field: np.ndarray) -> np.ndarray:
        return cv2.remap(
            field.astype("f"),
            (gx - edge) / STEP,
            (gy - edge) / STEP,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    wt = blur(anchors[2], 0.9)
    vis = expand(wt)
    taper = np.minimum.reduce([gx, gy, f.SIZE - 1 - gx, f.SIZE - 1 - gy])
    weight = np.clip(vis * 1.65, 0, 0.96) * np.clip(taper / 60, 0, 1)
    measured = np.stack(
        [
            expand(blur(k * anchors[2], 0.9)) / np.maximum(vis, 1.0e-4)
            for k in anchors[:2]
        ]
    )
    return measured * weight[None] + steering * (1 - weight[None]), weight


def at(values: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        values,
        x.astype("f", copy=False),
        y.astype("f", copy=False),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def limited(u: np.ndarray, v: np.ndarray) -> tuple:
    scale = np.minimum(1.0, SPEED / np.maximum(np.hypot(u, v), 1))
    return u * scale, v * scale


def analyze(radar: np.ndarray, air: Air) -> Echo:
    if radar.shape != (3, 2, f.SIZE, f.SIZE) or np.isinf(radar).any():
        raise ValueError("Three successive radar times required")
    a, b, c = radar[:, 0]
    prior, pq = flow(a, b, air.steering)
    latest, lq = flow(b, c, air.steering)
    x, y = coordinates()
    xx, yy = x - latest[0] / f.RES, y - latest[1] / f.RES
    earlier = np.stack([at(v, xx, yy) for v in prior])
    reliability = at(pq, xx, yy)
    blend = 0.24 * reliability
    velocity = latest * (1 - blend) + earlier * blend

    def average(field: np.ndarray) -> np.ndarray:
        return weighted(np.where(np.isfinite(field), np.maximum(field, 0), np.nan), 6.0)

    recent = at(average(b), xx, yy)
    before = at(average(a), xx - earlier[0] / f.RES, yy - earlier[1] / f.RES)
    trend = (
        np.nan_to_num(average(c) - recent) * 0.72
        + np.nan_to_num(recent - before) * 0.28
    ) * lq
    high = rain(c)
    low = rain(radar[-1, 1])
    high = supported(np.fmax(high, low))
    low = np.where(np.isfinite(low), low, high * 0.57)
    return Echo(
        high,
        low,
        np.stack(limited(*velocity)),
        lq,
        trend.clip(-7, 7),
        np.isfinite(c),
        earlier,
    )
