"""Launch-time motion measurements and storm-relative back trajectories for r38.

The fine grid is north-up EPSG:5070. Winds in a FART atmospheric column are
earth-relative m/s. A motion field below is always (right, down) in FART
3 km pixels per hour. Integrate displacement on a separate 12 km grid.
Never iteratively resample echoes or brightness temperatures.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from pyproj import Proj, Transformer

from . import pacific_imagery as geo
from .neural_atmos_v2 import NeuralAtmosV2Grid
from .pacific_cloud import WEST

STRIDE = 4
HEIGHT, WIDTH = geo.HEIGHT // STRIDE, geo.WIDTH // STRIDE
OFFSET = (STRIDE - 1) / 2


def sample(
    a: np.ndarray, x: np.ndarray, y: np.ndarray, *, edge: bool = True
) -> np.ndarray:
    """Bilinear sample of a single field or channel-first field stack."""
    if a.ndim == 3:
        return np.stack([sample(z, x, y, edge=edge) for z in a])
    return cv2.remap(
        a,
        x.astype("f", copy=False),
        y.astype("f", copy=False),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE if edge else cv2.BORDER_CONSTANT,
    )


def smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def bounded(v: np.ndarray, limit: float) -> np.ndarray:
    return v * (limit / np.maximum(limit, np.hypot(v[0], v[1])))


@lru_cache(maxsize=1)
def grid() -> tuple:
    """Project at real cell centers. Account for rotation AND local map scales."""
    row, col = np.indices((HEIGHT, WIDTH), dtype="f")
    xx = geo.X0 + (STRIDE * col + OFFSET + geo.WEST + 0.5) * geo.STEP
    yy = geo.Y0 - (STRIDE * row + OFFSET + geo.NORTH + 0.5) * geo.STEP
    lon, lat = Transformer.from_crs(5070, 4326, always_xy=True).transform(xx, yy)
    mx, my = NeuralAtmosV2Grid().project(lon, lat)
    f = Proj("EPSG:5070").get_factors(lon, lat)
    angle = np.radians(f.meridian_convergence)
    co, si = np.cos(angle), np.sin(angle)
    # Projection of a 1 m/s wind integrated for one hour, including y inversion.
    mat = (
        np.stack(
            [
                co * f.parallel_scale,
                -si * f.meridional_scale,
                -si * f.parallel_scale,
                -co * f.meridional_scale,
            ]
        )
        * (3600 / geo.STEP)
    ).astype("f")
    return col, row, mx - WEST[1].start, my - WEST[0].start, mat


def velocity(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Convert earth-relative m/s on the 12 km grid to projected 3 km cells/hour."""
    a, b, c, d = grid()[-1]
    return np.stack([a * u + b * v, c * u + d * v])


def trace(displacement: np.ndarray, v: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Midpoint backtrace and compose maps. A constant field translates exactly."""
    col, row = grid()[:2]
    hx = col - v[0] * (0.5 * dt / STRIDE)
    hy = row - v[1] * (0.5 * dt / STRIDE)
    offset = -dt * sample(v, hx, hy)
    return offset + sample(
        displacement, col + offset[0] / STRIDE, row + offset[1] / STRIDE
    )


def coherent_paths(
    guide: np.ndarray, steering: np.ndarray, *, radar: bool = False
) -> np.ndarray:
    """Track a learned displacement with a single evolving velocity field.

    A pointwise mixture of separately valid maps can fold over itself, e.g.
    when adjacent cloud-top and low-level parcels came from opposite sides
    of a low. Use that map as guidance for a bounded *velocity* increment.
    Regularize the symmetric part of the wind gradient more than rigid
    rotation. The forecast images themselves are never blurred here.
    """
    if (
        guide.shape != steering.shape
        or guide.shape[1:] != (2, HEIGHT, WIDTH)
        or not np.isfinite(guide).all()
        or not np.isfinite(steering).all()
    ):
        raise ValueError("Invalid storm motion")

    def filtered(wind: np.ndarray, radius: float) -> np.ndarray:
        return np.stack([smooth(w, radius) for w in wind])

    paths = np.zeros_like(guide, dtype="f")
    for h in range(1, len(paths)):
        prev = paths[h - 1]
        wind = (steering[h - 1] + steering[h]) * 0.5
        residual = trace(prev, wind) - guide[h]
        # Gradually reduce corrections for the least predictable trajectory.
        wind = wind + bounded(residual / (1.0 + 0.27 * (h - 1)), 15.0)
        # Keep local radar motion at short leads. Longer trajectories
        # represent broad frontal flow rather than individual cloud pixels.
        radius = min(6.0, (1.25 if radar else 2.75) + 0.46 * h)
        limit = 0.25 / radius
        local = filtered(wind, radius)
        uy, ux = np.gradient(local[0] / STRIDE)
        vy, vx = np.gradient(local[1] / STRIDE)
        strain = 0.5 * (np.abs(ux + vy) + np.hypot(ux - vy, uy + vx))
        w = smooth(((strain - limit) / (0.85 * limit)).clip(0, 1), 3.0)
        flow = local + w * (filtered(wind, radius * 2.2) - local)
        paths[h] = trace(prev, flow)
    return paths


def radar_motion(
    old: np.ndarray, now: np.ndarray, elapsed: float
) -> tuple[float, float, float]:
    """Estimate coherent translation from paired echoes with overlap correction.

    Both grids include a missing-data sentinel below -100. Fit only cells
    covered at both times, with a smooth preference for plausible speeds.
    """
    if old.shape != now.shape or not 0.63 < elapsed < 1.37:
        return 0.0, 0.0, 0.0
    f = np.maximum(now.astype("f"), 0)
    g = np.maximum(old.astype("f"), 0)
    if min(np.sum(f >= 5), np.sum(g >= 5)) < 50:
        return 0.0, 0.0, 0.0
    a = (now > -100).astype("f")
    b = (old > -100).astype("f")
    f = smooth(f, 1.5) * a
    g = smooth(g, 1.5) * b
    n = round(37 * elapsed)

    def cross(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return cv2.matchTemplate(np.pad(x, n), y, cv2.TM_CCORR)

    # Only the intersection of the two sampled footprints counts.
    p = cross(f * f, b)
    q = cross(a, g * g)
    dot = cross(f, g)
    den = np.sqrt(p.clip(1.0) * q.clip(1.0))
    yy, xx = np.indices(den.shape) - n
    score = np.where(
        (p > 0.35 * (f * f).sum()) & (q > 0.35 * (g * g).sum()),
        dot / den - 0.06 * (xx**2 + yy**2) / n**2,
        -1.0,
    )
    i, j = np.unravel_index(np.argmax(score), score.shape)
    trust = np.clip((score[i, j] - 0.28) / 0.52, 0, 1)
    return float(xx[i, j] / elapsed), float(yy[i, j] / elapsed), float(trust)


@dataclass(frozen=True)
class LaunchRadar:
    """One pair per site. Positions describe the top left on the Albers map."""

    frames: np.ndarray
    seconds: np.ndarray
    positions: np.ndarray

    def validate(self, issue: int) -> None:
        t = self.seconds
        if (
            t.shape != self.frames.shape[:2]
            or len(self.frames) != 2
            or self.positions.shape != (len(t[0]), 2)
        ):
            raise ValueError("Expected two observed radar mosaics")
        cutoff = (issue + np.array([[-1], [0]])) * 3600
        if np.any((t != 0) & ((t > cutoff) | (t < cutoff - 1200))):
            raise ValueError("Out-of-time radar observation")

    def mosaic(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keep radar availability independent from the presence of echoes."""
        field = np.zeros((4, geo.HEIGHT, geo.WIDTH), np.float32)
        shifts = np.zeros((3, HEIGHT, WIDTH), np.float32)
        col, row = grid()[:2]
        for i, (j, k) in enumerate(self.positions):
            y = int(j) - geo.NORTH
            x = int(k) - geo.WEST
            h, w = self.frames.shape[-2:]
            if y < 0 or x < 0 or x + w > geo.WIDTH or y + h > geo.HEIGHT:
                raise ValueError("Radar outside imagery halo")
            old, now = self.frames[:, i]
            t0, t1 = self.seconds[:, i]
            view = field[:, y : y + h, x : x + w]
            for n, obs, t in ((0, now, t1), (2, old, t0)):
                valid = (obs > -100) & (t != 0)
                view[n] = np.maximum(
                    view[n], np.where(valid, obs.astype("f") / 20.0, 0).clip(0, 3.5)
                )
                view[n + 1] = np.maximum(view[n + 1], valid)
            if min(t0, t1) <= 0:
                continue
            ux, vy, wgt = radar_motion(old, now, (t1 - t0) / 3600)
            d2 = (col * STRIDE + OFFSET - x - w / 2) ** 2 + (
                row * STRIDE + OFFSET - y - h / 2
            ) ** 2
            wgt = wgt * np.exp(-d2 / (2 * 52**2))
            shifts[0] += ux * wgt
            shifts[1] += vy * wgt
            shifts[2] += wgt
        mean = shifts[:2] / np.maximum(shifts[2], 1.0e-5)
        return field, mean, shifts[2].clip(0, 1)


def observed_flow(
    prev: np.ndarray, now: np.ndarray, valid: np.ndarray, elapsed: float
) -> tuple:
    """Dense IR feature motion between actual scan ends, with a reliability score."""
    if not 0.22 < elapsed < 0.8:
        raise ValueError("Unexpected IR interval")

    def half(a: np.ndarray) -> np.ndarray:
        return cv2.resize(a, (WIDTH * 2, HEIGHT * 2), interpolation=cv2.INTER_AREA)

    def frame(a: np.ndarray) -> np.ndarray:
        return ((half(a) - 206) * 2.7).clip(0, 255).astype("uint8")

    # Reverse lookup gives motion at the latest time. Invert to forward velocity.
    recent, older = frame(now), frame(prev)
    reverse = cv2.calcOpticalFlowFarneback(
        recent, older, None, 0.55, 5, 15, 4, 7, 1.5, 0
    )
    yy, xx = np.indices(recent.shape, dtype="f")
    px = xx + reverse[..., 0]
    py = yy + reverse[..., 1]
    diff = half(now) - sample(half(prev), px, py)
    ok = (half(valid) > 0.98) & (sample(half(valid), px, py, edge=False) > 0.98)
    contrast = smooth(np.abs(half(now) - smooth(half(now), 3)), 2)
    confidence = ok * np.minimum(contrast / 1.6, 1.0) * np.exp(-0.5 * (diff / 6) ** 2)
    speed = np.hypot(*reverse.transpose(2, 0, 1)) * 2 / elapsed
    confidence *= np.clip((66 - speed) / 20, 0, 1)

    def down(a: np.ndarray) -> np.ndarray:
        return cv2.resize(
            smooth(a.astype("f"), 3.5), (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
        )

    den = down(confidence)
    v = (
        np.stack([down(-z * confidence) for z in reverse.transpose(2, 0, 1)])
        * (2 / elapsed)
        / den.clip(0.10)
    )
    return (
        bounded(v, 48.0),
        (den / 0.65).clip(0, 1),
        cv2.resize((diff * ok).astype("f"), (geo.WIDTH, geo.HEIGHT)),
    )


def speeds(
    state: np.ndarray,
    cloud: np.ndarray,
    conf: np.ndarray,
    radar: np.ndarray,
    reliable: np.ndarray,
) -> np.ndarray:
    """Three different steering layers, plus a radar-tracked precipitation layer.

    GOES motion is a proxy for cloud movement, never an observed surface wind.
    Limit its innovation and carry it along the flow with declining influence.
    """
    col, row, mx, my, _ = grid()
    result = []
    residual = None
    r_residual = None
    for h, z in enumerate(state):
        u, v = sample(z[[19, 20]], mx, my)
        mid = velocity(u, v)
        low = velocity(*sample(z[[14, 15]], mx, my))
        high = velocity(*sample(z[[22, 23]], mx, my))
        path = 0.65 * mid + 0.20 * low + 0.15 * high
        if h == 0:
            residual = bounded(cloud - path, 27) * conf
        else:
            adv = path / STRIDE
            residual = sample(residual, col - adv[0], row - adv[1])
        drift = residual * np.exp(-h / 8.0)
        main = path + 0.76 * drift
        slow = 0.63 * low + 0.37 * mid + 0.35 * drift
        fast = 0.67 * high + 0.33 * mid + 0.60 * drift
        rain = 0.73 * main + 0.27 * slow
        if h == 0:
            r_residual = bounded(radar - rain, 24) * reliable
        else:
            r_residual = sample(
                r_residual, col - rain[0] / STRIDE, row - rain[1] / STRIDE
            )
        rain = rain + 0.96 * np.exp(-h / 5) * r_residual
        result.append(
            np.stack([bounded(a.astype("f"), 48.0) for a in (main, slow, fast, rain)])
        )
    return np.stack(result)


def displacements(speeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates of each forecast parcel at launch and at the M1's F12."""
    if len(speeds) != 19:
        raise ValueError("Expected F00 through F18")
    disp = np.zeros_like(speeds)
    to12 = np.zeros_like(speeds[:, 0])
    for h in range(1, 19):
        for j in range(speeds.shape[1]):
            v = (speeds[h - 1, j] + speeds[h, j]) * 0.5
            disp[h, j] = trace(disp[h - 1, j], v)
    for h in range(11, -1, -1):
        v = (speeds[h, 0] + speeds[h + 1, 0]) * 0.5
        to12[h] = trace(to12[h + 1], v, -1.0)
    for h in range(13, 19):
        v = (speeds[h, 0] + speeds[h - 1, 0]) * 0.5
        to12[h] = trace(to12[h - 1], v)
    return disp, to12
