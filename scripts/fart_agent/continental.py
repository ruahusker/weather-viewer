"""Single-domain analysis for a private four-hour continental storm forecast.

Work on the entire padded Albers grid. No independent forecast tiles, learned
forecast products, additional forecasts, or verification data are inputs.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import fft
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from scripts.fart_agent import environment as env
from scripts.fart_agent import files as f
from scripts.fart_agent import footprint, motion

CORE = np.s_[f.PAD : -f.PAD, f.PAD : -f.PAD]
BASE_SPEED = 85.0
EXTRA_SPEED = 15.0


def axes(shape: tuple[int, int]) -> tuple:
    return np.meshgrid(np.arange(shape[1], dtype="f"), np.arange(shape[0], dtype="f"))


def locate(data: dict) -> tuple:
    """The prior observation packer expresses positions relative to the NY halo."""
    parts = []
    for key in footprint.OFFSET:
        z = data[key].copy()
        z[:, :2] += np.array([footprint.X0, footprint.Y0], dtype="f")
        parts.append(z)
    return tuple(parts)


class Interpolate:
    """Estimate station analysis across one domain using a coarse search grid."""

    def __init__(self, shape: tuple[int, int]) -> None:
        self.step = 4
        self.fx, self.fy = (v / self.step for v in axes(shape))
        self.nodes = np.stack(
            np.meshgrid(np.arange(0, shape[1] + 4, 4), np.arange(0, shape[0] + 4, 4)),
            -1,
        )
        self.last = None
        self.w = None
        self.ids = None

    def field(
        self, points: np.ndarray, values: np.ndarray, soft: int, near: int
    ) -> np.ndarray:
        good = np.isfinite(values)
        if good.sum() < 3:
            raise ValueError("Missing analysis support")
        key = (id(points), good.tobytes(), soft, near)
        if key != self.last:
            dist, idx = cKDTree(points[good, :2]).query(
                self.nodes, k=min(near, int(good.sum()))
            )
            self.ids = np.flatnonzero(good)[idx]
            w = (dist**2 + soft**2) ** -1.5
            self.w = w / w.sum(-1, keepdims=True)
            self.last = key
        mean = np.sum(values[self.ids] * self.w, axis=-1)
        return cv2.remap(
            mean.astype("f"),
            self.fx,
            self.fy,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    def surface(self, points: np.ndarray, obs: np.ndarray, z: np.ndarray) -> np.ndarray:
        t, d, u, v, p = obs.T
        return np.stack(
            [
                self.field(points, t + 0.0055 * points[:, 2], 8, 8) - 0.0055 * z,
                self.field(points, d + 0.0018 * points[:, 2], 8, 8) - 0.0018 * z,
                self.field(points, u, 10, 9),
                self.field(points, v, 10, 9),
                self.field(points, p, 12, 9),
            ]
        )


def analyze(data: dict) -> env.Air:
    z = data["terrain"]
    obs = Interpolate(z.shape)
    stations, balloons = locate(data)
    early = obs.surface(stations, data["surface"][0], z)
    now = obs.surface(stations, data["surface"][-1], z)
    aloft = np.stack(
        [
            np.stack([obs.field(balloons, v, 40, 6) for v in level.T])
            for level in data["levels"].transpose(1, 0, 2)
        ]
    )
    pressure, warm, vapor, hum, steering, low = env.column(z, now, aloft)
    sy, sx = np.gradient(env.blur(z, 4) / f.RES)
    return env.Air(
        now[0],
        np.minimum(now[1], now[0]),
        pressure,
        z,
        warm,
        hum,
        vapor,
        steering,
        low,
        env.convergence(low).clip(-0.35, 0.35),
        (low[0] * sx + low[1] * sy).clip(-600, 600),
        ((now[:2] - early[:2]) / 2).clip(-1.5, 1.5),
        ((now[-1] - early[-1]) / 2).clip(-4, 4),
    )


def track(previous: np.ndarray, latest: np.ndarray, steering: np.ndarray) -> tuple:
    """Weighted radar correlation on shared samples. Fall back to measured winds."""
    a, b = [np.clip(v, 0, 50).astype("f") for v in (previous, latest)]
    r = motion.RADIUS
    edge = r + motion.SEARCH
    cy, cx = [np.arange(edge, n - edge + 1, motion.STEP) for n in a.shape]
    scores = np.empty((3, len(cy), len(cx)), dtype="f")
    for i, y in enumerate(cy):
        for j, x in enumerate(cx):
            src = a[y - edge : y + edge, x - edge : x + edge]
            target = b[y - r : y + r, x - r : x + r]
            prior = steering[:, y, x]
            if np.isfinite(target).any() and np.isfinite(src).any():
                flow, score = motion.correlate(src, target, prior)
                scores[:, i, j] = *flow, score
            else:
                scores[:, i, j] = *prior, 0.0
    x, y = axes(a.shape)
    mx, my = (x - edge) / motion.STEP, (y - edge) / motion.STEP

    def spread(v: np.ndarray) -> np.ndarray:
        return cv2.remap(
            env.blur(v, 0.9), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    weight = spread(scores[2])
    raw = np.stack([spread(u * scores[2]) for u in scores[:2]]) / np.maximum(
        weight, 1e-4
    )
    dist = np.minimum.reduce([x, y, a.shape[1] - 1 - x, a.shape[0] - 1 - y])
    w = np.clip(weight * 1.65, 0, 0.96) * np.clip(dist / 60, 0, 1)
    return raw * w + steering * (1 - w), w


def extend(rate: np.ndarray) -> np.ndarray:
    """Use a normalized neighborhood at increasing scales in unsampled air.

    Never copy the value of one nearest radar pixel along its entire normal.
    The initial measurement mask remains independent of this estimate.
    """
    seen = np.isfinite(rate)
    if np.isinf(rate).any() or not seen.any() or (rate[seen] < 0).any():
        raise ValueError("Invalid initial echo rain")
    if seen.all():
        return rate.copy()
    weight = seen.astype("f")
    num = np.where(seen, rate, 0).astype("f")
    distance = distance_transform_edt(~seen).astype("f")
    filled = np.zeros_like(num)
    residual = (~seen).astype("f")
    for sigma in (4.0, 12.0, 32.0):
        den = env.blur(weight, sigma)
        amount = env.blur(num, sigma)
        confidence = np.clip((den - 0.01) / 0.22, 0, 1)
        filled += residual * confidence * amount / np.maximum(den, 0.01)
        residual *= 1 - confidence
    return np.where(seen, num, filled * np.exp(-distance / 35)).astype("f")


def echoes(radar: np.ndarray, air: env.Air) -> motion.Echo:
    if radar.shape != (3, 2, *air.p.shape) or np.isinf(radar).any():
        raise ValueError("Mismatched observations")
    a, b, c = radar[:, 0]
    earlier, pq = track(a, b, air.steering)
    latest, lq = track(b, c, air.steering)
    x, y = axes(c.shape)
    u, v = x - latest[0] / f.RES, y - latest[1] / f.RES
    old = np.stack([motion.at(k, u, v) for k in earlier])
    w = 0.24 * motion.at(pq, u, v)
    flow = latest * (1 - w) + old * w

    def smoothed(z: np.ndarray) -> np.ndarray:
        return motion.weighted(np.maximum(z, 0), 6.0)

    before = motion.at(smoothed(a), u - old[0] / f.RES, v - old[1] / f.RES)
    prev = motion.at(smoothed(b), u, v)
    change = (
        0.72 * np.nan_to_num(smoothed(c) - prev) + 0.28 * np.nan_to_num(prev - before)
    ) * lq
    low = motion.rain(radar[-1, 1])
    high = extend(np.fmax(motion.rain(c), low))
    return motion.Echo(
        high,
        np.where(np.isfinite(low), low, 0.57 * high),
        np.stack(motion.limited(*flow)),
        lq,
        change.clip(-7, 7),
        np.isfinite(c),
        old,
    )


def conversion(data: dict) -> tuple:
    """One continuous surface of prior gauge/radar bias with shrinkage to unity."""
    sites, _ = locate(data)
    obs = data["radar"]
    h, w = obs.shape[-2:]
    x, y = sites[:, :2].round().astype("i4").T
    use = (x >= f.PAD) & (x < w - f.PAD) & (y >= f.PAD) & (y < h - f.PAD)
    x, y = x[use], y[use]
    prior = motion.rain(obs[:, 1, y, x])
    marker = 0.5 * (prior[:-1] + prior[1:])
    gauge = data["gauges"][1:, use]
    keep = np.isfinite(gauge) & np.isfinite(marker)
    if np.any(gauge[keep] < 0):
        raise ValueError("Negative gauge accumulation")
    # Low-resolution kernel for the calibration surface only. At a station,
    # its interval has weight one. It falls to exp(-1/2) at 150 km.
    s = 6
    nx, ny = (w + s - 1) // s + 1, (h + s - 1) // s + 1
    xx, yy = axes((h, w))
    fx, fy = xx / s, yy / s
    width = 150.0 / f.RES / s

    def expand(value: np.ndarray) -> np.ndarray:
        src = np.zeros((ny, nx), dtype="f")
        np.add.at(
            src,
            ((y / s).round().astype(int), (x / s).round().astype(int)),
            np.where(keep, value, 0).sum(0),
        )
        src = gaussian_filter(src, width, mode="constant") * (2 * np.pi * width * width)
        return cv2.remap(src, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    return np.clip((25 + expand(gauge)) / (25 + expand(marker)), 0.25, 2).astype(
        "f"
    ), int(keep.sum())


def project(wind: np.ndarray, core: tuple = CORE) -> np.ndarray:
    """One nondivergent pattern motion across the whole computational grid."""
    if wind.ndim != 3 or wind.shape[0] != 2 or not np.isfinite(wind).all():
        raise ValueError("Missing pattern wind")
    u, v = (env.blur(z, 4).astype("d") for z in wind)
    edge = 64

    def axis(n: int) -> np.ndarray:
        m = fft.next_fast_len(n + 2 * edge)
        win = np.ones(m)
        win[:edge] = np.sin(0.5 * np.pi * np.arange(edge) / edge) ** 2
        after = m - n - edge
        win[-after:] = np.sin(0.5 * np.pi * np.arange(after)[::-1] / after) ** 2
        return win

    win_y, win_x = map(axis, u.shape)
    taper = win_y[:, None] * win_x
    fy = fft.fftfreq(len(win_y))[:, None]
    fx = fft.rfftfreq(len(win_x))[None, :]
    pad = tuple((edge, m - n - edge) for m, n in zip(taper.shape, u.shape, strict=True))

    def forward(a: np.ndarray) -> np.ndarray:
        return fft.rfft2(np.pad(a - a.mean(), pad, mode="edge") * taper, workers=1)

    a, b = forward(u), forward(v)
    grad = (fx * a + fy * b) / np.maximum(fx * fx + fy * fy, 1e-12)

    def recover(z: np.ndarray, raw: np.ndarray) -> np.ndarray:
        peeled = fft.irfft2(z, s=taper.shape, workers=1)[
            edge : edge + raw.shape[0], edge : edge + raw.shape[1]
        ]
        return peeled + np.mean((raw - peeled)[core])

    ux, vy = recover(a - fx * grad, u), recover(b - fy * grad, v)
    bound = max(1.0, float(np.hypot(ux, vy).max()))
    return (np.stack((ux, vy)) * min(1.0, BASE_SPEED / bound)).astype("f")
