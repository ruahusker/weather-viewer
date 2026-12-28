"""Couple measured low-level moisture flow to a distinct tracked precipitation flow.

Use first-order upwind finite volumes for vapor. Rain particles can cross
vapor cells. Their demand shares the water actually available in each cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.fart_agent import environment as env
from scripts.fart_agent import files as f
from scripts.fart_agent import motion


def nondivergent(wind: np.ndarray) -> np.ndarray:
    """Project *pattern* motion onto smooth area-preserving translations and turns.

    Compression of optical flow alone cannot justify new water. The measured
    air still converges and diverges independently of this displacement.
    """
    if wind.shape != (2, f.SIZE, f.SIZE) or not np.isfinite(wind).all():
        raise ValueError("Unrecognized motion")
    u, v = (env.blur(k, 4).astype("d") for k in wind)
    edge = 64
    win = np.ones(f.SIZE + 2 * edge)
    win[:edge] = np.sin(0.5 * np.pi * np.arange(edge) / edge) ** 2
    win[-edge:] = win[:edge][::-1]
    taper = np.outer(win, win)
    y, x = np.fft.fftfreq(len(win))[:, None], np.fft.rfftfreq(len(win))[None, :]

    def forward(a: np.ndarray) -> np.ndarray:
        return np.fft.rfft2(taper * np.pad(a - a.mean(), edge, mode="edge"))

    a, b = forward(u), forward(v)
    grad = (x * a + y * b) / np.maximum(x * x + y * y, 1.0e-12)

    def back(vector: np.ndarray, mean: float) -> np.ndarray:
        return np.fft.irfft2(vector)[edge:-edge, edge:-edge] + mean

    dx, dy = back(a - x * grad, float(u.mean())), back(b - y * grad, float(v.mean()))
    # Retain the observed mean displacement of the core.
    dx += np.mean((u - dx)[f.CORE])
    dy += np.mean((v - dy)[f.CORE])
    scale = min(1.0, motion.SPEED / max(1.0, float(np.hypot(dx, dy).max())))
    return (np.stack((dx, dy)) * scale).astype("f")


def trajectory(
    wind: np.ndarray,
    drift: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    t: float,
    dt: float,
) -> tuple:
    """A midpoint step through the translating, projected band motion."""
    step = dt / f.RES
    gx = x - drift[0] * (t / f.RES)
    gy = y - drift[1] * (t / f.RES)
    xx = gx + (motion.at(wind[0], gx, gy) - drift[0]) * (step * 0.5)
    yy = gy + (motion.at(wind[1], gx, gy) - drift[1]) * (step * 0.5)
    return x + step * motion.at(wind[0], xx, yy), y + step * motion.at(wind[1], xx, yy)


@dataclass
class Flux:
    x: np.ndarray
    y: np.ndarray
    steps: int
    outside: np.ndarray

    @classmethod
    def create(cls, wind: np.ndarray, base: np.ndarray, dt: float) -> Flux:
        """Use a shorter vapor step when flow could empty a whole cell."""
        if (
            wind.shape != (2, *base.shape)
            or dt <= 0
            or not np.isfinite(wind).all()
            or not np.isfinite(base).all()
            or base.min() < 0
        ):
            raise ValueError("Invalid vapor transport")
        u, v = wind.astype("d") * (dt / f.RES)
        u, v = (
            np.pad(u, ((0, 0), (1, 1)), mode="edge"),
            np.pad(v, ((1, 1), (0, 0)), mode="edge"),
        )
        x, y = 0.5 * (u[:, 1:] + u[:, :-1]), 0.5 * (v[1:] + v[:-1])
        out = (
            np.maximum(x[:, 1:], 0)
            - np.minimum(x[:, :-1], 0)
            + np.maximum(y[1:], 0)
            - np.minimum(y[:-1], 0)
        )
        n = max(1, int(np.ceil(out.max() / 0.95)))
        return cls(x / n, y / n, n, base.astype("d"))

    def step(self, a: np.ndarray) -> tuple:
        """Upwind face fluxes, prescribed observed inflow and free outflow."""
        net = 0.0
        fx, fy = np.empty_like(self.x), np.empty_like(self.y)
        for _ in range(self.steps):
            fx[:, 1:-1] = np.where(self.x[:, 1:-1] >= 0, a[:, :-1], a[:, 1:])
            fx[:, 0] = np.where(self.x[:, 0] >= 0, self.outside[:, 0], a[:, 0])
            fx[:, -1] = np.where(self.x[:, -1] >= 0, a[:, -1], self.outside[:, -1])
            fy[1:-1] = np.where(self.y[1:-1] >= 0, a[:-1], a[1:])
            fy[0] = np.where(self.y[0] >= 0, self.outside[0], a[0])
            fy[-1] = np.where(self.y[-1] >= 0, a[-1], self.outside[-1])
            fx *= self.x
            fy *= self.y
            net += float(fx[:, 0].sum() - fx[:, -1].sum() + fy[0].sum() - fy[-1].sum())
            a = a + (fx[:, :-1] - fx[:, 1:]) + (fy[:-1] - fy[1:])
        if a.min() < -1.0e-9 or not np.isfinite(a).all():
            raise ValueError("Vapor flux exceeds cell content")
        return np.maximum(a, 0), net


@dataclass
class Exchange:
    keys: tuple
    weights: tuple
    shape: tuple
    active: np.ndarray

    @classmethod
    def make(cls, x: np.ndarray, y: np.ndarray) -> Exchange:
        if (
            x.shape != y.shape
            or x.ndim != 2
            or min(x.shape) < 2
            or not np.isfinite(x + y).all()
        ):
            raise ValueError("Invalid parcel coordinates")
        height, width = x.shape
        use = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        xx = x.astype("d").clip(0, width - 1)
        yy = y.astype("d").clip(0, height - 1)
        x0, y0 = (
            xx.astype("i4").clip(max=width - 2),
            yy.astype("i4").clip(max=height - 2),
        )
        dx, dy = xx - x0, yy - y0
        j = (y0 * width + x0).ravel()
        keys = (j, j + 1, j + width, j + width + 1)
        weights = ((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy)
        return cls(keys, weights, x.shape, use)

    def scatter(self, a: np.ndarray) -> np.ndarray:
        value = np.where(self.active, a, 0.0)
        result = sum(
            np.bincount(k, weights=(w * value).ravel(), minlength=a.size)
            for k, w in zip(self.keys, self.weights, strict=True)
        )
        return result.reshape(self.shape)

    def take(
        self, vapor: np.ndarray, reference: np.ndarray, demand: np.ndarray
    ) -> tuple:
        """Limit aggregate demand before partitioning supply back to particles."""
        total = self.scatter(demand)
        fraction = np.clip((vapor / reference - 0.16) / 0.56, 0, 1)
        granted = np.minimum(fraction, vapor / np.maximum(total, 1.0e-12))
        ratio = sum(
            w * granted.ravel()[k].reshape(self.shape)
            for k, w in zip(self.keys, self.weights, strict=True)
        )
        return np.maximum(0, vapor - total * granted), np.where(
            self.active, ratio * demand, 0
        )
