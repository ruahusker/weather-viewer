"""Resolve competing pressure and wind tendencies in FART's own air columns.

The input is a preliminary FART atmospheric state, never a gridded analysis
from another provider. The projection acts on column mass flux, in Albers
equal-area coordinates. It diagnoses vertical motion, moisture convergence,
and the water available to precipitate. It does not solve the full primitive
equations or replace observed precipitation measurements.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.fft import dstn, idstn
from scipy.ndimage import distance_transform_edt

from pipeline.plains.kinematics import KNOT, Geometry
from pipeline.plains.observations import LEVELS
from pipeline.plains.thermo import mixing

PRESSURE = np.array(LEVELS, dtype="f")
TOP = np.r_[0.5 * (PRESSURE[1:] + PRESSURE[:-1]), 150.0].astype("f")
# Trust FART's pressure tendency. The adjustment scale equals the column
# transport uncertainty divided by its pressure tendency uncertainty.
# E.g. 750 hPa * 2 m/s / (1.2 hPa/h / 3600 s/h) = 4500 km.
RADIUS = 4500000.0
LABELS = (
    "supply",
    "delivered",
    "moisture_convergence",
    "lift",
    "relative_humidity",
    "moisture_deficit",
    "column_water",
    "upslope",
    "motion_x",
    "motion_y",
    "pressure_tendency",
    "wind_change",
    "source_ensemble",
    "warm_source",
    "deep_lift",
    "lower_rh",
)


def pad(mask: np.ndarray) -> tuple:
    if mask.dtype != bool or not mask.any():
        raise ValueError("No active atmosphere")
    rr, cc = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return (rr[~mask], cc[~mask])


def faces(q: np.ndarray, axis: int) -> np.ndarray:
    """Centered mass flux through shared faces. The outermost flux is open."""
    a = np.swapaxes(q, 0, axis)
    out = np.empty((len(a) + 1, *a.shape[1:]), "f")
    out[1:-1] = (a[1:] + a[:-1]) * 0.5
    out[0], out[-1] = a[0], a[-1]
    return np.swapaxes(out, 0, axis)


def tendency(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
    return np.diff(qx, axis=1) + np.diff(qy, axis=0)


@dataclass
class Projection:
    """Minimize corrections to pressure tendency and horizontal transport.

    B is face divergence in grid coordinates. With a smoothing length of L
    cells and residual r, solve (I + L² B W B.T) s = r on the rectangle.
    Change pressure tendency by -s and face flux by -L² W B.T s. The
    potential is zero at open faces half a cell from the nearest center,
    giving double weight there. Allow outflow instead of forcing all net
    column imbalance into the pressure tendency.
    """

    scale: float
    gain: np.ndarray

    @classmethod
    def create(cls, shape: tuple[int, int], step_m: float) -> Projection:
        if min(shape) < 5 or not 3000 <= step_m <= 60000:
            raise ValueError("Unsupported column geometry")
        eig = [4 * np.sin(np.pi * np.arange(1, n + 1) / (2 * n)) ** 2 for n in shape]
        scale = (RADIUS / step_m) ** 2
        return cls(scale, 1.0 / (1 + scale * (eig[0][:, None] + eig[1][None, :])))

    def solve(self, r: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if r.shape != self.gain.shape or not np.isfinite(r).all():
            raise ValueError("Invalid continuity residual")
        s = idstn(dstn(r.astype("d"), norm="ortho") * self.gain, norm="ortho")
        x = np.zeros((len(r), r.shape[1] + 1), "f")
        y = np.zeros((len(r) + 1, r.shape[1]), "f")
        x[:, 1:-1] = self.scale * np.diff(s, axis=1)
        y[1:-1] = self.scale * np.diff(s, axis=0)
        x[:, 0], x[:, -1] = 2 * self.scale * s[:, 0], -2 * self.scale * s[:, -1]
        y[0], y[-1] = 2 * self.scale * s[0], -2 * self.scale * s[-1]
        return s.astype("f"), x, y


def thick(p: np.ndarray, active: np.ndarray) -> np.ndarray:
    # The first atmospheric layer starts at local surface pressure.
    if not active[..., -1].all() or np.any(active[..., :-1] & ~active[..., 1:]):
        raise ValueError("Non-monotone air mask")
    top = np.where(active, TOP, p[..., None])
    base = np.concatenate((p[..., None], top[..., :-1]), axis=-1)
    return base - top


def specific(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = mixing(t + 273.15, p)
    return q / (1 + q)


def water(t: np.ndarray, q: np.ndarray, loss: np.ndarray) -> np.ndarray:
    p = PRESSURE - np.clip(loss, 0, 110)
    k = (t + 273.15) * (p / PRESSURE) ** np.float32(0.2854)
    limit = specific(k - 273.15, p)
    return np.maximum(0, q - limit) / (1 + 2.5e6**2 * limit / (1004.0 * 461.5 * k * k))


def width(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.35:
        return x
    # Explicit kernel width avoids version-dependent truncation.
    k = int(np.ceil(3 * sigma)) * 2 + 1
    out = cv2.GaussianBlur(x, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
    return out.reshape(x.shape)


class Analysis:
    def __init__(self, g: Geometry, step_m: float):
        self.g = g
        self.step = step_m
        self.neighbor = pad(g.mask)
        self.pressure = Projection.create(g.mask.shape, step_m)

    def fill(self, values: np.ndarray) -> np.ndarray:
        mask = self.g.mask
        x = np.empty((*mask.shape, *values.shape[1:]), "f")
        x[mask] = values
        x[~mask] = x[self.neighbor]
        return x

    def diagnose(
        self,
        ground: np.ndarray,
        upper: np.ndarray,
        dpdt: np.ndarray,
        balanced: bool = True,
    ) -> tuple[np.ndarray, dict]:
        """Temperature in °C, winds kt, pressure hPa, tendency hPa/hour.

        Project before diagnosing trajectory forcing. All times are FART
        forecasts. Tendency must come from the same launch or raw history.
        """
        m = self.g.mask
        n = int(m.sum())
        if (
            ground.shape != (n, 6)
            or upper.shape != (n, len(PRESSURE), 5)
            or dpdt.shape != (n,)
            or not np.isfinite(ground).all()
            or not np.isfinite(dpdt).all()
            or not np.isfinite(upper).all()
        ):
            raise ValueError("Expected a finite raw atmosphere")
        ps = self.fill(ground[:, 0])
        pchange = self.fill(dpdt)
        ok = (
            self.fill(
                (ground[:, 0, None] > PRESSURE) & (upper[..., 4] > ground[:, 5, None])
            )
            > 0.5
        )
        dp = thick(ps, ok)
        # Use common physical length scales across all resolution experiments.
        # A smooth flux avoids treating a mountain pressure-level cutoff as a front.
        sigma = 22500 / self.step

        def flux(c: np.ndarray) -> np.ndarray:
            return width(c * dp, sigma)

        east = flux(self.fill(upper[..., 2]) * KNOT)
        north = flux(self.fill(upper[..., 3]) * KNOT)
        g = self.g
        fx = (east * g.col_east[..., None] + north * g.col_north[..., None]) * 3600
        fy = (east * g.row_east[..., None] + north * g.row_north[..., None]) * 3600
        del east, north
        layer = tendency(faces(fx, 1), faces(fy, 0))
        residual = pchange + layer.sum(-1)
        if balanced:
            s, x, y = self.pressure.solve(residual)
        else:
            s = np.zeros_like(ps)
            x = np.zeros((len(ps), ps.shape[1] + 1), "f")
            y = np.zeros((len(ps) + 1, ps.shape[1]), "f")
        depth = dp.sum(-1)
        # Allocate the correction conservatively among the layer faces.
        correction = tendency(x, y)
        frac = width(dp, sigma)
        frac /= frac.sum(-1, keepdims=True)
        layer += tendency(faces(frac, 1) * x[..., None], faces(frac, 0) * y[..., None])
        change = pchange - s
        after = change + layer.sum(-1)
        if balanced and (
            np.max(np.abs(after)) > 0.01
            or np.max(np.abs(residual + correction - s)) > 0.01
        ):
            raise ValueError("Mass budget did not close")
        # Return cell-centered adjustment in cells/hr for trajectory motion.
        dx = (x[:, 1:] + x[:, :-1]) * 0.5 / depth
        dy = (y[1:] + y[:-1]) * 0.5 / depth
        speed = np.hypot(dx, dy) * (self.step / 3600)
        # Integrate mass upward from the ground. Fractional contribution of
        # the local layer evaluated at its own mandatory pressure level.
        part = np.where(ok, np.clip((PRESSURE - TOP) / np.maximum(dp, 1), 0, 1), 0.0)
        omega = change[..., None] + np.cumsum(layer, axis=-1) - part * layer
        lift = np.where(ok, np.clip(-omega, -110, 110), 0)
        # Only atmospheric levels contribute water. Vapor flux convergence
        # uses the same projected motion as the falling water estimate.
        t = self.fill(upper[..., 0])
        d = self.fill(upper[..., 1])
        q = np.where(ok, specific(np.minimum(d, t), PRESSURE), 0.0)
        qs = specific(t, PRESSURE)
        humidity = np.where(ok, np.clip(q / np.maximum(qs, 1.0e-8), 0, 1), 0)
        factor = np.float32(100.0 / 9.80665)
        mass = dp * factor
        moist = width(q * mass, sigma)
        flow_x = fx / np.maximum(width(dp, sigma), 1.0) + dx[..., None]
        flow_y = fy / np.maximum(width(dp, sigma), 1.0) + dy[..., None]
        del fx, fy
        convergence = -tendency(
            faces((flow_x * moist).sum(-1), 1), faces((flow_y * moist).sum(-1), 0)
        )
        # Include uncertainty in initial humidity. The mixed source is
        # diagnostic only and kept separate from the physical water budget.
        cond = mass * water(t, q, lift)
        envelope = mass * water(t, q + 0.13 * np.maximum(0, qs - q), lift * 1.4 + 25)
        deficit = mass * np.maximum(0, qs - q)
        dry = np.cumsum(deficit, -1) - 0.5 * deficit
        arrived = cond * np.exp(-dry / 8)
        upper_wet = (
            moist
            * (0.1 + humidity**2)
            * np.array([0.05, 0.3, 1, 0.8, 0.3, 0.1, 0.03, 0.01], "f")
        )
        total = upper_wet.sum(-1).clip(min=1.0e-6)
        mx = (upper_wet * flow_x).sum(-1) / total
        my = (upper_wet * flow_y).sum(-1) / total
        # This first stage diagnoses a supply, not a forecast rain rate.
        z = width(self.fill(ground[:, 5]), max(0.6, sigma))
        slope = np.gradient(z, axis=1) * mx + np.gradient(z, axis=0) * my
        lower = np.minimum(dp, np.maximum(ps[..., None] - TOP, 0.0))
        lower *= np.clip((PRESSURE - 550.0) / 150.0, 0, 1)
        result = np.stack(
            [
                cond.sum(-1),
                arrived.sum(-1),
                convergence,
                (lift * dp).sum(-1) / depth,
                (humidity * dp).sum(-1) / depth,
                deficit[..., :3].sum(-1),
                moist.sum(-1),
                slope,
                mx,
                my,
                change,
                speed,
                envelope.sum(-1),
                (cond * (t > 0)).sum(-1),
                lift[..., 2:5].mean(-1),
                (lower * humidity).sum(-1) / np.maximum(1, lower.sum(-1)),
            ],
            -1,
        ).astype("f")
        if not np.isfinite(result).all() or np.any(
            result[..., 1] > result[..., 0] + 1e-6
        ):
            raise ValueError("Invalid precipitation supply")
        result[~m] = 0
        info = {
            "residual_before": float(np.sqrt(np.mean(residual[m] ** 2))),
            "residual_after": float(np.sqrt(np.mean(after[m] ** 2))),
            "wind95": float(np.quantile(speed[m], 0.95)),
            "pressure95": float(np.quantile(abs(s[m]), 0.95)),
            "wet99": float(np.quantile(result[..., 1][m], 0.99)),
        }
        return result, info
