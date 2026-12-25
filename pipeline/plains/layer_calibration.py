"""Link the pressure maps to our own independently forecast surface state.

All weights are small regressions fitted on earlier paired balloon launches.
Operate on the same scalar inputs for a single sounding or a whole chart.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .columns import GRAVITY, RD, limit_pressure
from .coverage import HORIZON
from .products import LEVELS, rh

VERSION = 1
# Fixed centers and scales in deg C, percent, knots, and meters.
CENTER = np.array(
    [
        [10, 2, 57, 18, 780],
        [8, -2, 53, 22, 1480],
        [0, -13, 47, 25, 3060],
        [-16, -31, 41, 34, 5680],
        [-27, -42, 35, 43, 7320],
        [-42, -56, 33, 52, 9330],
        [-50, -64, 28, 54, 10540],
        [-55, -71, 19, 60, 11980],
    ],
    np.float32,
)
MAIN = 17
WIDTH = MAIN + 15
TARGETS = 7


def context(ground: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Estimate how well the 925 hPa forecast and the ground state agree."""
    ps, ts, ds, us, vs, zs = ground.T
    t, d, u, v, z = forecast[:, 0].T

    def virtual(temp: np.ndarray, dew: np.ndarray, pressure: float | np.ndarray) -> np.ndarray:
        vapor = 6.112 * np.exp(17.67 * dew / (dew + 243.5))
        return (273.15 + temp) / (1 - 0.378 * vapor / pressure)

    # Hypsometric estimate with the mean virtual temperature of the shallow layer.
    tv = 0.5 * (virtual(ts, ds, ps) + virtual(t, d, 925.0))
    height = zs + (RD / GRAVITY) * tv * np.log(ps / 925.0)
    return np.column_stack(
        (
            (height - z) / 20,
            (ts + 0.0065 * zs - t - 5) / 5,
            (ds - d) / 5,
            (us - u) / 10,
            (vs - v) / 10,
            (zs - 350) / 250,
            (rh(ts, ds) - 60) / 25,
        )
    ).astype(np.float32)


def clock(valid: np.ndarray, lead: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    annual = valid * (2 * np.pi / (24 * 365.2425))
    # Smoothly interpolate between 00 and 12 UTC, the verification times.
    return np.column_stack(
        (
            np.ones(len(valid)),
            -np.cos((valid % 24) * np.pi / 12),
            (np.clip(lead, 0, horizon) - horizon / 2) / (horizon / 2),
            np.cos(annual),
            np.sin(annual),
        )
    ).astype(np.float32)


def predictors(k: int, fields: np.ndarray, link: np.ndarray, time: np.ndarray) -> np.ndarray:
    t, dew, u, v, z = fields.T
    t0, d0, r0, s0, z0 = CENTER[k]
    speed = np.hypot(u, v)
    a = (t - t0) / 9
    b = (dew - d0) / 10
    r = (rh(t, dew) - r0) / 21
    w = (speed - s0) / 15
    un, vn = u / speed.clip(5), v / speed.clip(5)
    hour, age = time[:, 1:3].T
    terms = [time, a, b, r, (z - z0) / 125, w, un, vn, w * w * 0.5, r * r, a * r, r * age, w * age]
    if k < 3:
        # Keep the terrain and surface predictors in the lower troposphere.
        height, st, sd, su, sv = link[:, :5].T
        terms.extend(
            [
                link,
                height * age,
                st * age,
                st * hour,
                st * w,
                sd * w,
                sd * r,
                su * un + sv * vn,
                sv * un - su * vn,
            ]
        )
    return np.column_stack(terms).clip(-3, 3)


def difference(f: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Forecast errors, including speed, along-wind and cross-wind components."""
    t, d, u, v, z = f.T
    a, b, c, e, h = obs.T
    speed = np.hypot(u, v)
    unit = speed.clip(1.0)
    return np.column_stack(
        (
            t - a,
            d - b,
            rh(t, d) - rh(a, b),
            speed - np.hypot(c, e),
            ((u - c) * u + (v - e) * v) / unit,
            ((v - e) * u - (u - c) * v) / unit,
            z - h,
        )
    )


def adjust(fields: np.ndarray, residual: np.ndarray, gain: np.ndarray) -> np.ndarray:
    """Dampen and cap corrections to avoid artifacts in new weather regimes."""
    t, d, u, v, _ = fields.T
    dt, dd, dr, ds, along, side, dz = residual.T
    thermal, wind, height = gain
    out = fields.copy()
    if thermal:
        out[:, 0] -= thermal * 0.65 * dt.clip(-1.25, 1.25)
        target = (rh(t, d) - dr.clip(-14, 14)).clip(1, 100)
        f = np.log(target / 100) / 17.625 + out[:, 0] / (243.04 + out[:, 0])
        lifted = 243.04 * f / (1 - f)
        out[:, 1] += thermal * 0.68 * (0.35 * (lifted - d) - 0.65 * dd).clip(-3, 3)
        out[:, 1] = np.minimum(out[:, 0], out[:, 1])
    if wind:
        speed = np.hypot(u, v)
        shift = (0.4 * ds + 0.6 * along).clip(-6, 6)
        scale = (1 - wind * 0.78 * shift / speed.clip(4)).clip(0.65, 1.45)
        turn = wind * 0.8 * side.clip(-5, 5) / speed.clip(6)
        out[:, 2] = scale * u + turn * v
        out[:, 3] = scale * v - turn * u
    if height:
        out[:, 4] -= height * 0.85 * dz.clip(-19, 19)
    return out


@dataclass
class LayerCalibration:
    weights: np.ndarray
    gains: np.ndarray
    info: dict
    horizon: int = HORIZON

    def reconcile(self, ground: np.ndarray, upper: np.ndarray, valid: np.ndarray, lead: np.ndarray) -> None:
        """Apply the same correction in place to published maps and extracted profiles."""
        for i in range(0, len(ground), 8192):
            rows = slice(i, i + 8192)
            upper[rows] = self.apply(ground[rows], upper[rows], valid[rows], lead[rows])
        limit_pressure(ground, upper)

    def apply(
        self, ground: np.ndarray, upper: np.ndarray, valid: np.ndarray, lead: np.ndarray
    ) -> np.ndarray:
        if len(upper) != len(ground) or len(valid) != len(ground) or len(lead) != len(ground):
            raise ValueError("Mismatched upper-air calibration rows")
        result = upper.copy()
        time = clock(valid, lead, self.horizon)
        link = context(ground, upper)
        # Temperature and wind adjustments have launch-time labels only. Ease
        # them at the intermediate hours and over high western terrain where
        # the lower-level gradients are poorly constrained by the six sites.
        confidence = (0.6 + 0.4 * time[:, 1] ** 2) * np.clip((1350 - ground[:, 5]) / 500, 0.25, 1)
        for k, gain in enumerate(self.gains):
            if gain.any():
                x = predictors(k, upper[:, k], link, time)
                residual = x @ self.weights[k, : x.shape[1]]
                residual[:, :6] *= confidence[:, None]
                result[:, k] = adjust(upper[:, k], residual, gain)
        if not np.isfinite(result).all() or np.any(np.diff(result[..., 4], axis=1) < 100):
            raise ValueError("Invalid corrected profile")
        return result

    def save(self, path: Path) -> None:
        dest = path.with_suffix(".tmp")
        with dest.open("wb") as f:
            np.savez(
                f,
                weights=self.weights,
                gains=self.gains,
                info=json.dumps(self.info, allow_nan=False),
                version=VERSION,
            )
        dest.replace(path)

    @classmethod
    def load(cls, path: Path, *, horizon: int = HORIZON) -> LayerCalibration:
        with np.load(path, allow_pickle=False) as f:
            if int(f["version"]) != VERSION:
                raise ValueError("Unknown pressure calibration format")
            model = cls(f["weights"], f["gains"], json.loads(str(f["info"])), horizon)
        if (
            model.weights.shape != (len(LEVELS), WIDTH, TARGETS)
            or model.gains.shape != (len(LEVELS), 3)
            or not np.isfinite(model.weights).all()
            or not np.all((model.gains >= 0) & (model.gains <= 1))
        ):
            raise ValueError("Invalid pressure calibration")
        return model
