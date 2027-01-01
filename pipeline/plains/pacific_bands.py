"""Observation-only predictors for the private r38 Pacific rain-band decoder.

An input scene is restricted to a launch analysis, forecasts initialized from
that analysis and completed observations. In particular there is no future
radar accessor and no expected-QPF input. Stacks of site windows and maps use
the same trajectory and channel builder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import pacific_cloud as cloud
from . import pacific_imagery as geo
from . import pacific_transport as tr
from .neural_atmos_v3 import decode_atms_ctx

VERSION = "r38-scene-1"
FINE = 16
COARSE = 48
SCALE = 30.0
RADAR = slice(10, 16)
CLOUD = slice(33, 38)


def encode(a: np.ndarray) -> np.ndarray:
    if not np.isfinite(a).all():
        raise ValueError("Non-finite predictor")
    return np.rint(a * SCALE).clip(-127, 127).astype(np.int8)


@dataclass(frozen=True)
class Target:
    """Each requested window has dimensions divisible by four."""

    xx: np.ndarray
    yy: np.ndarray
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def make(cls, rows: np.ndarray, cols: np.ndarray) -> Target:
        if (
            rows.ndim != 2
            or rows.shape != cols.shape
            or any(n % 4 for n in rows.shape)
            or np.any(np.diff(rows.reshape(-1, 4, rows.shape[1]), axis=1) != 1)
            or np.any(np.diff(cols.reshape(cols.shape[0], -1, 4), axis=2) != 1)
        ):
            raise ValueError("Invalid 3 km lattice")
        xx = cols.astype("f") - geo.WEST
        yy = rows.astype("f") - geo.NORTH
        x = xx[::4, ::4] / 4
        y = yy[::4, ::4] / 4
        return cls(xx, yy, x, y)

    def coords(self, field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = tr.sample(field, (self.xx - tr.OFFSET) / 4, (self.yy - tr.OFFSET) / 4)
        return self.xx + dx, self.yy + dy


def parcel_physics(z: np.ndarray) -> np.ndarray:
    """Moisture, deformation and rotation in the evolving lower troposphere.

    Deformation components and convergence are in inverse hours on a
    north-up 12 km grid. Cyclonic vorticity is positive despite downward rows.
    """
    _, _, mx, my, _ = tr.grid()
    u, v = tr.velocity(*tr.sample(z[[14, 15]], mx, my)) / tr.STRIDE
    uy, ux = np.gradient(u)
    vy, vx = np.gradient(v)
    pressure = tr.sample(z[0], mx, my)
    py, px = np.gradient(pressure)
    curvature = np.gradient(px, axis=1) + np.gradient(py, axis=0)
    temp, dew = tr.sample(z[[17, 18]], mx, my)
    moist = -np.maximum(0, temp - dew + 10.0)
    gy, gx = np.gradient(moist)
    # Dry advection in the 850-to-700 hPa shear, relative to the moist layer.
    u7, v7 = tr.velocity(*tr.sample(z[[19, 20]], mx, my)) / tr.STRIDE
    dry = (u7 - u) * gx + (v7 - v) * gy
    return np.stack(
        [
            -(ux + vy) * 18,
            (uy - vx) * 15,
            (ux - vy) * 14,
            (uy + vx) * 14,
            curvature * 35,
            px * 3,
            py * 3,
            dry * 0.8,
        ]
    )


class Scene:
    """A single issue. Both training and full-grid inference call features()."""

    @torch.inference_mode()
    def __init__(
        self,
        issue: int,
        data: dict,
        goes: dict,
        raw: tr.LaunchRadar,
        model: cloud.CloudEvolution,
        *,
        branch: int = 2,
    ) -> None:
        if int(data["issue"]) != issue or int(goes["hours"]) != issue:
            raise ValueError("Misaligned launch")
        raw.validate(issue)
        self.launch_radar = raw
        times = np.asarray(goes["clocks"])
        cutoff = issue * 3600 - np.array(geo.OFFSETS) * 60
        if times.shape != (6, 2) or not np.all(
            (times[:, 0] >= cutoff - 720)
            & (times[:, 0] <= cutoff)
            & (times[:, 0] <= times[:, 1])
            & (times[:, 1] <= issue * 3600)
        ):
            raise ValueError("Invalid satellite issue clocks")
        a = goes["data"]
        if a.dtype != np.uint8 or a.shape != (6, geo.HEIGHT, geo.WIDTH):
            raise ValueError("Unexpected GOES measurements")
        self.issue = issue
        self.state = data["state"].astype("f")
        all_drivers = data["driver"]
        if all_drivers.ndim == 4:
            if branch != 2:
                raise ValueError("The compact training archive has no comparators")
            self.driver = all_drivers.astype("f")
        else:
            self.driver = all_drivers[branch].astype("f")
        if self.state.shape != (19, 27, 128, 144) or self.driver.shape != (
            19,
            18,
            128,
            144,
        ):
            raise ValueError("Invalid Pacific column")
        if branch != 2:
            # Sensitivity: use the comparator's physical drivers and steering.
            # Other levels remain from the same initialized column. A complete
            # ablation instead supplies an independently rolled state.
            self.state[:, [19, 20, 14, 15]] = self.driver[:, 14:18]
            self.state[:, :6] = data["surface"][branch]
        self.radar, movement, reliability = raw.mosaic()
        self.reliability = reliability.astype("f")
        elapsed = (times[0, 0] - times[4, 0]) / 3600
        valid = a > 0
        temps = 190 + (a.astype("f") - 1) * 0.55
        now = np.where(valid[0], temps[0], 273.0)
        prev = np.where(valid[4], temps[4], now)
        drift, trust, trend = tr.observed_flow(
            prev, now, (valid[0] & valid[4]).astype("f"), elapsed
        )
        self.trust = trust
        self.velocity = tr.speeds(self.state, drift, trust, movement, reliability)
        self.paths, self.to12 = tr.displacements(self.velocity)
        self.current_age = (issue * 3600 - times[0, 0]) / 3600.0
        self.radar_age = (
            float(np.median((issue * 3600 - raw.seconds[1][raw.seconds[1] > 0]) / 3600))
            if (raw.seconds[1] > 0).any()
            else 0.0
        )
        self.thermal = np.stack(
            [
                (now - 273) / 18,
                np.where(valid[1], (temps[1] - 253) / 12, 0),
                np.where(valid[2], (temps[2] - 236) / 8, 0),
                np.where(valid[3] & valid[0], (now - temps[3]) / 2.5, 0),
                (now - tr.smooth(now, 2.0)) / 5,
                (now - tr.smooth(now, 9.0)) / 10,
                trend * (0.5 / elapsed) / 5.0,
                valid[:4].all(0).astype("f"),
            ]
        ).astype("f")
        ir = torch.from_numpy(data["ir"][None])
        flow = torch.from_numpy(data["motion"][None])
        context = cloud.fields(ir, flow, cloud.clock_fields(torch.tensor([issue])))
        predicted = model(context)[0].cpu().numpy()
        predicted[3:] = 1 / (1 + np.exp(-np.clip(predicted[3:], -30, 30)))
        self.guide = predicted
        self.raw_mw = data["mw"]
        self.microwave = decode_atms_ctx(self.raw_mw[None])[0]
        self.origin = tr.grid()[2:4]

    def high(self, h: int, target: Target) -> np.ndarray:
        paths = self.paths[h]

        def loc(k: int, age: float) -> tuple:
            return target.coords(paths[k] - age * self.velocity[0, k])

        main = loc(0, self.current_age)
        slow = loc(1, self.current_age)
        fast = loc(2, self.current_age)
        rain = loc(3, self.radar_age)
        older = loc(3, self.radar_age + 1)
        return np.concatenate(
            [
                tr.sample(self.thermal, *main, edge=False),
                tr.sample(self.thermal[:1], *slow, edge=False),
                tr.sample(self.thermal[:1], *fast, edge=False),
                tr.sample(self.radar[:2], *rain, edge=False),
                tr.sample(self.radar[2:], *older, edge=False),
                tr.sample(self.radar[:2], *main, edge=False),
            ]
        )

    def low(self, h: int, target: Target) -> np.ndarray:
        x, y = target.x, target.y

        def atlas(dx: np.ndarray | float = 0.0, dy: np.ndarray | float = 0.0) -> tuple:
            return tuple(tr.sample(a, x + dx / 4, y + dy / 4) for a in self.origin)

        mx, my = atlas()
        z = self.state[h]
        d = self.driver[h]
        seed = tr.sample(self.paths[h, 0], x, y)
        sx, sy = atlas(*seed)
        dest = tr.sample(self.to12[h], x, y)
        gx, gy = atlas(*dest)
        # Separate the M1's 12 h prediction from scan-time diagnostics.
        water = tr.sample(self.microwave, sx, sy)
        src = tr.sample(self.guide, gx, gy)
        p, t, td, u, v, t9, d9, t8, d8, t7, d7 = tr.sample(
            z[[0, 1, 2, 3, 4, 7, 8, 12, 13, 17, 18]], mx, my
        )
        raw = tr.sample(d, mx, my)
        pressure = tr.sample(self.state[max(0, h - 3), 0], mx, my)
        summary = [
            (h - 9) / 9.0,
            np.exp(-h / 4.0),
        ]
        clock = np.stack([np.full_like(x, f) for f in summary])
        fields = np.stack(
            [
                p / 10,
                (p - pressure) / 3,
                t / 12,
                (t - td + 10) / 9,
                u / 9,
                v / 9,
                (t9 - d9 + 10) / 10,
                (t8 - d8 + 10) / 10,
                (t7 - d7 + 10) / 10,
                d8 / 10,
                d7 / 10,
                (t8 - t7) / 6,
                raw[1] * 2,
                raw[2] * 2,
                raw[4],
                raw[6] * 5,
                raw[7] * 7,
                raw[8] * 6,
                raw[9] * 7,
                raw[10],
                raw[12] * 8,
                (raw[14] - raw[16]) / 9,
                (raw[15] - raw[17]) / 9,
            ]
        )
        # Keep lead and pressure separate from radar availability. Include
        # deformation, cold cloud and dry slot probabilities, ATMS age and mask.
        motion = tr.sample(self.velocity[h, 0], x, y)
        upstream = (x + seed[0] / 4, y + seed[1] / 4)
        meta = np.stack(
            [
                motion[0] / 20,
                motion[1] / 20,
                tr.sample(self.trust, *upstream, edge=False),
            ]
        )
        return np.concatenate(
            [clock, fields, tr.sample(parcel_physics(z), x, y), src, water, meta]
        ).astype("f")

    def features(self, h: int, target: Target) -> tuple[np.ndarray, np.ndarray]:
        """Return paired normalized int8 3 km and 12 km predictors."""
        if not 1 <= h <= 18:
            raise ValueError("Forecast hour outside r38")
        fine = self.high(h, target)
        coarse = self.low(h, target)
        if fine.shape[0] != FINE or coarse.shape[0] != COARSE:
            raise ValueError("Inconsistent channels")
        return encode(fine), encode(coarse)
