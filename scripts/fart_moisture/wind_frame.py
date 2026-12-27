"""Compare station winds, pressure slopes and terrain in the local wind frame.

The unit vector in the predicted direction defines positive along-wind.
The normal points left of it. For a pressure slope (east, north), the
Northern Hemisphere geostrophic direction is (-north, east). Retain the
magnitude of this predictor so a small slope has little leverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scripts.fart_moisture.pressure_dynamics import Operator


def project(
    c: np.ndarray, s: np.ndarray, x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return c * x + s * y, c * y - s * x


def polar(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.hypot(u, v)
    return u / n.clip(1.0e-6), v / n.clip(1.0e-6), n


def error(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Counterclockwise turn needed in radians, masked when undefined."""
    if pred.shape != truth.shape or pred.shape[-1] != 2:
        raise ValueError("Expected matched east/north wind vectors")
    c, s, f = polar(pred[..., 0], pred[..., 1])
    a, b, g = polar(truth[..., 0], truth[..., 1])
    x, y = project(c, s, a, b)
    return np.where((f >= 0.15) & (g >= 5.0), np.arctan2(y, x), np.nan)


def rotate(vectors: np.ndarray, angle: np.ndarray) -> np.ndarray:
    if vectors.shape != (*angle.shape, 2) or not np.isfinite(angle).all():
        raise ValueError("Invalid wind rotation")
    c, s = np.cos(angle), np.sin(angle)
    u, v = vectors[..., 0], vectors[..., 1]
    return np.stack([c * u - s * v, s * u + c * v], -1)


@dataclass
class Frame:
    coords: np.ndarray
    near: Operator
    regional: Operator

    @classmethod
    def build(cls, coords: np.ndarray) -> Frame:
        if (
            coords.ndim != 2
            or coords.shape[1] != 3
            or len(coords) < 96
            or not np.isfinite(coords).all()
        ):
            raise ValueError("Expected finite lon, lat and height")
        return cls(
            coords,
            Operator.create(coords, 120.0, 40),
            Operator.create(coords, 280.0, 96),
        )

    def features(
        self, fields: np.ndarray, lead: np.ndarray, valid: np.ndarray
    ) -> tuple[np.ndarray, list[str]]:
        if (
            fields.shape != (len(lead), 3, len(self.coords), 7)
            or valid.shape != lead.shape
            or not np.isfinite(fields).all()
            or np.any((lead < 13) | (lead > 60))
        ):
            raise ValueError(
                "Expected matched station forecasts for F00, Fxx-6 and Fxx"
            )
        initial, previous, current = np.moveaxis(fields, 1, 0)
        temp, dew, u, v, speed, gust, pres = np.moveaxis(current, -1, 0)
        c, s, mag = polar(u, v)
        notes = {}

        def add(k: str, x: np.ndarray) -> None:
            if k in notes:
                raise ValueError("Duplicate direction input")
            notes[k] = np.broadcast_to(x, u.shape)

        def add_pair(k: str, x: np.ndarray, y: np.ndarray) -> None:
            along, left = project(c, s, x, y)
            add(k + "_along", along)
            add(k + "_left", left)

        local_phase = np.pi / 12 * (valid[:, None] % 24 + self.coords[:, 0] / 15.0)
        month = (2 * np.pi / (24 * 365.2425)) * valid[:, None]
        add("lead", lead[:, None])
        add("speed", speed)
        add("resultant", mag / (speed + 0.35))
        add("weak", np.exp(-mag / 3.0))
        add("gust", gust - speed)
        add("late_low", (1.0 - mag / (speed + 0.35)) * lead[:, None] / 48.0)
        add("direction_east", c)
        add("direction_north", s)
        add("sin2", 2 * c * s)
        add("cos2", c * c - s * s)
        add("temp", temp)
        add("dry", temp - dew)
        add("diurnal", np.sin(local_phase))
        add("noon", np.cos(local_phase))
        add("season", np.cos(month))
        add("transition", np.sin(month))
        add("pressure", pres)
        add("trend", pres - previous[..., 6])
        add("heating", temp - previous[..., 0])
        add_pair("previous", previous[..., 2], previous[..., 3])
        add_pair("initial", initial[..., 2], initial[..., 3])
        add("height", self.coords[:, 2])
        add("latitude", self.coords[:, 1])
        h = self.coords[:, 2][None, :, None]
        _, hx, hy = self.near.apply(h)
        add_pair("slope", hx[..., 0], hy[..., 0])
        for name, op in (("near", self.near), ("wide", self.regional)):
            data = np.stack((pres, pres - previous[..., 6], u, v, temp, dew), -1)
            mu, gx, gy = op.apply(data)
            add_pair(name + "_balanced", -gy[..., 0], gx[..., 0])
            add_pair(name + "_tendency", -gx[..., 1], -gy[..., 1])
            add_pair(name + "_flow", mu[..., 2], mu[..., 3])
            add_pair(name + "_thermal", -gy[..., 4], gx[..., 4])
            add_pair(name + "_moisture", gx[..., 5], gy[..., 5])
            add(name + "_divergence", gx[..., 2] + gy[..., 3])
            add(name + "_spin", gx[..., 3] - gy[..., 2])
            add(name + "_contrast", pres - mu[..., 0])
            add(name + "_difference", temp - mu[..., 4])
        # Strong and weak wind regimes may not share a typical turn.
        for k, x in list(notes.items()):
            if k.endswith("_left"):
                add("weak_" + k, x * np.exp(-mag / 4))
                add("night_" + k, x * np.cos(local_phase))
        return np.stack(list(notes.values()), -1).astype("f"), list(notes)
