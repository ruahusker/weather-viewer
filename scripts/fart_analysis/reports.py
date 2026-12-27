"""Bring ASOS, lagged radiosondes and Doppler winds to common pressure levels.

Departures refer to measurements at their actual valid times. Both older
forecasts used here are FART's own. Missing sensor values have zero precision.
Wind departures are true east/north m/s, humidity in percentage points.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from pipeline.plains import doppler
from pipeline.plains.archive import catalog
from pipeline.plains.interpolation import xy
from pipeline.plains.kinematics import KNOT
from pipeline.plains.observations import instant
from pipeline.plains.products import rh
from pipeline.plains.records import coordinates
from scripts.fart_analysis.background import NLEVEL, Mesh, P, valid
from scripts.fart_analysis.calendar import wind_sites
from scripts.fart_analysis.winds import destination, read
from scripts.fart_moisture.forecasts import BASE
from scripts.fart_moisture.microwave_swaths import backtrace

MPH = 0.44704


def average(
    delta: np.ndarray, precision: np.ndarray, scale: np.ndarray, prior: float
) -> tuple[np.ndarray, np.ndarray]:
    """Robust precision average. A cluster of conflicting reports has less influence.

    The last axis holds the variables. The penultimate axis is the local
    neighborhood. The returned strength is separate from the departure so a
    well-measured zero is distinguishable from an unmeasured location.
    """
    if (
        np.any(precision < 0)
        or not np.isfinite(precision).all()
        or not np.isfinite(scale).all()
        or np.any(scale <= 0)
        or prior <= 0
    ):
        raise ValueError("Invalid observation weights")
    x = np.where(np.isfinite(delta), delta, 0)
    w = np.where(np.isfinite(delta), precision, 0)
    w = w / np.sqrt(1 + (x / (1.8 * scale)) ** 4)
    center = (w * x).sum(-2) / np.maximum(w.sum(-2), 1.0e-6)
    robust = w / (1 + ((x - center[..., None, :]) / scale) ** 2)
    strength = robust.sum(-2)
    mean = (robust * x).sum(-2) / np.maximum(strength, 1.0e-6)
    reliability = strength / (strength + prior)
    return mean.astype("f"), reliability.astype("f")


def layer_departures(
    obs: np.ndarray, expected: np.ndarray, terrain: np.ndarray
) -> np.ndarray:
    """Ignore non-air layers in previous forecasts as well as reports."""
    keep = (obs[..., 4] > terrain[:, None]) & (expected[..., 4] > terrain[:, None])
    delta = np.concatenate(
        (
            (rh(obs[..., 0], obs[..., 1]) - rh(expected[..., 0], expected[..., 1]))[
                ..., None
            ],
            (obs[..., 2:4] - expected[..., 2:4]) * KNOT,
        ),
        axis=-1,
    )
    return np.where(keep[..., None], delta, np.nan)


@dataclass
class Local:
    mesh: Mesh

    @cached_property
    def stations(self) -> tuple:
        rows = catalog()["surface"]
        ids = np.flatnonzero([s["asos"] for s in rows])
        pos = coordinates(rows)[ids]
        d, ix = cKDTree(xy(pos)).query(self.mesh.xy, k=14)
        dist = np.where(d <= 310, np.exp(-0.5 * (d / 100) ** 2), 0)
        return ids, ix, dist.astype("f"), pos[ix, 2]

    def surface(self, obs: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        ids, ix, dist, heights = self.stations
        a, b = obs[ids], forecast[ids]

        def rel(row: np.ndarray) -> np.ndarray:
            return rh((row[:, 0] - 32) / 1.8, (row[:, 1] - 32) / 1.8)

        x = np.column_stack(
            (
                rel(a) - rel(b),
                (a[:, 2:4] - b[:, 2:4]) * MPH,
                (a[:, 0] - b[:, 0]) / 1.8,
                (a[:, 1] - b[:, 1]) / 1.8,
                a[:, 6] - b[:, 6],
            )
        )
        # Discount reports across large terrain steps and distant stations.
        w = dist / (1 + ((heights - self.mesh.nodes[:, 2, None]) / 500) ** 2)
        mean, weight = average(
            x[ix], w[..., None], np.array([22, 4.5, 4.5, 4, 4, 3], dtype="f"), 0.8
        )
        return np.column_stack((mean * weight, weight[:, [0, 1, 5]]))

    def upper(self, t: int, obs: np.ndarray, forecast: np.ndarray) -> np.ndarray:
        age = (t - 2) % 12 + 2
        positions = coordinates(catalog()["balloons"])
        x = layer_departures(obs, forecast, positions[:, 2])
        result = []
        for j in range(NLEVEL):
            usable = np.isfinite(x[:, j]).any(1)
            if not usable.any():
                result.append(np.zeros((self.mesh.n, 5), "f"))
                continue
            # A measured air mass is moved forward, not marked as a fresh
            # stationary sounding. Joint position uncertainty grows with age.
            air = np.where(
                np.isfinite(obs[:, j, 2:4]), obs[:, j, 2:4], forecast[:, j, 2:4]
            )
            velocity = 0.5 * (forecast[:, j, 2:4] + air)
            moved = backtrace(positions[usable], -velocity[usable], age)
            tree = cKDTree(xy(moved))
            distance, ix = tree.query(self.mesh.xy, k=min(6, len(moved)))
            if len(moved) == 1:
                distance, ix = distance[:, None], ix[:, None]
            radius = 143 + age * 5.0
            w = np.exp(-0.5 * (distance / radius) ** 2) * np.exp(-age / 13)
            w[distance >= 3 * radius] = 0
            mean, weight = average(
                x[usable, j][ix],
                w[..., None].astype("f"),
                np.array([35, 7, 7], "f"),
                0.48,
            )
            result.append(np.column_stack((mean * weight, weight[:, :2])))
        return np.stack(result, axis=1)


@dataclass
class Wind:
    reference: np.ndarray
    update: np.ndarray
    quality: np.ndarray
    sites: int
    levels: int


def doppler_update(root: Path, t: int, anchors: np.ndarray, mesh: Mesh) -> Wind:
    """Apply the exact r29 gain to control winds and compute a wider robust estimate."""
    issue = instant(t)
    items = []
    for site in wind_sites(issue.year)[t]:
        f = destination(root / "velocity", site, issue)
        if f.exists():
            items.append(read(f, site, issue))
    gain = doppler.Response.load(BASE / "doppler.npz").gain
    ref = np.zeros((len(gain), len(mesh.sites), 3, 2), "f")
    out = np.zeros((mesh.n, NLEVEL, 2), "f")
    strength = np.zeros((mesh.n, NLEVEL), "f")
    if not items:
        return Wind(ref, out, strength, 0, 0)
    location = np.array([[s["lon"], s["lat"], s["z"]] for _, s in items], "f")
    profile = np.stack([p for p, _ in items])
    before = doppler.interpolate(location, anchors)
    shift, ok = doppler.anomalies(location[:, 2], profile, before)
    if not ok.any():
        return Wind(ref, out, strength, 0, 0)
    distance = np.linalg.norm(xy(mesh.sites)[:, None] - xy(location)[None], axis=-1)
    w = doppler.influence(distance)
    original = (w @ shift.reshape(len(w[0]), 6)).reshape(-1, 3, 2)
    ref[:] = (original / np.maximum(1.0, (w @ ok)[..., None])).astype("f")[None] * gain[
        :, None, :, None
    ]

    age = np.array(
        [
            (issue - datetime.fromisoformat(m["end"])).total_seconds() / 60
            for _, m in items
        ]
    )
    distance = np.linalg.norm(mesh.xy[:, None] - xy(location)[None], axis=-1)
    weights = np.where(distance < 280, np.exp(-0.5 * (distance / 91) ** 2), 0) * np.exp(
        -age / 38.0
    )
    # The robust Doppler harmonic fit and innovation screen have already
    # attenuated the amplitude. Preserve that uncertainty in the increment.
    for j in range(3):
        precision = (weights * ok[None, :, j]).astype("f")
        mean, q = average(
            shift[None, :, j] * KNOT, precision[..., None], np.array([6, 6], "f"), 0.45
        )
        out[:, j] = mean * q
        strength[:, j] = q.min(-1)
    return Wind(ref, out, strength, int(ok.any(1).sum()), int(ok.sum()))


def visible(upper: np.ndarray, ground: np.ndarray, fields: np.ndarray) -> np.ndarray:
    mask = valid(upper, ground)
    if mask.shape != fields.shape[:2] or mask.shape[1] != len(P):
        raise ValueError("Unexpected pressure levels")
    return np.where(mask[..., None], fields, 0)
