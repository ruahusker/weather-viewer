"""Pacific experiment using completed NEXRAD Level II velocity sweeps.

Keep the component along the beam, its Nyquist speed and the uncertainty
separate from the measured storm translation. No external wind field or
analysis is used to resolve velocity folds.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer

from . import doppler_data, doppler_fit
from . import pacific_imagery as geo
from . import pacific_transport as tr
from .neural_atmos_v2 import NeuralAtmosV2Grid
from .pacific_cloud import WEST

VERSION = "r38-radial-1"
SECTORS = 120
KM = 6.0
RINGS = 25


@dataclass(frozen=True)
class Volume:
    radial: np.ndarray
    profile: np.ndarray
    start: int
    end: int
    position: np.ndarray

    @classmethod
    def read(cls, path: Path, issue: int) -> Volume:
        with np.load(path) as f:
            if (
                str(f["version"]) != VERSION
                or int(f["issue"]) != issue
                or not issue * 3600 - 1200
                <= int(f["start"])
                < int(f["end"])
                <= issue * 3600
                or f"/K{path.stem}/" not in str(f["key"])
            ):
                raise ValueError("Wrong Level II scan")
            v = cls(
                f["radial"], f["profile"], int(f["start"]), int(f["end"]), f["position"]
            )
        if (
            v.radial.ndim != 2
            or v.radial.shape[1] != 8
            or not np.isfinite(v.radial).all()
            or v.position.shape != (3,)
            or not np.isfinite(v.position).all()
        ):
            raise ValueError("Invalid velocity data")
        return v


def residual(v: np.ndarray, model: np.ndarray, nyquist: np.ndarray) -> np.ndarray:
    """Shortest signed innovation on the measured velocity circle."""
    if not np.all(nyquist >= 8):
        raise ValueError("Invalid unambiguous speed")
    return (v - model + nyquist) % (2 * nyquist) - nyquist


def analyze(volumes: list[Volume], state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a local velocity correction on the 12 km grid.

    Constrain only the radial component, relative to FART's analysis at beam
    height. Ridge regularization leaves unobserved directions unchanged.
    Propagation uses only the subsequent forecast wind, never later scans.
    """
    if state.shape != (27, 128, 144) or not np.isfinite(state).all():
        raise ValueError("Expected FART Pacific launch state")
    shape = (tr.HEIGHT, tr.WIDTH)
    acc = np.zeros((5, *shape), "f")
    earth = Geod(ellps="WGS84")
    albers = Transformer.from_crs(4326, 5070, always_xy=True)
    grid = NeuralAtmosV2Grid()
    for v in volumes:
        azimuth, km, el, z, vel, vn, spread, n = v.radial.T.astype(float)
        if not len(n):
            continue
        d = km * 1000 * np.cos(np.deg2rad(el))
        lon, lat, reverse = earth.fwd(
            np.full_like(d, v.position[0]), np.full_like(d, v.position[1]), azimuth, d
        )
        bearing = np.deg2rad(reverse + 180)
        x, y = albers.transform(lon, lat)
        ix = np.floor(((x - geo.X0) / geo.STEP - geo.WEST) / tr.STRIDE).astype(int)
        iy = np.floor(((geo.Y0 - y) / geo.STEP - geo.NORTH) / tr.STRIDE).astype(int)
        mx, my = grid.project(lon, lat)
        mx = mx - WEST[1].start
        my = my - WEST[0].start
        p = tr.sample(
            state[[6, 11, 16, 21, 9, 14, 19, 22, 10, 15, 20, 23]],
            mx[:, None],
            my[:, None],
        )[:, :, 0]
        height = p[:4] + np.stack(grid.background_heights(lat)[:4])
        layer = ((height < z).sum(0) - 1).clip(0, 2)
        k = np.arange(len(n))
        above = (
            (z - height[layer, k]) / (height[layer + 1, k] - height[layer, k]).clip(150)
        ).clip(0, 1)
        u, w = (
            p[4:].reshape(2, 4, -1)[:, layer, k] * (1 - above)
            + p[4:].reshape(2, 4, -1)[:, layer + 1, k] * above
        )
        a, b = np.sin(bearing), np.cos(bearing)
        projection = np.cos(np.deg2rad(el))
        delta = residual(vel, (a * u + b * w) * projection, vn) / projection
        ok = (
            (ix >= 0)
            & (ix < tr.WIDTH)
            & (iy >= 0)
            & (iy < tr.HEIGHT)
            & (mx >= 0)
            & (mx < 144)
            & (my >= 0)
            & (my < 128)
            & (d >= 24000)
            & (d <= 135000)
            & (np.abs(delta) < np.minimum(0.78 * vn, 16))
        )
        # Suppress poor low-level scatterers and near-Nyquist innovations.
        wt = (
            np.minimum(1, n / 45)
            * np.exp(-0.5 * ((z - 1900) / 1350) ** 2)
            / (1 + (spread / 2.5) ** 2 + (delta / 9) ** 2)
        )
        for j, c in enumerate((a * a, a * b, b * b, a * delta, b * delta)):
            np.add.at(acc[j], (iy[ok], ix[ok]), (wt * c)[ok])
    aa, ab, bb, ax, bx = (tr.smooth(f, 1.5) for f in acc)
    confidence = (aa + bb) / (aa + bb + 2.0)
    aa = aa + 2.0
    bb = bb + 2.0
    det = aa * bb - ab**2
    u = (bb * ax - ab * bx) / det
    v = (aa * bx - ab * ax) / det
    return tr.bounded(tr.velocity(u, v), 9.6), confidence


def untracked(delta: np.ndarray, radar: np.ndarray, cloud: np.ndarray) -> np.ndarray:
    """Apply only the background share left by the two motion estimates.

    This is the derivative of the launch rain speed with respect to a
    depth-uniform increment, inside the clipping limits in tr.speeds.
    """
    if (
        radar.shape != cloud.shape
        or delta.shape != (2, *radar.shape)
        or not np.isfinite(delta).all()
        or not np.all((0 <= cloud) & (cloud <= 1))
        or not np.all((0 <= radar) & (radar <= 1))
    ):
        raise ValueError("Invalid tracking weights")
    tracked = (0.73 * 0.76 + 0.27 * 0.35) * cloud
    return delta * ((1 - 0.96 * radar) * (1 - tracked))


def corrected(speeds: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Carry a bounded velocity increment with the echoes and let it decay."""
    if delta.shape != speeds.shape[1:] or not np.isfinite(delta).all():
        raise ValueError("Invalid innovation")
    x, y = tr.grid()[:2]
    answer = speeds.copy()
    for h, v in enumerate(speeds):
        if h:
            delta = tr.sample(
                delta, x - v[0] / tr.STRIDE, y - v[1] / tr.STRIDE, edge=False
            )
        answer[h] = v + delta * np.exp(-h / 2.0)
    return answer


def bins(
    velocity: np.ndarray,
    azimuth: np.ndarray,
    ranges_m: np.ndarray,
    elevation: float,
    nyquist: float,
    altitude: float,
) -> np.ndarray:
    """Average folded velocities on the circle over 3 degree by 6 km sectors.

    Return azimuth, range in km, elevation, height ASL in meters, VEL in
    m/s, Nyquist speed, spread and observation count. Radius is slant range.
    """
    if velocity.shape != (len(azimuth), len(ranges_m)) or not (
        8 <= nyquist <= 55 and 0.1 <= elevation <= 3
    ):
        raise ValueError("Invalid low sweep")
    az = (np.floor((azimuth % 360) * (SECTORS / 360))).astype(int)
    rg = np.floor(ranges_m / (1000 * KM)).astype(int)
    good = (
        np.isfinite(velocity)
        & (np.abs(velocity) <= nyquist + 0.55)
        & (rg >= 2)
        & (rg < RINGS)
    )
    ray, gate = np.nonzero(good)
    phase = velocity[ray, gate].astype(float) * (np.pi / nyquist)
    ids = az[ray] * RINGS + rg[gate]
    index, density = np.unique(ids, return_counts=True)

    def means(vals: np.ndarray) -> np.ndarray:
        return (
            np.bincount(ids, weights=vals, minlength=RINGS * SECTORS)[index] / density
        )

    u, v = means(np.cos(phase)), means(np.sin(phase))
    speed = np.arctan2(v, u) * (nyquist / np.pi)
    spread = np.sqrt(-2 * np.log(np.hypot(u, v).clip(1e-6, 1))) * nyquist / np.pi
    direction = means(azimuth[ray] % 360)
    radius = means(ranges_m[gate])
    # The conventional 4/3-Earth beam approximation is sufficient to
    # distinguish the lower and middle layers. Include site elevation.
    r = (4 / 3) * 6371000
    z = (
        altitude
        + np.sqrt(r**2 + radius**2 + 2 * r * radius * np.sin(np.deg2rad(elevation)))
        - r
    )
    ok = (density >= 12) & (spread <= 4) & (z <= 4400) & (z >= 250)
    return np.stack(
        [
            direction,
            radius / 1000,
            np.full_like(z, elevation),
            z,
            speed,
            np.full_like(z, nyquist),
            spread,
            density,
        ],
        1,
    )[ok].astype("f")


def observe(source: BytesIO, issue: datetime) -> Volume:
    """Use the same volume-clock guard as FART's velocity profiles."""
    sweeps = []

    def collect(radar, info: dict) -> None:
        for i, scan in enumerate(radar.scan_info()):
            if "VEL" not in scan["moments"]:
                continue
            el = radar.get_elevation_angles([i])
            vn = radar.get_nyquist_vel([i])
            if not (
                0.1 <= el.mean() <= 3
                and np.ptp(el) < 0.4
                and np.ptp(vn) < 0.1
                and 8 <= vn.mean() <= 55
            ):
                continue
            az = radar.get_azimuth_angles([i])
            if len(az) < 340:
                continue
            rg = radar.get_range(i, "VEL")
            n = np.searchsorted(rg, KM * RINGS * 1000)
            speed = radar.get_data("VEL", len(rg), [i])[:, :n].filled(np.nan)
            sweeps.append(
                bins(speed, az, rg[:n], float(el.mean()), float(vn.mean()), info["z"])
            )

    raw, info = doppler_data.read(
        source, issue, reflectivity=collect, velocity_data=True
    )
    start, end = [datetime.fromisoformat(info[k]) for k in ("start", "end")]
    if issue.tzinfo != UTC or not issue - timedelta(minutes=20) <= start < end <= issue:
        raise ValueError("Doppler volume time mismatch")
    rows = np.concatenate(sweeps) if sweeps else np.empty((0, 8), "f")
    return Volume(
        rows,
        doppler_fit.fit(raw),
        int(start.timestamp()),
        int(end.timestamp()),
        np.array([info[k] for k in ("lon", "lat", "z")]),
    )
