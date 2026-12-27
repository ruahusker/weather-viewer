"""A reduced rain-cooled outflow experiment at 3 km in storm-relative coordinates.

A prescribed FART rain source moves with the 850-500 hPa steering flow.
During the last 30 minutes we hold its shape fixed in the moving frame.
A slab of boundary-layer air cools by partial evaporation up to its wet-bulb
depression. Integrate pressure-gradient accelerations, advection, drag and
dilution. Estimate the extra lift along a leading edge from flux convergence.
This short response model has no cloud microphysics or independent storm track.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from pipeline.plains.thermo import CP, LV
from scripts.fart_analysis.cell_data import CHANNELS
from scripts.fart_moisture import tracked_lock, tracked_score

DX = 3000.0
STEP = 60.0
STEPS = 30
SLAB = 550.0
GRAVITY = 9.80665
NO_ECHO = -32.0


def blur(x: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def remap(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(
        a,
        x.astype("f"),
        y.astype("f"),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def speed_limit(x: np.ndarray, y: np.ndarray, cap: float) -> tuple:
    gain = np.minimum(1, cap / np.maximum(1.0e-6, np.hypot(x, y)))
    return x * gain, y * gain


def lift_gate(
    cape: np.ndarray, cin: np.ndarray, lcl: np.ndarray, moist: np.ndarray
) -> np.ndarray:
    return (
        (1.0 - np.exp(-np.maximum(cape, 0) / 320.0))
        * np.exp(np.minimum(cin, 0) / 75.0)
        * np.clip((2350.0 - lcl) / 1600.0, 0, 1)
        * np.clip((moist - 0.25) / 0.8, 0, 1)
    )


def cooling(
    source: np.ndarray, t: np.ndarray, tw: np.ndarray, pressure: np.ndarray
) -> tuple:
    # Tracked dBZ approximates potential rain supply. Use a simple Z-R law
    # and cap the evaporated mass by the rain available in each substep.
    mm = np.where(
        source >= 15, (10 ** (0.1 * np.minimum(source, 53)) / 200.0) ** 0.625, 0.0
    )
    deficit = np.maximum(t - tw, 0.0).clip(0, 12)
    fraction = np.minimum(0.45, 0.09 * deficit)
    rho = 100 * pressure / (287.05 * (273.15 + t))
    rate = blur(mm * fraction, 0.85) * (LV / CP) / (rho * SLAB * 3600.0)
    return deficit, np.maximum(rate, 0.0)


@dataclass
class Response:
    east: np.ndarray
    south: np.ndarray
    cooling: np.ndarray
    ascent: np.ndarray
    inflow: np.ndarray
    instability: np.ndarray
    background: np.ndarray


def integrate(source: np.ndarray, fields: np.ndarray, steps: int = STEPS) -> Response:
    if (
        fields.shape != (*source.shape, len(CHANNELS))
        or not np.isfinite(fields).all()
        or not np.isfinite(source).all()
    ):
        raise ValueError("Invalid weather")
    t, d, tw, p, cape, cin, lcl, _, pwat, u, v, us, vs, th, ce, re, cn, rn = (
        np.moveaxis(fields, -1, 0)
    )
    if np.any((p < 350) | (p > 1130) | (tw > t + 0.01) | (d > t + 0.01)):
        raise ValueError("Invalid parcel")
    deficit, rate = cooling(source, t, tw, p)
    instability = lift_gate(cape, cin, lcl, pwat)
    background = np.clip(th * 3, 0.0, 1.0)
    # Components in the local grid directions in m/s. Use the supplied
    # inverse map Jacobian for winds and the 3 km spacing for short waves.
    x = blur(ce * u + cn * v, 1.8)
    y = blur(re * u + rn * v, 1.8)
    ax = blur(x - ce * us - cn * vs, 1.8)
    ay = blur(y - re * us - rn * vs, 1.8)
    ax, ay = speed_limit(ax, ay, 34.0)
    shear = np.hypot(ax, ay)
    row, col = np.indices(source.shape, dtype="f")
    zero = np.zeros_like(t)
    a = zero.copy()
    b = zero.copy()
    cold = zero.copy()
    ascent = zero.copy()
    natural = -(np.gradient(x, axis=1) + np.gradient(y, axis=0)) / DX
    drag = np.exp(-STEP / 1100.0)
    recover = np.exp(-STEP / 2200.0)
    # The source and advected surface parcel each have a finite heat limit.
    for _ in range(steps):
        x0 = col - (a + ax) * (STEP / DX)
        y0 = row - (b + ay) * (STEP / DX)
        old = remap(np.stack((a, b, cold), -1), x0, y0)
        div = (np.gradient(a, axis=1) + np.gradient(b, axis=0)) / DX
        z = old[..., 2] * recover * np.exp(np.clip(-div * STEP, -0.22, 0.22))
        cold = np.minimum(deficit, np.maximum(0, z + rate * STEP))
        pressure = GRAVITY * SLAB * blur(cold, 0.73) / (273.15 + t)
        dy, dx = np.gradient(pressure)
        a, b = speed_limit(
            (old[..., 0] - dx * (STEP / DX)) * drag,
            (old[..., 1] - dy * (STEP / DX)) * drag,
            17.0,
        )
        a = blur(a.astype("f"), 0.57)
        b = blur(b.astype("f"), 0.57)
        # A convergent outflow edge lifts air. Discount convergence inside
        # a cold downdraft. Integrate along a low-level parcel trajectory.
        extra = np.maximum(natural - div, 0) - np.maximum(natural, 0)
        ascent = remap(ascent, x0, y0) * 0.95 + (STEP * SLAB) * np.maximum(
            0, extra
        ) * np.exp(-cold * 0.55)
    # The bulk wind difference favors organized cells in unstable weather.
    return Response(
        a, b, cold, np.clip(blur(ascent), 0, 2500), shear, instability, background
    )


def unpack(row: dict, air: np.ndarray) -> tuple:
    valid = tracked_score.image(row, np.ones(len(row["i"]), "f"), 0.0).astype(bool)
    if not valid.any():
        raise ValueError("No forecast")
    index = tuple(
        distance_transform_edt(~valid, return_distances=False, return_indices=True)
    )
    fields = np.zeros((*valid.shape, len(CHANNELS)), "f")
    fields[row["i"], row["j"]] = air
    fields = fields[index]
    a = tracked_score.image(
        row,
        np.stack(
            [row[k].astype("f") / 100 for k in ("public", "tracked", "base", "low")]
        ),
    )
    public, prior, base, low = a
    # Use the two tracked fields only. Public details cannot initiate the outflow.
    intensity = prior - 0.35 * np.clip(prior - np.maximum(low, 0), 0, 15)
    source = np.where(valid, intensity, NO_ECHO).astype("f")
    return public, prior, base, valid, integrate(source, fields)


def clean(x: np.ndarray, domain: np.ndarray) -> np.ndarray:
    return np.where(domain & (x >= 5), np.around(x.clip(5, 75), 2), NO_ECHO).astype("f")


def adjust(dbz: np.ndarray, domain: np.ndarray, r: Response, mode: str) -> np.ndarray:
    if mode not in ("advect", "lift", "outflow"):
        raise ValueError("Unknown response")
    h, w = domain.shape
    yy, xx = np.indices((h, w), dtype="f")
    # Fixed half-hour tendency estimate. Only part of a low-level wind
    # perturbation will displace the whole column. Limit it to four cells.
    a, b = speed_limit(r.east, r.south, 15.0)
    x = dbz.clip(0, None)
    mask = domain.astype("f")
    z = x
    if mode != "lift":
        xs = xx - (780.0 / DX) * a
        ys = yy - (780.0 / DX) * b
        ok = remap(mask, xs, ys) > 0.999
        # Use the source's peak-preserving value at the new grid center.
        # Interpolating between an intense cell and clear air would dilute it.
        moved = cv2.remap(x, xs, ys, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        z = np.where(ok, moved, x)
    if mode != "advect":
        potential = np.maximum(r.instability, 0.5 * r.background)
        support = (
            np.tanh(r.ascent / 65.0)
            * potential
            * np.clip(0.5 + r.inflow / 22.0, 0.5, 1.0)
        )
        # Only an existing nearby cloud can grow, including a weak echo
        # just ahead of the rain. There is no source term in clear air.
        cloud = cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        feed = cloud.clip(0, 48) * support
        gain = 10 * support * np.clip(z / 15.0, 0, 1) + 0.48 * feed
        loss = 5 * np.tanh(r.cooling * 0.5) * np.clip((48 - z) / 22, 0, 1)
        z = np.maximum(z - loss + gain, feed * 0.85)
    return clean(z, domain)


METHODS = (
    "public",
    "track",
    "recover",
    "advect",
    "lift",
    "outflow",
    "recover_outflow",
    "track_outflow",
)


def forecast(row: dict, fields: np.ndarray) -> tuple:
    public, prior, base, domain, r = unpack(row, fields)
    context = tracked_score.image(
        row, np.stack([row["pop"].astype("f"), row["rate"].astype("f")]), 0.0
    )
    recovery = tracked_lock.arms()["light"].predict(
        int(row["lead"]), prior, base, public, *context
    )
    recovery = clean(recovery, domain)
    arms = [public, prior, recovery]
    arms.extend(adjust(public, domain, r, k) for k in ("advect", "lift", "outflow"))
    arms.extend(adjust(m, domain, r, "outflow") for m in (recovery, prior))
    x = np.stack(arms)
    stats = np.array(
        [
            r.cooling.max(),
            np.hypot(r.east, r.south).max(),
            r.ascent.max(),
            r.instability.max(),
        ]
    )
    if (
        not np.isfinite(x).all()
        or len(arms) != len(METHODS)
        or not np.isfinite(stats).all()
    ):
        raise ValueError("Unstable response")
    return x, stats
