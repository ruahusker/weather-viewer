"""Causal input maps at true 6 km centers. No measurement or radar flag is an input.

The spatial control permutes already encoded physical histories. Each valid pair
across the patch center exchanges its complete feature vector, keeping the same
values, the same geographic mask and the same weights.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from pipeline.plains.kinematics import KNOT
from pipeline.plains.observations import instant
from scripts.fart_storm import physics, weather

SIZE = weather.NATIVE
OFFSET = (physics.SIZE - SIZE) // 2
REGION = (slice(OFFSET, -OFFSET), slice(OFFSET, -OFFSET))
Y, X = np.indices((SIZE, SIZE), dtype="f")
WX_HISTORY = (0, 1, 2, 4, 10, 11, 12, 16, 17, 20)
PHYS_HISTORY = (0, 1, 2, 3, 4, 5, 6, 9, 18, 19, 21, 22)
PHYS_BOX = (0, 1, 2, 3, 4, 9, 18, 22)
WIDTH_WX = 26 + 5 + 5 + 2 * len(WX_HISTORY) + 3
WIDTH_PHYS = len(physics.FEATURES) + 3 + len(PHYS_BOX) + 2 * len(PHYS_HISTORY) + 2
WIDTH = WIDTH_WX + WIDTH_PHYS


def transform(v: np.ndarray, water: np.ndarray) -> np.ndarray:
    """Project motion from knots east/north to cells per hour on the map."""
    east, north = v[..., 0], v[..., 1]
    return (KNOT * 3600.0) * (
        east[..., None] * water[..., :2] + north[..., None] * water[..., 2:]
    )


@lru_cache(maxsize=160)
def geometry(at: tuple[int, int]) -> np.ndarray:
    r, c = weather.env.axes(at, 128, 1)
    ix = weather.lattice(at)
    g = weather.env.geometry((r[ix], c[ix]), np.ones_like(X, bool))
    result = np.stack((g.col_east, g.row_east, g.col_north, g.row_north), -1)
    result.flags.writeable = False
    return result


def weather_motion(x: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Use available above-ground layer winds, including over mountains."""
    vel = x[..., (22, 23, 18, 19, 24, 25)].reshape(*x.shape[:-1], 3, 2)
    weights = np.array([0.25, 0.5, 0.25], "f") * np.isfinite(vel).all(axis=-1)
    mean = (np.nan_to_num(vel) * weights[..., None]).sum(axis=-2) / np.maximum(
        weights.sum(axis=-1, keepdims=True), 0.01
    )
    return np.clip(transform(mean, projection), -18, 18)


def meteorology(
    x: np.ndarray, projection: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x.shape != (5, SIZE, SIZE, len(weather.FIELDS)):
        raise ValueError("Five weather leads required")
    x = x.astype("f", copy=False)
    ok = np.isfinite(x[..., 0])
    lo = np.isfinite(x[..., 7])
    mid = np.isfinite(x[..., 20])
    v = weather_motion(x, projection)
    shift = np.array(
        [
            0,
            0,
            0,
            55,
            45,
            0,
            0,
            6,
            -16,
            25,
            60,
            0,
            0,
            0,
            945,
            500,
            60,
            50,
            12,
            0,
            0,
            5600,
            8,
            0,
            22,
            0,
        ],
        "f",
    )
    scale = np.array(
        [
            0.2,
            1,
            0.08,
            35,
            35,
            13,
            13,
            18,
            14,
            20,
            30,
            0.35,
            0.15,
            0.06,
            120,
            1200,
            30,
            30,
            22,
            18,
            16,
            260,
            15,
            15,
            25,
            25,
        ],
        "f",
    )
    z = (x - shift) / scale
    z[..., 1] = np.log1p(np.maximum(x[..., 1], 0) * 200)
    z[..., 2] = np.sqrt(np.maximum(z[..., 2], 0))
    z[..., 12:14] = np.sqrt(np.maximum(z[..., 12:14], 0))
    extra = np.stack(
        ((x[..., 3] - x[..., 4]) / 18, (x[..., 7] - x[..., 8] - 24) / 12, lo, mid, ok),
        -1,
    )
    z = np.where(ok[..., None], np.concatenate((z, extra), axis=-1), 0.0)
    return np.nan_to_num(z).clip(-5, 5), v, ok


def physical(
    x: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        x.shape != (5, physics.SIZE, physics.SIZE, len(physics.FEATURES))
        or mask.shape != x.shape[1:3]
        or mask.dtype != bool
        or not np.isfinite(x).all()
    ):
        raise ValueError("Five physical leads and a domain required")
    x = x.astype("f", copy=False)
    if (x[..., :6] < 0).any() or (x[..., 9:13] < 0).any():
        raise ValueError("Negative condensate, lift or plume flux")
    v = np.clip(x[..., 15:17] * 3.6 / physics.KM, -18, 18)
    z = x.copy()
    z[..., :3] = np.log1p(25 * x[..., :3])
    z[..., 3] = np.arcsinh(x[..., 3] * 30)
    z[..., 4:6] = np.log1p(50 * x[..., 4:6])
    z[..., 6] = np.arcsinh(x[..., 6])
    z[..., 7] = (x[..., 7] - 20) / 18
    z[..., 8] = x[..., 8] / 5
    z[..., 9] = np.arcsinh(x[..., 9] * 6)
    z[..., 10] = np.log1p(x[..., 10] / 200)
    z[..., 11] = np.log1p(25 * x[..., 11])
    z[..., 12] = np.log1p(8 * x[..., 12])
    z[..., 13:17] = x[..., 13:17] / 14
    z[..., 17] = (x[..., 17] - 7) / 5
    z[..., 18:20] = (x[..., 18:20] - 0.60) * 3
    z[..., 20] = (x[..., 20] - 16) / 12
    z[..., 21] = np.arcsinh(x[..., 21] * 4)
    z[..., 22] = np.arcsinh(x[..., 22] * 0.5)
    ok = np.broadcast_to(mask, x.shape[:3])
    extra = np.stack(
        (
            np.arcsinh(20 * (x[..., 1] - x[..., 2])),
            np.log1p(25 * np.maximum(x[..., 1] - x[..., 11], 0)),
            ok,
        ),
        -1,
    )
    z = np.where(ok[..., None], np.concatenate((z, extra), axis=-1), 0.0)
    return z.clip(-5, 5), v, ok


def remap(a: np.ndarray, loc: np.ndarray) -> np.ndarray:
    return cv2.remap(
        np.ascontiguousarray(a, dtype="f"),
        loc[..., 0],
        loc[..., 1],
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )


def track(
    z: np.ndarray, v: np.ndarray, valid: np.ndarray, h: int, columns: tuple, margin: int
) -> np.ndarray:
    """Trace backwards along the forecast winds for one and two hours.

    Include local and along-flow changes. Strong flow off the source grid
    has zero change and zero availability. No wraparound or future wind.
    """
    if not 2 <= h <= 4:
        raise ValueError("Invalid end")
    region = (slice(margin, margin + SIZE),) * 2
    start = np.stack((X + margin, Y + margin), -1)
    loc = start
    parts = []
    now = z[h][region][..., columns]
    history = valid[h][region].copy()
    along = now
    for lag in (1, 2):
        flow = v[h][region] if lag == 1 else remap(v[h - 1], loc)
        loc = loc - flow
        history &= remap(valid[h - lag], loc) > 0.99
        prev = remap(z[h - lag][..., columns], loc)
        change = np.where(history[..., None], now - prev, 0)
        if lag == 1:
            along = change
        else:
            parts.append(
                np.where(history[..., None], 0.5 * along + 0.25 * change, along)
            )
        parts.append(history[..., None].copy())
    local = now - z[h - 2][region][..., columns]
    parts.append(
        np.where((valid[h][region] & valid[h - 2][region])[..., None], local * 0.5, 0)
    )
    return np.concatenate(parts, axis=-1)


def surrounding(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # Exactly the eight-cell native border participates in every direction.
    total = cv2.boxFilter(
        valid.astype("f"), -1, (17, 17), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    values = cv2.boxFilter(
        a[..., PHYS_BOX], -1, (17, 17), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    return (values / np.maximum(total[..., None], 1))[REGION]


def calendar(t: int, h: int) -> np.ndarray:
    dt = instant(t + h)
    hr = dt.hour * np.pi / 12
    season = dt.timetuple().tm_yday * 2 * np.pi / 365.25
    return np.array(
        [(h - 36) / 24, np.cos(hr), np.sin(hr), np.cos(season), np.sin(season)], "f"
    )


def features(
    w: np.ndarray, p: np.ndarray, mask: np.ndarray, at: tuple[int, int], t: int, h: int
) -> tuple:
    """Return forecast-only (3,64,64,C) predictors and steering for labels."""
    if not 13 <= h <= 58:
        raise ValueError("Invalid first lead")
    wx, v, ok = meteorology(w, geometry(at))
    field, vel, use = physical(p, mask)
    out = np.empty((3, SIZE, SIZE, WIDTH), "f2")
    for k in range(3):
        i = k + 2
        wd = track(wx, v, ok, i, WX_HISTORY, 0)
        pd = track(field, vel, use, i, PHYS_HISTORY, OFFSET)
        times = np.broadcast_to(calendar(t, h + k), (SIZE, SIZE, 5))
        common = np.concatenate(
            (
                wx[i],
                times,
                wd,
                ((w[i, :, :, 14].astype("f") - w[i - 2, :, :, 14].astype("f")) / 3)[
                    ..., None
                ],
            ),
            -1,
        )
        atmosphere = np.concatenate(
            (field[i][REGION], surrounding(field[i], mask), pd), -1
        )
        if common.shape[-1] != WIDTH_WX or atmosphere.shape[-1] != WIDTH_PHYS:
            raise ValueError("Wrong number of features")
        out[k, ..., :WIDTH_WX] = np.nan_to_num(
            np.where(ok[i, ..., None], common, 0.0)
        ).clip(-6, 6)
        out[k, ..., WIDTH_WX:] = np.where(
            mask[REGION][..., None], atmosphere, 0.0
        ).clip(-6, 6)
    if not np.isfinite(out).all():
        raise ValueError("Invalid features")
    return out, v[2:]


def exchange(x: np.ndarray) -> np.ndarray:
    """Swap the physical channels of in-domain opposite points as a negative control."""
    y = x.copy()
    other = x[..., ::-1, ::-1, WIDTH_WX:]
    valid = x[..., WIDTH_WX + len(physics.FEATURES) + 2] > 0
    flip = valid & valid[..., ::-1, ::-1]
    y[..., WIDTH_WX:] = np.where(flip[..., None], other, x[..., WIDTH_WX:])
    return y
