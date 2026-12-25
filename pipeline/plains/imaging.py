"""Shared features for the observation-only radar and satellite experiments.

All trajectories run backward from requested points into images acquired
before the forecast initialization. Only the verification code sees a later
image. The scene summaries can be sampled at stations or every output cell.
"""

from __future__ import annotations

import cv2
import numpy as np

from .domain import mask
from .motion import STEP_MINUTES, Nowcast
from .sensors import PAD

RADAR_HOURS = 3
IR_HOURS = 12
THRESHOLDS = (20, 35)


def locations(rows: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Column, row locations in the padded live sensor arrays."""
    y, x = np.where(mask()) if rows is None else rows
    return np.column_stack((x + PAD, y + PAD)).astype(np.float32)


def at(field: np.ndarray, positions: np.ndarray, border: int = cv2.BORDER_REPLICATE) -> np.ndarray:
    """Bilinearly sample any number of arbitrary positions, including large rasters."""
    # OpenCV remap has a 32,767 dimension limit and version-dependent behavior
    # with many channels. Explicit bilinear gathers avoid both.
    h, w = field.shape[:2]
    x, y = positions.T
    x0, y0 = x.clip(0, w - 1).astype(np.int32), y.clip(0, h - 1).astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    dx = (x - x0).clip(0, 1).astype(np.float32)[:, None]
    dy = (y - y0).clip(0, 1).astype(np.float32)[:, None]
    a = field[y0, x0] * (1 - dx) + field[y0, x1] * dx
    b = field[y1, x0] * (1 - dx) + field[y1, x1] * dx
    result = a * (1 - dy) + b * dy
    if border == cv2.BORDER_CONSTANT:
        result[(x < 0) | (x > w - 1) | (y < 0) | (y > h - 1)] = np.nan
    return result


def local_mean(a: np.ndarray, width: int) -> np.ndarray:
    return cv2.blur(a, (width, width), borderType=cv2.BORDER_CONSTANT)


def satellite(ir: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Texture, temperature, cold area and upstream gradients on the ~6 km grid."""
    valid = np.isfinite(ir).astype(np.float32)
    brightness = np.nan_to_num(ir, nan=0.0).clip(-100, 70)
    data = np.stack((brightness, brightness**2, brightness < -25, brightness < -50), -1)
    out = []
    for width in (3, 11, 31, 61):
        support = local_mean(valid, width)
        local = local_mean(data, width) / np.maximum(support[..., None], 0.05)
        mu, square, cold, deep = at(local, points).T
        out.extend((mu, np.sqrt(np.maximum(square - mu * mu, 0)), cold, deep))
        if width in (11, 31):
            for step in ((-1, 0), (0, -1), (0, 1), (1, 0)):
                up = at(local[..., :1], points + np.array(step, np.float32) * width).ravel()
                out.append(up - mu)
    features = np.column_stack(out)
    support = at(local_mean(valid, 3)[..., None], points, cv2.BORDER_CONSTANT).ravel()
    features[~(support > 0.6)] = np.nan
    return features


def reflectivity(dbz: np.ndarray) -> np.ndarray:
    """Return coherent echo strength, high returns and area at multiple scales."""
    valid = np.isfinite(dbz).astype(np.float32)
    dbz = np.nan_to_num(dbz, nan=-32.0)
    intensity = (dbz - 5).clip(0, 55) / 40
    channels = np.stack([intensity, dbz >= 20, dbz >= 35], axis=-1)
    fields = []
    for width in (3, 11, 29):
        support = local_mean(valid, width)
        average = local_mean(channels, width) / np.maximum(support[..., None], 0.1)
        fields.append(average)
        peak = cv2.dilate(intensity, np.ones((width, width), np.uint8))
        fields.append(peak[..., None])
    fields.append(local_mean(valid, 5)[..., None])
    return np.concatenate(fields, axis=-1)


def radar(dbz: np.ndarray, flow: np.ndarray, points: np.ndarray, minutes: float) -> np.ndarray:
    """At each lead, include the current, preceding half-hour and valid positions."""
    source = reflectivity(dbz)
    pos = points.copy()
    snapshots = [at(source, points)]
    for _ in range(int(60 * RADAR_HOURS / STEP_MINUTES)):
        pos += at(flow, pos)
        snapshots.append(at(source, pos, cv2.BORDER_CONSTANT))
    present = snapshots[0]
    result = []
    for h in range(1, RADAR_HOURS + 1):
        step = int(h * (60 / STEP_MINUTES))
        mid = 0.5 * (snapshots[step - 1] + snapshots[step - 2])
        end = snapshots[step]
        delta = np.linalg.norm(at(flow, points), axis=1)
        values = np.column_stack(
            [present[:, :-1], mid[:, :-1], end[:, :-1], delta, np.full(len(points), minutes, np.float32)]
        )
        support = np.minimum(np.minimum(present[:, -1], mid[:, -1]), end[:, -1])
        values[~(support > 0.55)] = np.nan
        result.append(values)
    return np.stack(result)


def live(scene: Nowcast, rows: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    """Use the exact same transforms for launch-time imagery as archived scenes."""
    if scene.latest is None:
        return {}
    points = locations(rows)
    result = {}
    if scene.latest.info["goes"]:
        ir = scene.latest.abi[0, ::2, ::2]
        result["satellite"] = satellite(ir, points * 0.5)
    if scene.radar is not None:
        # The live radar mosaic uses the strongest clean sample. Suppress
        # isolated gates for parity with the archive's block medians.
        dbz = scene.latest.dbz
        denoised = cv2.medianBlur(np.nan_to_num(dbz, nan=-32.0), 3)
        denoised[~np.isfinite(dbz)] = np.nan
        result["radar"] = radar(denoised, scene.radar, points, STEP_MINUTES)
    return result
