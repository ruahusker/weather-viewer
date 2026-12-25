"""Estimate a horizontal wind profile from local, folded Doppler velocities.

Fit first azimuthal harmonics in narrow height bins, with a constant radial
component to absorb small mean fall speeds and divergence. Search for all
directions and multiple velocity folds before robust least squares. Reject
solutions with poor angular support or inconsistent velocities. These are
winds inferred from the motion of scatterers, including possible bird bias.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .doppler_data import SECTORS

HEIGHTS = np.arange(200, 4200, 200, dtype=np.float32)
KNOTS = 3600 / 1852
U, V = np.meshgrid(np.arange(-44, 45, 4), np.arange(-44, 45, 4))
GRID = np.column_stack([U.ravel(), V.ravel()]).astype(np.float32)
GRID = GRID[np.linalg.norm(GRID, axis=1) <= 48]


@lru_cache(maxsize=16)
def patterns(nyquist: int) -> tuple[np.ndarray, np.ndarray]:
    """Fold a family of trial wind vectors into the instrument range."""
    angle = (np.arange(SECTORS) + 0.5) * (2 * np.pi / SECTORS)
    radial = GRID @ np.array([np.sin(angle), np.cos(angle)])
    phase = radial * np.pi / nyquist
    return np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def wrapped(x: np.ndarray, period: np.ndarray) -> np.ndarray:
    return x - period * np.rint(x / period)


def seeds(raw: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Estimate a robust initial direction and speed even when aliased."""
    quality = np.zeros((len(HEIGHTS), len(GRID)), np.float32)
    nyquist = np.rint(raw["nyquist"]).astype(int)
    obs = raw["obs"]
    for vn in np.unique(nyquist):
        pick = nyquist == vn
        weight = np.maximum(0, 1 - np.abs(HEIGHTS[:, None] - raw["height"][pick]) / 250.0)
        values = obs["velocity"][pick] * np.pi / raw["nyquist"][pick, None]
        re, im = patterns(int(vn))
        quality += (weight @ np.where(ok[pick], np.cos(values), 0)) @ re.T
        quality += (weight @ np.where(ok[pick], np.sin(values), 0)) @ im.T
    return GRID[quality.argmax(1)]


def fit(raw: np.ndarray) -> np.ndarray:
    """Return u/v in kt, coverage fraction, radial RMSE in m/s, and quality."""
    result = np.full((len(HEIGHTS), 5), np.nan, np.float32)
    if len(raw) == 0:
        return result
    obs = raw["obs"]
    good = (
        (obs["count"] >= 6) & (obs["spread"] <= 4.0) & np.isfinite(obs["velocity"]) & np.isfinite(obs["az"])
    )
    good &= good.sum(1)[:, None] >= 15
    if not good.any():
        return result
    initial = seeds(raw, good)
    ray, sector = np.nonzero(good)
    angle = np.deg2rad(obs["az"][ray, sector])
    horizontal = np.cos(np.deg2rad(raw["elevation"][ray]))
    design = np.column_stack([horizontal * np.sin(angle), horizontal * np.cos(angle), np.ones(len(ray))])
    z = raw["height"][ray]
    measured = obs["velocity"][ray, sector]
    period = 2 * raw["nyquist"][ray]
    prior = 1 / (1 + (obs["spread"][ray, sector] / 2.5) ** 2)
    for j, h in enumerate(HEIGHTS):
        width = 175.0 + 0.055 * h
        near = np.abs(z - h) < width
        if near.sum() < 55:
            continue
        w = prior[near] * (1 - ((z[near] - h) / width) ** 2)
        b = sector[near]
        m = design[near]
        obs_v = measured[near]
        fold = period[near]
        if np.count_nonzero(np.bincount(b, weights=w) > 0.25) < 38:
            continue
        x = np.r_[initial[j], 0.0].astype(np.float64)
        for cutoff in (5, 4, 3, 2.5):
            residual = wrapped(obs_v - m @ x, fold)
            weight = w / (1 + (residual / cutoff) ** 2)
            lhs = m.T * weight
            x += np.linalg.solve(lhs @ m + 0.001 * np.eye(3), lhs @ residual)
        residual = wrapped(obs_v - m @ x, fold)
        accepted = np.abs(residual) < 6
        density = np.bincount(b, weights=w * accepted, minlength=SECTORS)
        coverage = np.count_nonzero(density > 0.25) / SECTORS
        if coverage < 0.55 or np.count_nonzero(density.reshape(12, -1).sum(-1) > 1) < 9:
            continue
        weight = w * accepted
        trust = weight.sum() / w.sum()
        if trust < 0.76 or abs(x[2]) > 3.8 or np.linalg.norm(x[:2]) > 46:
            continue
        error = np.sqrt(weight @ np.square(residual) / weight.sum())
        if error > 3.25:
            continue
        confidence = min(1, coverage / 0.83) * min(1, trust / 0.92) * min(1, 2 / max(error, 0.1))
        result[j] = (*x[:2] * KNOTS, coverage, error, confidence)
    return result


def at_height(profile: np.ndarray, agl: np.ndarray) -> np.ndarray:
    """Interpolate to a pressure level without bridging large vertical gaps.

    Heights are relative to the radar antenna. A single level is allowed if
    the measurement is within 150 m. Adjacent outliers lose weight.
    """
    usable = np.isfinite(profile).all(1)
    out = np.full((len(agl), 3), np.nan, np.float32)
    if not usable.any():
        return out
    winds = profile[usable, :2]
    confidence = profile[usable, 4]
    heights = HEIGHTS[usable]
    for j, z in enumerate(agl):
        if not 125 <= z <= 3950:
            continue
        hi = int(np.searchsorted(heights, z))
        if 0 < hi < len(heights) and heights[hi] - heights[hi - 1] <= 400:
            w = (z - heights[hi - 1]) / (heights[hi] - heights[hi - 1])
            out[j, :2] = (1 - w) * winds[hi - 1] + w * winds[hi]
            out[j, 2] = (
                ((1 - w) * confidence[hi - 1] + w * confidence[hi]) * 200 / (heights[hi] - heights[hi - 1])
            )
        else:
            k = int(np.argmin(np.abs(heights - z)))
            if abs(heights[k] - z) <= 150:
                out[j, :2] = winds[k]
                out[j, 2] = confidence[k] * 0.75
    return out
