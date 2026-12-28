"""Observation-only diagnostic for false arcs outside the sampled radar footprint.

Extend the instantaneous rain marker into missing cells by solving the screened
Laplace equation. All measured values, including zero, are fixed. The spatial
decay scale is the same 35 cells as the original distance penalty. No change
to the precipitation solver, motion estimate, forecast decisions or scoring.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from scipy.ndimage import label

from scripts.fart_agent import continental, motion

LENGTH = 35.0
ITERATIONS = 960
KERNEL = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype="f")
WEIGHTS = KERNEL / (4 + 1 / LENGTH**2)


def smooth(field: np.ndarray) -> np.ndarray:
    return cv2.filter2D(field, -1, WEIGHTS, borderType=cv2.BORDER_CONSTANT)


def extend(rate: np.ndarray) -> tuple[np.ndarray, dict]:
    if (
        rate.ndim != 2
        or rate.dtype != np.float32
        or np.isinf(rate).any()
        or not np.isfinite(rate).any()
        or np.nanmin(rate) < 0
    ):
        raise ValueError("Expected observed nonnegative rates with missing data")
    fixed = np.isfinite(rate)
    if fixed.all() or np.nanmax(rate) == 0:
        return np.nan_to_num(rate), {"iterations": 0, "residual": 0.0, "negative": 0.0}
    mask = fixed.astype("u1")
    source = np.where(fixed, rate, 0.0).astype("f")
    # Chebyshev acceleration of Jacobi relaxation. The row sum bounds the
    # spectral radius wherever all four neighboring cells are unobserved.
    rho = 4.0 / (4 + LENGTH**-2)
    last = source.copy()
    now = smooth(last)
    cv2.copyTo(source, mask, now)
    tmp = np.empty_like(now)
    alpha = 1 / (1 - 0.5 * rho * rho)
    for _ in range(1, ITERATIONS):
        cv2.filter2D(now, -1, WEIGHTS, dst=tmp, borderType=cv2.BORDER_CONSTANT)
        cv2.addWeighted(tmp, alpha, last, 1 - alpha, 0, dst=last)
        cv2.copyTo(source, mask, last)
        last, now = now, last
        alpha = 1 / (1 - 0.25 * rho * rho * alpha)
    if not np.isfinite(now).all() or not np.array_equal(now[fixed], rate[fixed]):
        raise ValueError("Changed a measured radar value")
    upper = float(source.max())
    below = float(np.minimum(0.0, now.min()))
    above = float(max(0.0, now.max() - upper))
    np.clip(now, 0.0, upper, out=now)
    residual = float(np.abs(now - smooth(now))[~fixed].max())
    if max(abs(below), above, residual) > max(1.0, upper) * 2e-5:
        raise ValueError(f"Excess residual {below} {above} {residual}")
    return now, {"iterations": ITERATIONS, "residual": residual, "negative": below}


def support(rate: np.ndarray, field: np.ndarray) -> dict:
    """Count wet points with no same-threshold path to an observed wet point."""
    measured = np.isfinite(rate)
    if field.shape != rate.shape or not np.array_equal(field[measured], rate[measured]):
        raise ValueError("Unmatched observed field")
    est = motion.intensity(field)
    counts = {}
    for cutoff in (5, 20, 35):
        wet = est >= cutoff
        # Match the same four neighbors used by the equation.
        components, total = label(wet)
        bound = np.zeros(total + 1, bool)
        bound[components[measured]] = True
        counts[str(cutoff)] = {
            "observed": int((measured & wet).sum()),
            "extrapolated": int((~measured & wet).sum()),
            "detached": int((~measured & wet & ~bound[components]).sum()),
        }
    return counts


def inputs(data: dict, analysis: tuple) -> tuple:
    air, echo, scale, ngauge = analysis
    low = motion.rain(data["radar"][-1, 1])
    rate = np.fmax(motion.rain(data["radar"][-1, 0]), low)
    high, details = extend(rate)
    if not np.array_equal(np.isfinite(rate), echo.measured):
        raise ValueError("Different support between radar layers")
    replacement = replace(
        echo, rain=high, lower=np.where(np.isfinite(low), low, 0.57 * high)
    )
    details["old"] = support(rate, echo.rain)
    details["new"] = support(rate, high)
    if any(k["detached"] != 0 for k in details["new"].values()):
        raise ValueError("A wet component has no measured origin")
    core = continental.CORE
    hit = data["active"]
    for name, z in (("old", echo.rain), ("new", high)):
        d = motion.intensity(z[core][hit])
        unknown = ~np.isfinite(rate[core][hit])
        details[name + "_active"] = {
            str(k): int(((d >= k) & unknown).sum()) for k in (5, 20, 35)
        }
    return (air, replacement, scale, ngauge), details
