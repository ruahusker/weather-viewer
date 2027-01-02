"""Combine two internal r38 echo estimates on identical water cells.

The lifetime head estimates persistence from the resolved column. The
innovation head isolates information in the launch radar pair. The same
3 km decoder, observing cutoff, grid and coastal transition must be used.
Never choose between heads by looking at the verifying observation.
"""

from __future__ import annotations

import numpy as np

VERSION = "r38-consensus-1"
OPTIONS = (
    "support",
    "agree",
    "extent",
    "cores",
    "strict",
    "taper",
    "minimum",
    "equal",
    "resolved",
    "overlap",
    "tempered",
    "coherent",
    "sustain",
    "pulse",
    "core_support",
)


def fuse(lifetime: np.ndarray, innovation: np.ndarray, mode: str) -> np.ndarray:
    """Separate confidence in existence from intensity of established echoes."""
    if (
        mode not in OPTIONS
        or lifetime.shape != innovation.shape
        or not np.isfinite(lifetime).all()
        or not np.isfinite(innovation).all()
    ):
        raise ValueError("Invalid r38 echo pair")
    a = np.maximum(lifetime, 0)
    b = np.maximum(innovation, 0)
    both = np.minimum(a, b)
    # No displacement, sharpening, synthetic noise or spread into new cells.
    # Preserve both the sea/land transition and the existing dry sentinel.
    if mode == "minimum":
        value = both
    elif mode in ("equal", "resolved", "overlap", "tempered", "coherent"):
        fraction = {
            "equal": 0.5,
            "resolved": 0.25,
            "overlap": 0.5,
            "tempered": 0.75,
            "coherent": 0.5,
        }[mode]
        value = a + fraction * (b - a)
        if mode in ("overlap", "tempered"):
            value = np.where(both >= 5, value, 0)
        if mode == "coherent":
            # Consensus sets the echo footprint, with extra weight on
            # the resolved trajectory at the weaker echo boundaries.
            value = np.where(both >= 5, np.where(both >= 20, value, a), 0)
    elif mode == "extent":
        value = np.where(b >= 35, b, np.minimum(a, 34.99))
    elif mode == "cores":
        value = np.where(b >= 35, np.maximum(a, b), np.minimum(a, 34.99))
    elif mode == "agree":
        value = np.where(both >= 20, b, both)
    elif mode == "support":
        value = np.where(both >= 5, np.where(b >= 35, b, np.minimum(a, 34.99)), 0)
    elif mode in ("sustain", "pulse", "core_support"):
        # The lifetime estimate carries a developed band. Require radar
        # support to keep a weak edge, without extending the footprint.
        # A core stronger than the lifetime value can grow when both
        # estimates already support a strong echo. Use a continuous ramp
        # so dropping across a cutoff cannot open a hole in a band.
        support = ((b - 5) / 15).clip(0, 1)
        value = both + support * (a - both)
        if mode == "pulse":
            growth = ((both - 35) / 10).clip(0, 1)
            value += growth * np.maximum(b - a, 0)
        elif mode == "core_support":
            # No more extra growth than the strength above 35 dBZ that
            # both estimates already support. No change to where a core is.
            value += np.minimum(np.maximum(both - 35, 0), np.maximum(b - a, 0))
    elif mode == "taper":
        # Preserve stronger returns with corroboration from either head.
        lift = ((both - 5) / 15).clip(0, 1)
        value = both + lift * (b - both)
    else:
        value = np.where(both >= 20, np.maximum(a, b), both)
    return np.where(value >= 5, value, -32.0).astype("f")


def calibrate(values: np.ndarray, knots: tuple) -> np.ndarray:
    """Continuous monotone calibration within the supported interval.

    The lower cut can discard weak simulated returns. It cannot expand the
    forecast area. Apply before the coastal taper, never to the national field.
    """
    t = np.asarray(knots, dtype="f")
    if (
        t.shape != (4,)
        or (np.diff(t) <= 0).any()
        or t[0] < 5
        or t[3] >= 60
        or not np.isfinite(t).all()
        or not np.isfinite(values).all()
    ):
        raise ValueError("Invalid echo transfer")
    return np.interp(values, [*t, 60], [5, 20, 35, 45, 60], left=-32).astype("f")
