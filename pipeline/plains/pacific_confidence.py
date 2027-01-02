"""Predict the reliability of a Pacific echo from its evolving environment.

Features are on the 12 km lattice of the 3 km decoder. There are no site
identifiers, geographical coordinates, later observations or model references.
Retain the finer placement in the simulated echo. Missing radar stays masked
in the original thermal and radar predictors.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import pacific_bands as bands
from . import pacific_consensus as pair
from . import pacific_echo as echo

VERSION = "pacific-confidence-1"


def pool(a: np.ndarray) -> np.ndarray:
    """Reduce aligned 4 by 4 groups without moving the native grid."""
    h, w = a.shape[-2:]
    if h % 4 or w % 4:
        raise ValueError("Need complete 12 km blocks")
    return a.reshape(*a.shape[:-2], h // 4, 4, w // 4, 4).mean(
        (-3, -1), dtype=np.float32
    )


def columns(
    high: np.ndarray,
    low: np.ndarray,
    raw: np.ndarray,
    life: np.ndarray,
    growth: np.ndarray,
    field: np.ndarray,
) -> np.ndarray:
    """Separate overcast air, growing returns and widespread light rain."""
    area = np.stack(
        [pool(np.clip(p, 0, 60) / 20) for p in (life, growth, field)]
        + [pool(p >= 20) for p in (life, growth, field)]
        + [
            pool(field >= 5),
            pool(field >= 35),
            pool(np.abs(life.clip(0) - growth.clip(0)) / 20),
        ]
    )
    # The surrounding cloud deck is often larger than the rain.
    larger = np.stack(
        [cv2.blur(p, (9, 9), borderType=cv2.BORDER_REPLICATE) for p in area]
    )
    return np.concatenate(
        (
            low,
            np.rint(pool(high)).astype("i1"),
            bands.encode(pool(raw)),
            bands.encode(area),
            bands.encode(larger),
        )
    )


def evaluate(model: echo.Forecast, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Same frozen single-pass intensity and both internal estimates."""
    if (
        not model.lifetime
        or model.settings.consensus != "pulse"
        or not model.settings.transfer
    ):
        raise ValueError("Needs both frozen FART echo estimates")
    raw, xs = model._predict(h)

    def head(settings, guidance):
        return echo.native(h, model._head(h, raw, xs, settings, guidance), settings)

    growth = head(model.settings, model.guidance)
    life = head(model.settings.lifetime, model.lifetime)
    field = pair.calibrate(pair.fuse(life, growth, "pulse"), model.settings.transfer)
    return field, columns(xs[0], xs[1], raw, life, growth, field)
