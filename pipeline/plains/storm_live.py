"""Generate FART radar maps from observed scans and the current FART trajectory.

The measured launch scan stays intact. Every future hour is a new estimate
of the full reflectivity distribution, including clear sky, at every covered
cell. Observation masks stay independent of whether a forecast echo exists.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .domain import mask
from .sensors import CORE, domestic_coverage
from .storm_detail import Recipe
from .storm_features import (
    ECHO_KEYS,
    STEPS,
    STORM_LEADS,
    RadarHistory,
    atmosphere,
    projection,
)
from .storm_model import forecast, probabilities, read_cuts, read_models
from .storm_track import Tracked

if TYPE_CHECKING:
    from pathlib import Path

    from .motion import Nowcast
    from .radar_columns import RadarColumns


def changes(
    initial: np.ndarray, moved: np.ndarray, issued: np.ndarray
) -> dict[str, int]:
    """Count strong initiations, disappearances and intensity changes beyond motion."""
    ok = np.isfinite(initial) & np.isfinite(moved) & np.isfinite(issued)
    return {
        "matched": int(ok.sum()),
        "formation": int((ok & (initial < 5) & (moved < 5) & (issued >= 20)).sum()),
        "decay": int((ok & (initial >= 20) & (moved >= 20) & (issued < 20)).sum()),
        "growth_10dbz": int((ok & (moved >= 5) & (issued >= moved + 10)).sum()),
        "weakening_10dbz": int((ok & (moved >= 15) & (issued <= moved - 10)).sum()),
    }


class Evolution:
    """Hold a single set of launch features for all hours of an issue."""

    detail: Recipe | Tracked | None = None

    @classmethod
    def create(
        cls,
        folder: Path,
        motion: Nowcast,
        columns: RadarColumns,
        now: int,
        points: np.ndarray,
        local: np.ndarray,
        initial: np.ndarray,
    ) -> Evolution | None:
        if motion.radar is None or not columns.data:
            return None
        valid = np.isfinite(motion.previous.dbz[CORE]) & np.isfinite(
            motion.latest.dbz[CORE]
        )
        selection = valid[mask()]
        for name in ECHO_KEYS:
            cells = (
                selection
                if name == "base_echo"
                else selection & np.isfinite(columns.data[name])
            )
            fraction = domestic_coverage(np.where(cells, 1.0, np.nan))
            if fraction < (0.60 if name == "base_echo" else 0.20):
                return None
        use = np.flatnonzero(selection)
        y, x = np.nonzero(mask() & valid)
        if not len(use) or len(y) != len(use):
            raise ValueError("Unknown radar coverage")
        gridded = np.full((*mask().shape, 2), np.nan, np.float32)
        for index, key in enumerate(ECHO_KEYS[:2]):
            gridded[y, x, index] = columns.data[key][use]
        scene = RadarHistory(
            motion.previous.dbz[CORE],
            motion.latest.dbz[CORE],
            motion.radar[CORE],
            gridded[..., 0],
            gridded[..., 1],
        )
        return cls(folder, scene, now, points, local, initial, use, y, x)

    def __init__(
        self,
        folder: Path,
        scene: RadarHistory,
        now: int,
        points: np.ndarray,
        local: np.ndarray,
        initial: np.ndarray,
        use: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
    ) -> None:
        self.models = read_models(folder)
        self.cuts = read_cuts(folder)
        self.scene, self.now = scene, now
        self.cells = len(points)
        self.sites = points[local]
        if len(initial) != len(local):
            raise ValueError("Unaligned station environment")
        self.first = initial
        self.use = use
        self.y = y.astype("i4")
        self.x = x.astype("i4")
        self.launch = scene.initial[y, x]
        self.weights = projection(self.sites, points[use])
        self.stats: dict[str, dict] = {}

    def fields(
        self, h: int, core: np.ndarray, upper: np.ndarray, *,
        background: np.ndarray | None = None, confidence: np.ndarray | None = None,
        contrast: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        if h not in STORM_LEADS or h != self.scene.lead + 1:
            raise ValueError("Unexpected radar lead")
        moved = self.scene.advance(h)
        weather = self.weights @ atmosphere(
            self.now, h, self.first, core, upper, self.sites
        )
        out = np.empty_like(self.launch)
        for a, features in self.scene.features(
            self.y, self.x, weather, moved, size=16384
        ):
            # Match the compact precision of the independent case archive.
            p = probabilities(self.models, features.astype("f2"))
            out[a] = forecast(p, self.cuts[h - 1], self.launch[a])
        if self.detail is not None:
            displacement = (self.scene.pos[self.y, self.x] - self.scene.origin[self.y, self.x]) / (h * STEPS)
            out = self.detail.apply(self.y, self.x, displacement, h, self.launch, moved[self.y, self.x], out)
        if not np.array_equal(np.isfinite(out), np.isfinite(self.launch)):
            raise ValueError("Forecast changed radar data coverage")
        if background is not None:
            from .echo_blend import combine

            if (
                background.shape != (self.cells, len(ECHO_KEYS))
                or confidence is None
                or contrast is None
                or contrast.shape != (self.cells,)
            ):
                raise ValueError("Missing continental echo context")
            out = combine(out, background[self.use], confidence, h, contrast[self.use])
        diagnostics = {}
        result = {}
        for k, name in enumerate(ECHO_KEYS):
            diagnostics[name] = changes(
                self.launch[:, k], moved[self.y, self.x, k], out[:, k]
            )
            field = (
                np.full(self.cells, np.nan, np.float32)
                if background is None else background[:, k].copy()
            )
            field[self.use] = out[:, k]
            result[name] = field
        self.stats[str(h)] = diagnostics
        return result
