"""Supply measured ground cover and specialized precipitation fields to each run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import ground, ground_response, phase, precip, snowpack
from .observations import instant

if TYPE_CHECKING:
    from .release import Release


def observing_sites(data: np.ndarray, now: int) -> list[dict]:
    """Locate reports at their registered cells and record observation age at launch."""
    reg, points, _ = ground.inventory()
    return [
        {
            "id": reg[j][1],
            "state": reg[j][0],
            "lon": round(float(points[j, 0]), 4),
            "lat": round(float(points[j, 1]), 4),
            "age": int(data[j, 5]) + now % ground.STEP,
            "depth_in": round(float(np.expm1(data[j, 0])), 2),
        }
        for j in np.flatnonzero(np.isfinite(data[:, 0]))
    ]


@dataclass
class Block:
    """One bounded set of cells, including the fitted running snow history."""

    cells: slice
    environment: precip.Environment | None = None
    weather: np.ndarray | None = None
    land: tuple[np.ndarray, ...] | None = None
    path: snowpack.PathFeatures | None = None


class Conditions:
    """Consume the same unmodified core fields as during historical evaluation."""

    def __init__(
        self, release: Release, points: np.ndarray, reference: np.ndarray, elevation: np.ndarray,
        *, block_size: int = 65536,
    ) -> None:
        self.release = release
        self.elev = elevation
        self.points = points
        self.reference = reference
        self.block_size = block_size

    def start(self, now: int, surface: np.ndarray, raw: np.ndarray | None) -> None:
        self.now = now
        self.echo_counts: dict[str, int] = {}
        self.predicted = self.initial = None
        self.snow = []
        r = self.release
        self.intensity = r.precip.info["products"] if r.precip else []
        if raw is not None and r.snow:
            self.snow = list(r.snow.info["products"])
            if r.water:
                self.snow.append("weasd")
        self.blocks: list[Block] = []
        use_environment = r.precip or r.gusts or r.residual or r.phase
        if not (use_environment or self.snow or (raw is not None and r.ground)):
            return
        for i in range(0, len(self.points), self.block_size):
            a = slice(i, i + self.block_size)
            b = Block(a)
            if raw is not None:
                if r.snow:
                    # Release the one-use sparse matrices after interpolation.
                    seed = snowpack.Layout(self.points[a]).initial(raw, surface, now)
                    b.path = snowpack.PathFeatures(seed)
                if r.ground:
                    b.land = tuple(x[0] for x in ground_response.project(self.points[a], raw[None]))
            if use_environment:
                env = precip.Environment(self.points, self.reference, selection=a)
                b.weather = env.initial(surface[None, 0])
                del env.local
                b.environment = env
            self.blocks.append(b)

    def apply(
        self, h: int, core: np.ndarray, upper: np.ndarray, *, radar: np.ndarray | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Form a background forecast and snow layers before radar and satellite updates."""
        r = self.release
        self.predicted = None
        self.phase = None
        if h == 0:
            self.initial = core
        if self.initial is None:
            raise ValueError(f"Missing analysis for {instant(self.now)}")
        if not self.blocks:
            return core, {}
        result = core.copy() if h and (r.precip or r.residual or r.ground) else core
        layers = {}
        n = len(core)
        if h and r.precip:
            self.predicted = np.empty((n, 8), np.float32)
        if h and r.phase:
            predicted = np.empty((n, 3), np.float32)
        if self.snow:
            snow = np.empty((n, 2), np.float32)
        for b in self.blocks:
            a = b.cells
            if b.path is not None:
                features = b.path.append(h, snowpack.weather(core[a], upper[a], self.elev[a]))
                snow[a] = r.snow.predict(features)
                del features
            if not h:
                continue
            adjusted = core[a]
            if b.land is not None:
                adjusted = r.ground.apply(self.now, h, adjusted, self.initial[a], b.land)
            if b.environment is not None:
                x = b.environment.features(
                    np.array([self.now + h]), np.array([h]), core[None], upper[None], b.weather
                )[0]
                if r.gusts:
                    for key, data in r.gusts.maps(x).items():
                        if key not in layers:
                            layers[key] = np.empty(n, data.dtype)
                        layers[key][a] = data
                if r.phase:
                    predicted[a] = r.phase.predict(x)
                if r.residual:
                    adjusted = r.residual.apply(h, adjusted, x)
                if r.precip:
                    self.predicted[a] = r.precip.predict(x, core[a, precip.PRIOR])
                    adjusted, _ = r.precip.update(h, adjusted, self.predicted[a])
                del x
            if result is not core:
                result[a] = adjusted
        if self.snow:
            snow[:, 1] *= 100
            layers.update({key: snow[:, i] for i, key in enumerate(snowpack.PRODUCTS) if key in self.snow})
            if r.water:
                layers["weasd"] = r.water.predict(self.now + h, layers["snow_depth"], self.points)
        if h and r.phase:
            echo = r.phase.echo
            if echo and radar is not None and h <= len(echo.gains):
                self.echo_counts[str(h)] = echo.apply(predicted, h, self.now, core, self.initial, radar)
            self.phase = phase.encode(predicted)
            layers["precip_phase"] = phase.category(self.phase)
        return result, layers

    def probabilities(self, final: np.ndarray) -> dict[str, np.ndarray]:
        """Rainfall thresholds must remain consistent with the final issued forecast."""
        if self.predicted is None or not self.intensity:
            return {}
        p = precip.Precipitation.probabilities(final[:, 10], final[:, 11], self.predicted)
        return {key: p[:, i] * 100 for i, key in enumerate(precip.DIRECT) if key in self.intensity}
