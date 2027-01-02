"""Private, causally initialized 3 km hydrometeor predictor for Pacific echoes.

Upper and lower winds evolve together. Short-lived thermal anomalies and
observed radar are carried separately. A moist perturbation solution supplies
new liquid, evaporation, pressure-driven convergence and latent heating.
The high-resolution predictor is shared by site training windows and actual
full-field inference. Rain accumulation and precipitation probability are
absent, including the earlier FART wet feature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import pacific_bands as bands
from . import pacific_liquid as liquid
from . import pacific_outflow as outflow
from . import pacific_reservoir as reservoir
from . import pacific_spectrum as spec
from . import pacific_spin as spin
from . import pacific_structure as spatial
from . import pacific_transport as tr

VERSION = "r38-hydro-2"
FIELDS = (
    "ir",
    "wv",
    "liquid",
    "split",
    "surplus",
    "drops",
    "convergence",
    "latent",
    "evaporation",
    "subcloud",
    "radar",
    "coverage",
    "prev",
    "prev_coverage",
    "radar_rain",
    "rain_coverage",
)


@dataclass(frozen=True)
class Options:
    kernel: outflow.Kernel
    loading: spec.Spectral | None
    feedback: bool = True
    thermal: bool = True

    @classmethod
    def read(
        cls,
        root: Path,
        name: str,
        *,
        feedback: bool = True,
        thermal: bool = True,
        finite_rate: bool = False,
    ) -> Options:
        net = (
            None if name == "cold" else liquid.load(root / "work" / name / "liquid.pt")
        )
        native = "native-test" if finite_rate else "native"
        return cls(
            outflow.Kernel(root / native / "outflow.so", finite_rate=finite_rate),
            net,
            feedback,
            thermal,
        )


def sample(a: np.ndarray, target: bands.Target) -> np.ndarray:
    """Exact 3 km cell centers. Do not extrapolate from the satellite margin."""
    if a.shape[-2:] != reservoir.SHAPE:
        raise ValueError("Misaligned native physics field")
    return tr.sample(a, target.xx, target.yy, edge=False)


def phase_weight(flow: np.ndarray, target: bands.Target, h: int) -> np.ndarray:
    """Lose initial fine phase faster where the trajectories are unresolved."""
    if not 1 <= h <= 18:
        raise ValueError("Invalid phase lead")
    # Apply a Nyquist cutoff in source coordinates. A feature compressed
    # below the final cell spacing cannot justify a sharp prediction.
    factor = reservoir.scale(flow)
    r = tr.sample(factor, (target.xx - tr.OFFSET) / 4, (target.yy - tr.OFFSET) / 4)
    return math.exp(-h / 12) / np.sqrt(r)


def multiscale(
    fine: np.ndarray, coarse: np.ndarray, x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> np.ndarray:
    """Sample two launch resolutions at common advected coordinates."""
    lo = tr.sample(coarse, x, y, edge=False)
    return lo + w * (tr.sample(fine, x, y, edge=False) - lo)


class Hydro:
    """Sequential native-grid solution with a single-hour working set."""

    hydro = VERSION

    def __init__(self, parent: spatial.Structure, options: Options) -> None:
        if (
            parent.pv is None
            or parent.rain_wind is None
            or parent.growth is None
            or parent.rain_path is None
            or parent.evidence is None
        ):
            raise ValueError(
                "Need coupled circulation, spectral evidence, motion and growth"
            )
        self.parent = parent
        scene = self.scene = parent.scene
        self.wind = parent.rain_wind
        self.flow = spin.transport(self.wind) * tr.STRIDE
        self.wave = parent.wave
        self.thermal = scene.thermal[[0, 1, 3]]
        self.coarse = np.stack([tr.smooth(a, 4.0) for a in self.thermal])
        speed = reservoir.expand(self.wind[0]) * tr.STRIDE
        self.registered = liquid.synchronize(scene.launch_radar, scene.issue, speed)
        if options.loading is not None:
            initial = liquid.satellite(options.loading, scene.thermal)
            dx, dy = speed * scene.current_age
            y, x = np.indices(reservoir.SHAPE, dtype="f")
            proxy = tr.sample(initial, x - dx, y - dy, edge=False)
            loading = liquid.combine(proxy, self.registered)
            self.water = np.log1p(loading / liquid.SCALE)
        else:
            loading = None
            self.water = np.zeros(reservoir.SHAPE, "f")
        self.wide = tr.smooth(self.water, 4)
        self.physics = outflow.forecast(
            options.kernel,
            scene,
            self.wind,
            parent.pv.ascent,
            warm=outflow.WARM if options.feedback else 0.0,
            cool=outflow.COOL if options.feedback else 0.0,
            seed=options.thermal,
            loading=loading,
        )
        self.at = 0
        self.layer = None
        self.detail = None

    def advance(self, h: int) -> None:
        if not max(self.at, 1) <= h <= 18:
            raise ValueError("Nonsequential outflow forecast")
        while self.at < h:
            self.layer = next(self.physics)
            self.at += 1
            self.detail = None

    def features(self, h: int, target: bands.Target) -> tuple[np.ndarray, np.ndarray]:
        self.advance(h)
        scene = self.scene
        flow = scene.paths[h, 0] - scene.current_age * scene.velocity[0, 0]
        xx, yy = target.coords(flow)
        cloud = multiscale(
            self.thermal, self.coarse, xx, yy, phase_weight(flow, target, h)
        )
        shift = tr.sample(
            self.parent.growth[h],
            (target.xx - tr.OFFSET) / 4,
            (target.yy - tr.OFFSET) / 4,
        )
        cloud[:2] += shift * tr.sample(scene.thermal[7], xx, yy, edge=False)
        u, v = target.coords(self.flow[h])
        start = multiscale(
            self.water, self.wide, u, v, phase_weight(self.flow[h], target, h)
        )
        # Short-memory measurement channels are distinct from continuously
        # calculated water. Radar support and values share exactly one mask.
        start *= math.exp(-h / 6)
        physical = sample(self.layer[[3, 4, 9, 10, 8, 5]], target)
        latest = scene.paths[h, 3] - scene.radar_age * scene.velocity[0, 3]
        prior = latest - scene.velocity[0, 3]
        echo = np.concatenate(
            [
                tr.sample(scene.radar[:2], *target.coords(latest), edge=False),
                tr.sample(scene.radar[2:], *target.coords(prior), edge=False),
                tr.sample(self.registered, u, v, edge=False),
            ]
        )
        echo *= math.exp(-h / 5)
        fine = np.stack([cloud[0], cloud[1], start, cloud[2], *physical, *echo])
        coarse = scene.low(h, target)
        coarse[14] = 0
        return bands.encode(fine), bands.encode(coarse)

    def support(self, h: int, target: bands.Target) -> np.ndarray:
        self.advance(h)
        if self.detail is None:
            # Relative liquid and convergence encode the spatial phase
            # in this solution. No humidity, pressure or dBZ cutoff is
            # used to paint an echo. Calibrate with and without this cue.
            loading = self.layer[4] + self.layer[7] + 0.5 * self.layer[9]
            self.detail = spatial.anomaly(loading, np.ones_like(loading, bool))
        evolved = sample(self.detail, target)
        traced = tr.sample(
            self.parent.evidence, *target.coords(self.parent.rain_path[h]), edge=False
        )
        wt = math.exp(-h / 6) * phase_weight(self.flow[h], target, h)
        if self.parent.memory is not None:
            wt *= tr.sample(
                self.parent.memory[h],
                (target.xx - tr.OFFSET) / tr.STRIDE,
                (target.yy - tr.OFFSET) / tr.STRIDE,
            )
        cue = evolved + wt * (traced - evolved)
        return np.rint(40 * cue).clip(-127, 127).astype(np.int8)
