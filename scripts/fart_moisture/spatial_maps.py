"""Matched 3 km reflectivity replay using the unmodified FART generator.

The soundings comparator requires no microphysics. Its training recipe zeros
the experimental water channels before inference. Replay the same reference
without loading any solver outputs on the fresh three-hour sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains import moisture_echo as echo
from pipeline.plains import refl_gen as gen
from pipeline.plains.observations import instant
from scripts.fart_moisture import lift, replay
from scripts.fart_moisture.diagnostics import AREA, SUBSET
from scripts.fart_moisture.environment import (
    GRID_VERSION,
    OFFSETS,
    STRIDE,
    TILE,
    environment_file,
)
from scripts.fart_moisture.forecasts import sha

WEIGHTS = "dad501985fc10044020432788ff1096be54b7656a81003ed3fda87a0de850b65"
FIXED = echo.Conditioning(
    center=0.235,
    slope=32,
    cores=4,
    weight=0.88,
    context=0.29,
    stratiform=25,
    convective=16,
    weak=12,
)
SEED = 438


def reference(path: Path) -> echo.Calibration:
    if sha(path) != WEIGHTS:
        raise ValueError("Unknown sounding comparator")
    return echo.Calibration.load(path, "soundings")


@dataclass
class Weather:
    at: np.ndarray
    fine: np.ndarray
    support: np.ndarray
    valid: int
    lead: int
    flow: np.ndarray
    profile: np.ndarray
    prior: np.ndarray
    interpolate: echo.Interpolation

    @classmethod
    def load(cls, root: Path, name: str, job: dict) -> Weather:
        with np.load(environment_file(root, name, job)) as f:
            times = f["times"]
            if (
                int(f["grid_version"]) != GRID_VERSION
                or int(f["init"]) != job["issue"]
                or job["issue"] + job["lead"] != job["valid"]
                or not np.array_equal(times - job["lead"], OFFSETS)
            ):
                raise ValueError("Weather grid or launch does not match")
            at = f["at"]
            fine = f["fine"].astype("f")
            levels = f["levels"]
        use = np.isfinite(fine[..., 0])
        mask = use[SUBSET]
        dry = levels[-1][AREA].astype("f")[mask]
        dummy = np.zeros((len(dry), len(echo.NAMES) + len(echo.HISTORY_NAMES)), "f")
        x = echo.inputs(
            fine[SUBSET][mask],
            dummy,
            dry[:, 5],
            dry[:, 0] + 925.0,
            job["valid"],
            job["lead"],
            "soundings",
            lift.calculate(at, times, levels)[mask],
        )
        profile = np.zeros((*mask.shape, x.shape[-1]), "f")
        profile[mask] = x
        steering = levels[-4:, ..., 18:20].astype("f")
        steering[levels[-4:, ..., 20] <= levels[-4:, ..., 5]] = np.nan
        interp = echo.Interpolation(mask, (TILE, TILE), TILE // 2 % STRIDE)
        fine[~use] = np.array([0, 0, 0, 55, 45, 0, 0, 8, -14, 20, 60, 0, 0, 0])
        base = gen.smooth_prior_from_env(fine[..., 0], fine[..., 1], fine[..., 2])
        return cls(
            at, fine, use, job["valid"], job["lead"], steering, profile, base, interp
        )

    def expand(self, p: np.ndarray) -> np.ndarray:
        if p.shape[-1] == 4:
            p = np.concatenate((p, p), axis=-1)
        return self.interpolate.interpolate(p)

    def prepare(
        self,
        models: dict[str, tuple[str, echo.Conditioning]],
        prediction: dict,
        z: np.ndarray,
    ) -> tuple:
        t = instant(self.valid)
        aux = gen.make_scalar_cond(self.lead, 0.0, t.hour, t.timetuple().tm_yday)
        channels = [replay.channel(self.fine, self.lead, self.prior)]
        for mode, settings in models.values():
            channels.append(
                replay.channel(
                    self.fine, self.lead, self.prior, settings, prediction[mode]
                )
            )
        return channels, [aux] * len(channels), [z] * len(channels)
