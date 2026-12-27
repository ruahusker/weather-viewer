"""Evaluate calibrated likelihood and cloud lifetime on 2025 withheld weeks.

Use probabilities of onset and persistence to guide texture. We have no
knowledge of the preceding observed state at forecast time. In particular
the conditional probabilities never replace unconditional forecast chances.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pipeline.plains import refl_gen as gen
from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_moisture import storm_fit as fit
from scripts.fart_moisture import storm_labels, storm_synthesis
from scripts.fart_moisture.dry_wake import ease
from scripts.fart_moisture.environment import STRIDE, TILE
from scripts.fart_moisture.forecasts import sha

RECEIPT = "e49566227950e61b7e4920dffd987f0fa2d7db0cea0f43fa9f53028a5ce300bc"
COHORT = "2dd3094c76028c5563c95ead02f74dc287e6557005995c0f45dddb2da8354ed5"


def models(path: Path, final: bool = False) -> dict:
    if sha(path) != RECEIPT:
        raise ValueError("Changed transition fits")
    found = {}
    with np.load(path, allow_pickle=False) as z:
        if str(z["code"]) != sha(Path(fit.__file__)) or str(z["manifest"]) != COHORT:
            raise ValueError("Unknown training inputs")
        for mode in fit.MODES:
            for k in [-1] if final else range(fit.K):
                prefix = mode + ("" if final else str(k)) + "_"
                found[mode, k] = fit.Transition(
                    mode, *(z[prefix + name] for name in ("center", "scale", "factors"))
                )
    return found


def channels(
    x: np.ndarray, mask: np.ndarray, sampler: Interpolation, model: fit.Transition
) -> np.ndarray:
    if x.shape != (*mask.shape, len(storm_labels.COLUMNS)) or not np.array_equal(
        mask, sampler.mask
    ):
        raise ValueError("Invalid calibration features")
    prepared = np.zeros((*mask.shape, 8), "f")
    prepared[mask, :3] = model.forecast(x[mask].astype("f2"))
    return sampler.interpolate(prepared)[..., :3].clip(0.0, 1.0)


@dataclass(frozen=True)
class Adjustment:
    base: storm_synthesis.Response
    mode: str
    recenter: float = 0.0
    initiation: float = 0.0
    sustain: float = 0.0
    variable: float = 0.0
    limit: float = 0.0
    focus: float = 0.0
    clearing: float = 0.0
    strength: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in fit.MODES or any(
            not 0.0 <= x <= 1.5
            for x in (
                self.recenter,
                self.initiation,
                self.sustain,
                self.variable,
                self.limit,
                self.focus,
                self.clearing,
                self.strength,
            )
        ):
            raise ValueError("Invalid storm response")

    def predict(self, w: storm_synthesis.State, probs: np.ndarray) -> np.ndarray:
        if (
            probs.shape != (*w.support.shape, 3)
            or not np.isfinite(probs).all()
            or probs.min() < 0
            or probs.max() > 1
        ):
            raise ValueError("Incomplete calibration fields")
        marginal, start, stay = np.moveaxis(probs, -1, 0)
        p = w.cover[..., 1]
        # Compare calibrated areal probability with the original prediction.
        odds = (fit.logit(marginal) - fit.logit(p)).clip(-1.0, 1.0)
        birth = np.log((start + 0.012) / (0.008 + 0.48 * p)).clip(-1.0, 1.0)
        survival = ((stay - 0.50) * 5.0).clip(-1.2, 1.2)
        env = w.structure
        excess = ((marginal - 0.17) / 0.14).clip(-1.0, 1.0)
        # Texture still moves at the forecast winds. Allow a cold, widespread
        # cloud shield to be better organized than short-lived convection.
        signal = (
            self.recenter * odds
            + self.initiation * birth
            + self.sustain * survival
            + self.focus * excess
        )
        if self.variable:
            activity = 0.58 * env.small + 0.42 * env.medium
            burst = ease((0.62 - stay) / 0.32)
            signal += (
                self.variable * burst * (activity - 0.42) * ease((p - 0.055) / 0.145)
            )
        if self.limit:
            # Evaporate moderate echoes when both the coverage and the
            # conditional chance of a new echo are unusually small.
            signal -= (
                self.limit
                * ease((0.22 - marginal) / 0.15)
                * ease((0.10 - start) / 0.07)
            )
        if self.strength:
            anchor = 0.5 * (marginal + start / 0.5)
            force = ease((anchor - 0.07) / 0.14)
            signal += self.strength * (force - 0.4)
        forcing = env.forcing + signal.clip(-1.1, 1.0) / max(
            self.base.main.texture.forcing, 0.01
        )
        w1 = replace(w, structure=replace(env, forcing=forcing))
        y = self.base.predict(w1)
        if self.clearing:
            # Conditions unfavorable for continued cloud water lower the
            # confidence in a weak echo. Leave well supported cores alone.
            decay = (
                ease((0.56 - stay) / 0.23)
                * ease((0.25 - marginal) / 0.17)
                * ease((0.1 - start) / 0.08)
            )
            protect = ease((env.sharp - 20.0) / 15.0)
            y = np.maximum(y, 0.0) * (1.0 - self.clearing * decay * (1.0 - protect))
            y = gen.despeckle_output_dbz(
                np.where((y >= 5.0) & w.support, y, gen.CLEAR_DBZ)
            )
        return y


def designs() -> dict[str, Adjustment]:
    choices = storm_synthesis.designs()
    original = choices["selected"]
    point = Adjustment(original, "point", recenter=0.72)
    tilt = Adjustment(
        choices["flow"],
        "point",
        recenter=0.7,
        initiation=0.32,
        sustain=0.12,
        variable=0.65,
    )
    gain = replace(tilt, focus=0.22)
    guided = replace(gain, base=choices["steer"], sustain=0.18, variable=0.88)
    detailed = replace(
        guided, base=choices["rotation"], focus=0.13, recenter=1.0, initiation=0.4
    )
    return {
        "point": point,
        "moist": replace(point, mode="column"),
        "dynamic": replace(point, mode="motion"),
        "tilt": tilt,
        "growth": gain,
        "guided": guided,
        "thermal": replace(guided, mode="column"),
        "move": replace(guided, mode="motion"),
        "detail": detailed,
        "weak": replace(detailed, limit=0.48, focus=0.05, sustain=0.05, variable=1.25),
        "short": replace(tilt, clearing=0.59, variable=0.28),
        "sector": replace(
            guided, recenter=0.34, sustain=0.05, variable=0.31, focus=0.1, strength=0.55
        ),
    }


def forecast(
    row: dict,
    models: dict,
    variants: dict,
    selected: storm_synthesis.Response,
    fold: int,
) -> np.ndarray:
    state = storm_synthesis.State.from_patch(row)
    sampler = Interpolation(row["coarse"], (TILE, TILE), TILE // 2 % STRIDE)
    x = storm_labels.extract(row)
    forcing = {
        k: channels(x, row["coarse"], sampler, models[k, fold])
        for k in {v.mode for v in variants.values()}
    }
    values = [selected.predict(state)] + [
        v.predict(state, forcing[v.mode]) for v in variants.values()
    ]
    return np.concatenate([row["reference"], np.stack(values)])
