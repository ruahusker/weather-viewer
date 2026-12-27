"""Test erosion at the edge of a moving forecast precipitation band.

The three FART trials are deterministic functions of the same forecast
inputs. Agreement is a support feature and never counted as independent
evidence. Retain the operational 35 dBZ and larger cores. Use no radar
at either verifying time in the prediction function.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import (
    episode_pairs,
    metrics,
    storm_fit,
    storm_labels,
    storm_motion,
    storm_response,
    storm_scores,
    storm_synthesis,
)
from scripts.fart_moisture.dry_wake import ease
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def environment(mask: np.ndarray, field: np.ndarray, width: float) -> np.ndarray:
    """Mean support in a neighborhood with explicit handling of missing terrain."""
    populated = mask.astype("f")
    count = cv2.GaussianBlur(populated, (0, 0), width)
    mean = cv2.GaussianBlur(populated * field, (0, 0), width)
    return np.where(mask, mean / np.maximum(count, 1e-6), 0.0)


@dataclass(frozen=True)
class Edge:
    support: np.ndarray
    core: np.ndarray
    sound: np.ndarray
    trial: np.ndarray
    consensus: np.ndarray
    displacement: np.ndarray
    moistening: np.ndarray
    confidence: np.ndarray
    amplitude: np.ndarray
    drying: np.ndarray

    @classmethod
    def create(
        cls,
        control: np.ndarray,
        profile: np.ndarray,
        trial: np.ndarray,
        state: storm_synthesis.State,
        p: np.ndarray,
        wind: np.ndarray,
    ) -> Edge:
        valid = state.support
        if (
            p.shape != (*valid.shape, 3)
            or wind.shape != (*valid.shape, 2)
            or any(v.shape != valid.shape for v in (control, profile, trial))
            or not all(np.isfinite(v).all() for v in (control, profile, trial, p, wind))
            or np.any((p < 0) | (p > 1))
        ):
            raise ValueError("Invalid edge inputs")
        old = np.maximum(control, 0.0).astype("f")
        sounding = np.maximum(profile, 0.0).astype("f")
        proposed = np.maximum(trial, 0.0).astype("f")
        marginal, onset, retention = np.moveaxis(p, -1, 0)
        # The original narrow echoes and the profile-only synthesis are
        # strongest near credible cores. Estimate proximity without a cutoff.
        cloud = 0.57 * ease((old - 5.0) / 20.0) + 0.43 * ease((sounding - 5.0) / 20.0)
        local = environment(valid, cloud, 2.0)
        surrounding = environment(valid, cloud, 6.0)
        support = ease(1.65 * local + 1.05 * surrounding)
        scene = environment(
            valid,
            np.log1p(7.0 * state.cover[..., 1])
            + 0.24 * state.air[..., 0]
            + 0.20 * state.forcing
            + 0.51 * surrounding,
            3.0,
        )
        # Two points on either side of a storm-following parcel. Removing
        # the common mean suppresses uniform changes in regional humidity.
        mask = valid.astype("f")
        stack = np.stack((scene * mask, mask), axis=-1)
        back = storm_motion.sample(stack, 0.6 * wind)
        ahead = storm_motion.sample(stack, -0.6 * wind)
        trust = ease((np.minimum(back[..., 1], ahead[..., 1]) - 0.55) / 0.45)
        shift = (
            np.tanh(
                2.1
                * (
                    back[..., 0] / back[..., 1].clip(0.01)
                    - ahead[..., 0] / ahead[..., 1].clip(0.01)
                )
            )
            * trust
        )
        moisture = np.tanh(
            0.86 * state.forcing + 0.34 * state.air[..., 0] + 0.40 * shift
        )
        confidence = ease((marginal - 0.07) / 0.20)
        amplitude = ease((onset - 0.045) / 0.135)
        decay = 1.0 - ease((retention - 0.17) / 0.41)
        drying = ease(0.5 - 0.56 * shift - 0.39 * moisture) * (0.51 + 0.49 * decay)
        return cls(
            valid,
            old,
            sounding,
            proposed,
            support,
            shift,
            moisture,
            confidence,
            amplitude,
            drying,
        )


@dataclass(frozen=True)
class Rule:
    spread: float
    near: float
    refresh: float
    flow: float
    fade: float
    trusted: float
    lifecycle: float
    protect: float

    def __post_init__(self) -> None:
        if not all(0 <= v <= 1.5 for v in asdict(self).values()):
            raise ValueError("Unbounded response")

    def predict(self, c: Edge) -> np.ndarray:
        # Move the support contours in the direction of the inflow. This
        # term alone cannot produce echoes in a dry background.
        wet = np.maximum(c.amplitude, c.confidence)
        addition = (
            self.near * (c.consensus - 0.36)
            + self.flow * (0.78 * c.displacement + 0.22 * c.moistening)
            + self.trusted * (wet - 0.47)
            - self.fade * c.drying
            + self.lifecycle * (c.amplitude - 0.4)
        )
        # The narrow and broad generators have different timing. Allow
        # them to reinforce a real line without filling every weak gap.
        seed = np.maximum(c.core, c.sound * 0.92)
        body = c.trial * (1.0 - self.spread) + self.spread * c.sound
        local = ease((np.maximum(c.trial, c.sound) - 5.0) / 12.0)
        body += local * 9.0 * addition.clip(-1.35, 1.10)
        core_gain = 1.0 - self.refresh * ease((c.drying - 0.10) / 0.63) * (
            1.0 - 0.50 * wet
        )
        edge = np.maximum(body, seed * core_gain)
        # Stricter overlap does not change the public 35+ echo counts.
        gate = ease((c.core - 23.0) / 12.0) * self.protect
        edge = edge + gate * (c.core - edge)
        edge = np.where(c.core >= 35.0, c.core, edge.clip(0, 34.94))
        return gen.despeckle_output_dbz(
            np.where(c.support & (edge >= 5.0), edge, gen.CLEAR_DBZ)
        )


def rules() -> dict[str, Rule]:
    return {
        "join": Rule(0.0, 0.00, 0.0, 0.0, 0.0, 0.0, 0.0, 0.95),
        "align": Rule(0.04, 0.68, 0.08, 0.19, 0.14, 0.22, 0.14, 0.95),
        "focus": Rule(0.02, 1.12, 0.04, 0.20, 0.21, 0.62, 0.18, 0.95),
        "front": Rule(0.04, 0.36, 0.24, 0.60, 0.45, 0.32, 0.18, 0.95),
        "dry": Rule(0.02, 0.32, 0.42, 0.72, 0.78, 0.52, 0.28, 0.95),
        "supply": Rule(0.07, 0.65, 0.36, 0.88, 0.46, 0.20, 0.55, 0.95),
        "match": Rule(0.25, 0.85, 0.09, 0.32, 0.18, 0.34, 0.18, 0.95),
    }


def prepare(
    row: dict, weights: storm_fit.Transition, old: storm_synthesis.Response
) -> Edge:
    state = storm_synthesis.State.from_patch(row)
    wind = storm_motion.Wind.from_patch(row)
    p = storm_response.channels(
        storm_labels.extract(row), row["coarse"], wind.sampler, weights
    )
    return Edge.create(
        row["reference"][0],
        row["reference"][1],
        old.predict(state),
        state,
        p,
        wind.layer("700", 0.83),
    )


def run(
    root: Path, dest: Path, step: int, limit: int, mode: str, choices: dict
) -> None:
    if dest.exists() or not choices:
        raise ValueError("A fresh comparison is required")
    old = storm_synthesis.designs()["selected"]
    models = storm_response.models(root / "fitted-1.npz")
    start = time.monotonic()
    output = []
    for n, (rows, obs) in enumerate(episode_pairs.development(root, limit, step)):
        fold = int(storm_fit.group(np.array([int(rows[1]["valid"])]))[0])
        full = []
        for row in rows:
            c = prepare(row, models[mode, fold], old)
            predictions = [rule.predict(c) for rule in choices.values()]
            if any(not np.array_equal(a >= 35, c.core >= 35) for a in predictions):
                raise ValueError("Public strong echoes changed")
            prior = np.where(c.trial >= 5, c.trial, gen.CLEAR_DBZ)
            full.append(
                np.concatenate([row["reference"], np.stack([prior, *predictions])])
            )
        output.append(storm_scores.results(rows, obs, *full))
        if n == 0 or (n + 1) % 100 == 0:
            LOG.info("%d pairs, %.2f s", n + 1, time.monotonic() - start)
    info = {
        "code": sha(Path(__file__)),
        "fit": storm_response.RECEIPT,
        "mode": mode,
        "step": step,
        "limit": limit,
        "designs": {k: asdict(v) for k, v in choices.items()},
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            info=json.dumps(info),
            levels=metrics.LEVELS,
            columns=metrics.TOTALS,
            methods=(*storm_synthesis.BASE, "selected", *choices),
            **{k: np.stack([q[k] for q in output]) for k in output[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mode", choices=storm_fit.MODES, default="point")
    parser.add_argument("--choice", nargs="+", choices=tuple(rules()))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    selected = rules()
    if args.choice:
        selected = {k: selected[k] for k in args.choice}
    run(args.path, args.output, args.step, args.limit, args.mode, selected)
