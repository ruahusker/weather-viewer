"""Observation-only forecast of one 500 hPa moisture increment.

Coefficients fit on 2023–24 balloons and measured microwave radiances.
Features follow the fixed station study, including its ordering and dtypes.
Only the active forecast's upper-air anchors and the local ATMS cache enter
this calculation. No external analyses, retrievals or live network access.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from . import atms_columns as sensor
from .atms_columns import META, N
from .humidity500 import LIMIT, STATIONS, Correction, K, timing
from .observations import hour
from .products import rh

COORDINATES = "18ebd3e046167d8af75d2dade0bff497c3e57fe40a34903dbace27693c349759"
FIT = "3fd78639489b4012d7464500be3f79097ee1b4223751020863865201118fb6ec"
WIDTH = 92


def time_location(t: np.ndarray, pos: np.ndarray) -> np.ndarray:
    phase = t[:, None] * 2 * np.pi / (24 * 365.2425)
    hour = t[:, None] * np.pi / 12.0
    lon, lat, z = pos.T
    return np.stack(
        np.broadcast_arrays(np.cos(phase), np.sin(phase), np.cos(hour), lon, lat, z),
        axis=-1,
    )


def column(air: np.ndarray, elevation: np.ndarray) -> np.ndarray:
    shape = air.shape[:-2]
    a = air[..., :5, :]
    above = (a[..., 4] > elevation[..., None]) & np.isfinite(a).all(axis=-1)
    # Retain explicit missing-level masks. Use only genuine above-ground
    # temperature, moisture and wind features. Zero is a masked placeholder.
    only = np.where(above[..., None], a, 0.0)
    t, d, u, v, _z = np.moveaxis(only, -1, 0)
    h = np.where(above, rh(t, d), 0.0)
    return np.stack((above, t, h, u, v), axis=-1).reshape(*shape, -1)


def beam_matrix(observation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if observation.shape[-1] != N or np.any(~np.isfinite(observation)):
        raise ValueError("Unexpected beam array")
    p = observation[..., 0:1] > 0
    x = observation[..., len(META) :]
    angle = observation[..., 3:4] * np.pi / 180.0
    # Let the learner distinguish colder readings from edge-of-scan cooling.
    cold = np.maximum(242.0 - x[..., :5], 0.0)
    contrast = x[..., :5] - x[..., 4:5]
    cross = contrast[..., :4] * (1.0 - np.cos(angle))
    return observation[..., : len(META)], np.where(
        p, np.concatenate((x, cold, cross), axis=-1), 0.0
    )


def design(
    air: np.ndarray,
    pos: np.ndarray,
    issue: np.ndarray,
    lead: np.ndarray,
    obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predictor matrix, FART humidity fraction and validity of each source."""
    if (
        air.shape != (len(issue), STATIONS, 8, 5)
        or pos.shape != (STATIONS, 3)
        or obs.shape != (*air.shape[:2], N)
        or lead.shape != issue.shape
        or np.any(lead != ((-issue - 2) % 12 + 2))
        or not all(np.isfinite(v).all() for v in (air, pos, obs))
    ):
        raise ValueError("Invalid atmospheric inputs")
    eligible = air[..., K, 4] > pos[:, 2]
    ref = np.where(eligible, rh(air[..., K, 0], air[..., K, 1]) * 0.01, 0.0)
    place = time_location(issue + lead, pos)
    terms = column(air, pos[:, 2])
    duration = np.broadcast_to(lead[:, None], ref.shape)
    basis = np.stack((duration, np.exp(-duration / 6)), axis=-1)
    env = np.where(
        eligible[..., None], np.concatenate((place, terms, basis), axis=-1), 0.0
    )
    obs = np.where(eligible[..., None], obs, 0.0)
    geometry, measurement = beam_matrix(obs)
    x = np.concatenate([env, geometry, measurement], axis=-1).astype("f")
    # Regime, pass age, beam geometry, velocity and spectral contrasts.
    dry = np.maximum(0.43 - ref, 0) * 4
    moist = np.maximum(ref - 0.6, 0) * 4
    age = obs[..., 1]
    distance = obs[..., 4]
    # Include regime interactions for the two fits with exactly the same
    # coverage and geometry. Zero radiance columns in the blind control.
    extra = [dry, moist, dry * age, moist * age, dry * distance, moist * distance]
    velocity = np.hypot(env[..., 19], env[..., 20])
    extra.extend([velocity, velocity * age])
    tb = obs[..., 6:11]
    temp = env[..., 22] + 273.15
    for j in [0, 2, 4]:
        thermal = np.clip((tb[..., j] - temp) / 22, -2.8, 2.8)
        extra.extend([thermal * dry, thermal * moist, thermal**2, thermal * age])
    for i, j in [(0, 2), (2, 4)]:
        relative = np.clip((tb[..., i] - tb[..., j]) / 15, -2, 2)
        extra.extend(
            [
                relative * dry,
                relative * moist,
                relative**2,
                relative * age,
                relative * velocity,
            ]
        )
    additions = np.stack(extra, axis=-1)

    result = np.concatenate([x, additions], axis=-1).astype("f")
    if result.shape[-1] != WIDTH or not np.isfinite(result).all():
        raise ValueError("Unexpected microwave predictor layout")
    return result, ref, obs[..., 0] > 0


def limited_dewpoint(
    t: np.ndarray,
    d: np.ndarray,
    desired: np.ndarray,
    eligible: np.ndarray,
    limit: float = LIMIT,
) -> np.ndarray:
    """Invert water-relative saturation with the same constants used by FART."""
    if (
        not 0 < limit <= 10
        or not np.isfinite(desired[eligible]).all()
        or np.any(eligible & ((desired < 0) | (desired > 1)))
        or not np.isfinite(t).all()
        or not np.isfinite(d).all()
    ):
        raise ValueError("Invalid humidity or temperature")
    ratio = np.log(np.clip(desired, 0.002, 1)) / 17.625 + t / (243.04 + t)
    lifted = 243.04 * ratio / (1 - ratio)
    delta = np.clip(lifted - d, -limit, limit)
    return np.where(eligible, np.minimum(t, d + delta), d).astype(d.dtype)


@dataclass(frozen=True)
class Regression:
    center: np.ndarray
    scale: np.ndarray
    theta: np.ndarray

    @classmethod
    def load(cls, path: Path) -> Regression:
        if hashlib.sha256(path.read_bytes()).hexdigest() != FIT:
            raise ValueError("Unknown ATMS weights")
        with np.load(path, allow_pickle=False) as f:
            if (
                str(f["target"]) != "rh500"
                or str(f["view"]) != "upwind"
                or not bool(f["channels"])
            ):
                raise ValueError("Incorrect ATMS model type")
            model = cls(f["center"], f["scale"], f["theta"])
        if (
            model.center.shape != (WIDTH,)
            or model.scale.shape != (WIDTH,)
            or model.theta.shape != (WIDTH + 1,)
            or np.any(model.scale <= 0)
            or not all(
                np.isfinite(q).all() for q in (model.center, model.scale, model.theta)
            )
        ):
            raise ValueError("Invalid ATMS weights")
        return model

    def delta(
        self,
        air: np.ndarray,
        pos: np.ndarray,
        issue: np.ndarray,
        lead: np.ndarray,
        obs: np.ndarray,
    ) -> np.ndarray:
        x, ref, ok = design(air, pos, issue, lead, obs)
        change = np.zeros(ref.shape)
        z = np.clip((x[ok] - self.center) / self.scale, -5.0, 5.0)
        change[ok] = np.column_stack((np.ones(len(z)), z)) @ self.theta
        goal = np.clip(ref + change.clip(-0.25, 0.25), 0.0, 1.0)
        t, d = air[..., K, 0], air[..., K, 1]
        revised = limited_dewpoint(t, d, goal, ok)
        return np.where((change != 0) & ok, revised - d, 0.0).astype("f")


def predict(
    folder: Path,
    source: Path,
    init: datetime,
    anchors: np.ndarray,
    positions: np.ndarray,
) -> tuple[Correction | None, dict]:
    """Read available passes once, record their provenance, skip missing coverage."""
    now = hour(init)
    lead = timing(now)
    if (
        anchors.ndim != 4
        or len(anchors) <= lead
        or anchors.shape[1:] != (STATIONS, 8, 5)
        or positions.shape != (STATIONS, 3)
        or hashlib.sha256(positions.astype("<f4").tobytes()).hexdigest() != COORDINATES
    ):
        raise ValueError("Unexpected FART station geometry")
    positions = positions.astype("f").astype(float)
    weights = Regression.load(folder / "atms.npz")
    passes, receipt = sensor.available(source, init)
    obs = sensor.upstream(passes, positions, anchors[lead], lead)
    supported = obs[:, 0] > 0
    info = {
        "lead": lead,
        "pass_files": receipt,
        "anchors": int(supported.sum()),
        "channels": list(sensor.atms.BANDS),
    }
    if not np.any(supported):
        info["changed"] = 0
        return None, info
    delta = weights.delta(
        anchors[lead : lead + 1].astype("f"),
        positions,
        np.asarray([now]),
        np.array([lead]),
        obs[None],
    )[0]
    if np.any(delta[~supported]):
        raise ValueError("Adjustment without supporting observations")
    info.update(
        changed=int(np.count_nonzero(delta)),
        maximum_C=float(np.max(abs(delta))),
        oldest_hours=float(obs[supported, 1].max()),
        youngest_hours=float(obs[supported, 1].min()),
    )
    return (Correction(lead, delta) if info["changed"] else None), info


# These immutable proofs bind the weights and both comparators to the
# 2026 blind verification. The later rollout check has its own release pin.
LOCK = "99b20880b84227e00ab7655ae62f7b298f616a2fe21b5bd2a181b2e7494127c9"
HOLDOUT = "f1e36b36438fee0ae32639580d934fae011122f48b5b06c33ca445ca4ecb019f"
PARENT = "3337194ed3b0501c5163734d33525f615b1de90c05abffa7cbc0e190d6b1fc71"
AIR = "377a3977bbcedfe1df10c893ab73f2a20823e85893c35c3fe66cfb4535ce3f59"
CORE = "08b0b9116155e4ccd74cc857b981e3e8fda42dd66f0702ce4c97fb11125ef68d"


def validate(report: dict, parent: str, hashes: dict) -> None:
    """Require locked training, delayed-observation tests and rollout evidence."""
    if (
        hashes["atms.npz"] != FIT
        or hashes["holdout.json"] != HOLDOUT
        or parent != PARENT
        or report["decision"] != LOCK
        or report["coordinates"] != COORDINATES
        or report["parent"] != PARENT
        or report["air"] != AIR
        or report["core"] != CORE
        or report["last_valid"] < 499404
        or report["target"] != "rh500"
        or report["timing"] != "first-flight-linear-v1"
        or report["limit_C"] != LIMIT
        or report["parity_checks"] != 3 * 1104 * STATIONS
        or report["checked_runs"] < 3
        or report["rollout_passed"] is not True
    ):
        raise ValueError("Unverified microwave humidity companion")
