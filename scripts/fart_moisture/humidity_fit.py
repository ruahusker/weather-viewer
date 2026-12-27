"""Development of limited 500 hPa dew point adjustments from ATMS channels.

Use common geometry and availability with and without measured temperatures.
No ensemble-spread input, forecast retrieval or humidity analysis is needed.
Correct only the valid 500 hPa moisture component *after* calibration, to
avoid altering temperature, winds, pressure or terrain support.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from pipeline.plains.observations import LEVELS
from pipeline.plains.products import rh
from scripts.fart_moisture import orbit_pairs as op
from scripts.fart_moisture.microwave_fit import Fit
from scripts.fart_moisture.microwave_pairs import Sample
from scripts.fart_moisture.orbit_projection import Air, above

K = LEVELS.index(500)
LOG = logging.getLogger(__name__)
CHANNEL = "p700"
VIEWS = ("public", "blind", "atms")


def predictors(
    anchors: np.ndarray,
    positions: np.ndarray,
    issue: np.ndarray,
    lead: np.ndarray,
    upwind: np.ndarray,
) -> Sample:
    if (
        anchors.shape != (len(issue), len(positions), 8, 5)
        or not np.isfinite(anchors).all()
        or positions.shape[1] != 3
        or not np.isfinite(positions).all()
        or lead.shape != issue.shape
        or np.any((lead < 1) | (lead > 18))
        or upwind.shape != (*anchors.shape[:2], 20)
    ):
        raise ValueError("Invalid forecast geometry")
    dummy = np.zeros((*anchors.shape[:-1], 2), "f")
    ref, x, available = op.features(anchors, dummy, positions, lead, issue, K)
    if x.shape[-1] != 35 or not np.isfinite(x).all() or not np.isfinite(upwind).all():
        raise ValueError("Weather inputs changed")
    obs = np.where(available[..., None], upwind, 0.0)
    ref = np.where(available, ref, 0.0)
    # The two held-out slots for ensemble spread are unavailable at issue.
    env = np.concatenate((x[..., :31], x[..., -2:]), axis=-1)
    return Sample(issue, np.full_like(ref, np.nan), ref, env, np.zeros_like(obs), obs)


def sample(p: op.Pairs) -> Sample:
    a = p.air
    method = op.METHODS.index(CHANNEL)
    d = predictors(
        a.original[:, 0], a.positions, a.t, a.lead[:, 0], p.obs[:, 0, method]
    )
    if a.year < 2026:
        d.response = p.sample(500, 0, CHANNEL).response
    return d


def design(d: Sample, channels: bool, nonlinear: bool) -> tuple[np.ndarray, np.ndarray]:
    x, use = d.design("upwind", channels)
    if not nonlinear:
        return x, use
    ref = d.reference
    dry = np.maximum(0.43 - ref, 0) * 4
    moist = np.maximum(ref - 0.6, 0) * 4
    age = d.upwind[..., 1]
    distance = d.upwind[..., 4]
    # Include regime interactions for the two fits with exactly the same
    # coverage and geometry. Zero radiance columns in the blind control.
    extra = [dry, moist, dry * age, moist * age, dry * distance, moist * distance]
    velocity = np.hypot(d.env[..., 19], d.env[..., 20])
    extra.extend([velocity, velocity * age])
    tb = d.upwind[..., 6:11]
    temp = d.env[..., 22] + 273.15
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
    if not channels:
        additions[..., 8:] = 0.0
    return np.concatenate([x, additions], axis=-1).astype("f"), use


@dataclass(frozen=True)
class Recipe:
    penalty: float = 0.04
    huber: float = 0.0
    dry: float = 1.0
    nonlinear: bool = False
    limit: float = 4.0
    positive: float = 1.0
    weather: float = 1.0
    age_discount: float = 0.0

    def __post_init__(self) -> None:
        if not (
            0 < self.penalty <= 1
            and 0 <= self.huber <= 1
            and 1 <= self.dry <= 2
            and 1 <= self.limit <= 6
            and 0.25 <= self.positive <= 1
            and 0 <= self.weather <= 1
            and 0 <= self.age_discount <= 1
        ):
            raise ValueError("Invalid moisture limits")

    def key(self) -> tuple:
        return self.penalty, self.huber, self.dry, self.nonlinear

    def fit(self, d: Sample, channels: bool) -> Fit:
        x, use = design(d, channels, self.nonlinear)
        ok = use & np.isfinite(d.response)
        year = (
            d.times.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
        )
        if set(year) != {2023, 2024} or ok.sum() < 30000:
            raise ValueError("Require both designated training years")
        y = d.response[ok].astype(float)
        residual = y - d.reference[ok]
        a = x[ok].astype(float)
        model = Fit(
            "rh500",
            "upwind",
            channels,
            a.mean(0),
            a.std(0).clip(1e-5),
            np.zeros(a.shape[1] + 1),
        )
        mat = model.design(a)
        reg = np.eye(mat.shape[1]) * self.penalty * len(mat)
        base = 1 + (self.dry - 1) * np.clip((0.36 - y) / 0.2, 0, 1)
        for i in range(8 if self.huber else 1):
            w = base
            if i:
                e = np.abs(mat @ model.theta - residual)
                weight = self.huber / np.maximum(e, self.huber)
                w = base * weight / weight.mean()
            model.theta = np.linalg.solve(
                mat.T @ (mat * w[:, None]) + reg, mat.T @ (residual * w)
            )
        if not np.isfinite(model.theta).all():
            raise ValueError("Invalid adjustment")
        return model

    def increments(
        self, d: Sample, fits: tuple[Fit, Fit]
    ) -> tuple[np.ndarray, np.ndarray]:
        gates = []
        values = []
        for has, model in zip((False, True), fits, strict=True):
            x, use = design(d, has, self.nonlinear)
            if (
                model.channels != has
                or model.view != "upwind"
                or model.target != "rh500"
                or x.shape[-1] != len(model.center)
            ):
                raise ValueError("Different microwave model")
            adjustment = np.zeros(d.reference.shape)
            adjustment[use] = model.design(x[use]) @ model.theta
            gates.append(use)
            values.append(adjustment)
        if not np.array_equal(*gates):
            raise ValueError("Controls have different support")
        correction = np.stack(
            [self.weather * values[0], values[1] - (1 - self.weather) * values[0]],
            axis=-1,
        )
        factor = 1 - self.age_discount * np.clip((d.upwind[..., 1] - 4) / 4, 0.0, 1.0)
        correction *= np.where(correction > 0, self.positive, 1.0) * factor[..., None]
        return correction.clip(-0.25, 0.25), gates[0]

    def delta(
        self, anchors: np.ndarray, d: Sample, fits: tuple[Fit, Fit]
    ) -> np.ndarray:
        change, ok = self.increments(d, fits)
        if ok.shape != anchors.shape[:2]:
            raise ValueError("Different station count")
        t = anchors[..., K, 0, None]
        dew = anchors[..., K, 1, None]
        target = (d.reference[..., None] + change).clip(0.0, 1.0)
        revised = op.limited_dewpoint(
            t, dew, target, np.broadcast_to(ok[..., None], target.shape), self.limit
        )
        return np.where((change != 0) & ok[..., None], revised - dew, 0.0).astype("f")

    def project(self, a: Air, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (
            delta.shape != (*a.original[:, 0].shape[:2], 2)
            or not np.isfinite(delta).all()
            or np.max(abs(delta)) > self.limit + 0.001
        ):
            raise ValueError("Invalid dew point correction")
        base = a.projection[:, 0]
        valid = above(base, a.ground[:, 0, :, 5], a.ground[:, 0, :, 0])[..., K]
        flat = delta.transpose(1, 0, 2).reshape(len(a.positions), -1)
        n = len(a.t)
        change = (
            (a.weights @ flat)
            .reshape(len(a.ids), n, 2)
            .transpose(1, 0, 2)
            .clip(-self.limit, self.limit)
        )
        before = base[..., K, 1]
        t = base[..., K, 0]
        # Interpolation permits small negative weights. Preserve the exact
        # unmodified control, including a possible supersaturated input.
        # Limit only actual corrections and skip an unresolvable input.
        changeable = (valid & (before <= t + self.limit))[..., None] & (change != 0)
        adjusted = np.minimum(before[..., None] + change, t[..., None])
        dew = np.concatenate(
            [
                before[..., None],
                np.where(changeable, adjusted, before[..., None]),
            ],
            axis=-1,
        )
        if (
            not np.isfinite(dew).all()
            or np.any(changeable & (dew[..., 1:] > t[..., None] + 0.001))
            or np.any(abs(dew - before[..., None]) > self.limit + 0.001)
        ):
            raise ValueError("Bad adjusted dew point")
        return rh(t[..., None], dew), dew


def recipes() -> dict[str, Recipe]:
    plain = Recipe()
    robust = replace(plain, huber=0.13)
    extra = replace(robust, nonlinear=True)
    dry = replace(extra, dry=1.22)
    return {
        "base": plain,
        "robust": robust,
        "linear_dry": replace(robust, dry=1.22),
        "interaction": extra,
        "dry": dry,
        "arid": replace(extra, dry=1.42),
        "relative": replace(extra, weather=0.0),
        "relative_dry": replace(dry, weather=0.0),
        "partial": replace(dry, weather=0.50),
        "narrow": replace(dry, limit=3.0),
        "wide": replace(dry, limit=5.0),
        "reserve": replace(extra, positive=0.65),
        "careful": replace(dry, positive=0.8),
        "fresh": replace(dry, age_discount=0.75),
        "soft": replace(dry, penalty=0.12),
    }


def develop(root: Path, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    fit = Sample.combine([sample(op.Pairs.read(root, y)) for y in (2023, 2024)])
    p = op.Pairs.read(root, 2025)
    d = sample(p)
    a = p.air
    t = p.truth[:, 0, a.ids]
    measured = op.measured(t, a.positions[a.ids, 2], K)
    use = (
        measured
        & above(a.projection[:, 0], a.ground[:, 0, :, 5], a.ground[:, 0, :, 0])[..., K]
    )
    truth = op.humidity(t, K) * 100.0
    bank = {}
    result = {}
    for name, r in recipes().items():
        if r.key() not in bank:
            bank[r.key()] = tuple(r.fit(fit, x) for x in (False, True))
        inc = r.delta(a.original[:, 0], d, bank[r.key()])
        values, dew = r.project(a, inc)
        valid = {
            "all": use,
            "dry": use & (truth < 25),
            "wet": use & (truth >= 75),
            "moderate": use & (truth >= 25) & (truth < 75),
        }
        line = {"settings": asdict(r)}
        for label, ix in valid.items():
            diff = values[ix].astype(float) - truth[ix, None]
            line[label] = {
                "count": len(diff),
                "mae": np.abs(diff).mean(0).tolist(),
                "bias": diff.mean(0).tolist(),
                "mse": (diff**2).mean(0).tolist(),
                "dew": np.abs(dew[ix] - t[..., K, 1][ix, None])
                .mean(0, dtype=float)
                .tolist(),
            }
        result[name] = line
        LOG.info("%s MAE %s", name, np.round(line["all"]["mae"], 4))
    dest.write_text(
        json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    develop(args.root, args.dest)
