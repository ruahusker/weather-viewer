"""Fit a bounded rotation to the wind forecast and test angular confidence.

Only the frozen station forecasts enter this estimator. Train on reports in
2020 through 2024. Compare on a common 2025 sample and leave 2026 unopened.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.records import coordinates
from scripts.fart_moisture import barometer_samples as data
from scripts.fart_moisture import wind_frame as wind
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
RIDGES = (0.025, 0.20, 1.2)
METHODS = ("speed", "local", "initial", "balance", "regime")
STATS = (
    "n",
    "abs_angle",
    "within45",
    "sum_cos",
    "n_all",
    "sum_vector",
    "sq_vector",
    "brier",
    "prob",
    "event",
    "rotation",
)
LIMIT = np.deg2rad(18.0)
BLOCK = 24


def length(names: list[str], mode: str) -> int:
    return {
        "speed": names.index("direction_east"),
        "local": names.index("previous_along"),
        "initial": names.index("near_balanced_along"),
        "balance": names.index("weak_previous_left"),
        "regime": len(names),
    }[mode]


def target(angle: np.ndarray) -> np.ndarray:
    return np.stack(
        (np.cos(angle), np.sin(angle), (np.abs(angle) <= np.pi / 4)), axis=-1
    )


@dataclass
class Fit:
    names: list[str]
    gram: np.ndarray
    rows: int = 0

    @classmethod
    def blank(cls, names: list[str]) -> Fit:
        dim = len(names) + 4
        return cls(names, np.zeros((dim, dim)))

    def add(self, x: np.ndarray, angle: np.ndarray) -> None:
        if x.shape != (*angle.shape, len(self.names)) or not np.isfinite(x).all():
            raise ValueError("Bad wind features")
        valid = np.isfinite(angle)
        a = x[valid].astype("d")
        y = target(angle[valid].astype("d"))
        z = np.concatenate((np.ones((len(a), 1)), a, y), axis=1)
        self.rows += len(a)
        self.gram += z.T @ z

    def solve(self, mode: str, ridge: float) -> np.ndarray:
        n = length(self.names, mode)
        if self.rows <= n or not ridge > 0:
            raise ValueError("Insufficient cases or missing regularization")
        m = self.gram / self.rows
        sl = slice(1, n + 1)
        center = m[0, sl]
        y = m[0, -3:]
        cov = m[sl, sl] - np.outer(center, center)
        scale = np.sqrt(np.diag(cov).clip(1e-8))
        xy = (m[sl, -3:] - np.outer(center, y)) / scale[:, None]
        coef = (
            np.linalg.solve(cov / scale[:, None] / scale + ridge * np.eye(n), xy)
            / scale[:, None]
        )
        return np.vstack([y - center @ coef, coef])


def batches(record: data.Forecast, ops: wind.Frame, home: np.ndarray):
    for j in range(0, len(record.valid), BLOCK):
        sl = slice(j, j + BLOCK)
        x, names = ops.features(record.values[sl], record.lead[sl], record.valid[sl])
        yield sl, x[:, home], names


def train(root: Path, ops: wind.Frame) -> dict:
    model = None
    for year in range(2020, 2025):
        f = data.read(root, year)
        truth = data.reports(year, f.valid, f.ids[f.home])
        error = wind.error(f.values[:, -1][:, f.home, 2:4], truth[..., 2:4])
        for sl, x, names in batches(f, ops, f.home):
            if model is None:
                model = Fit.blank(names)
            if names != model.names:
                raise ValueError("Training layout")
            model.add(x, error[sl])
        LOG.info("trained to %d with %d defined directions", year, model.rows)
    coef = {f"{m}_{r}": model.solve(m, r).tolist() for m in METHODS for r in RIDGES}
    return {
        "mean": (model.gram[0, -3:] / model.rows).tolist(),
        "rows": model.rows,
        "names": model.names,
        "coef": coef,
        "data": {str(k): v for k, v in data.TRAINING.items() if k <= 2024},
    }


def predictions(x: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        len(weights) > 1 + x.shape[-1]
        or weights.shape[-1] != 3
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid calibration")
    model = x[..., : len(weights) - 1] @ weights[1:] + weights[0]
    c, s, p = np.moveaxis(model, -1, 0)
    return np.arctan2(s, c.clip(0.30)).clip(-LIMIT, LIMIT), p.clip(0, 1)


def totals(
    pred: np.ndarray,
    truth: np.ndarray,
    delta: np.ndarray,
    prob: np.ndarray,
    minimum: float = 0,
) -> np.ndarray:
    """Report conditional angles and unconditional vector error independently."""
    start = wind.error(pred, truth)
    q = wind.rotate(pred, delta)
    a = np.abs(wind.error(q, truth))
    valid = np.hypot(truth[..., 0], truth[..., 1]) >= minimum
    ok = valid & np.isfinite(start)
    e = np.linalg.norm(q - truth, axis=-1)
    # Confidence always concerns the same original heading.
    event = np.abs(start) <= np.pi / 4

    def total(z: np.ndarray, mask: np.ndarray = ok) -> np.ndarray:
        return np.where(mask, z, 0).sum(axis=1, dtype="d")

    return np.stack(
        [
            ok.sum(1),
            total(np.rad2deg(a)),
            total(a <= np.pi / 4),
            total(np.cos(a)),
            valid.sum(1),
            total(e, valid),
            total(e * e, valid),
            total((prob - event) ** 2),
            total(prob),
            total(event),
            total(np.rad2deg(abs(delta))),
        ],
        axis=-1,
    )


def evaluate(root: Path, ops: wind.Frame, recipe: dict, output: Path) -> None:
    f = data.read(root, 2025)
    obs = data.reports(2025, f.valid, f.ids[f.home])[..., 2:4]
    pred = f.values[:, -1][:, f.home, 2:4]
    methods = ["forecast", *recipe["coef"]]
    minimum = [0.0, 15.0]
    stats = []
    for sl, x, names in batches(f, ops, f.home):
        if recipe["names"] != names:
            raise ValueError("Changed direction inputs")
        values = []
        for m in methods:
            if m == "forecast":
                delta = np.zeros(x.shape[:2], "f")
                p = delta + recipe["mean"][2]
            else:
                delta, p = predictions(x, np.asarray(recipe["coef"][m], "f"))
            values.append(
                np.stack([totals(pred[sl], obs[sl], delta, p, h) for h in minimum], 1)
            )
        stats.append(np.stack(values, 1))
    with output.with_suffix(".part").open("wb") as buf:
        np.savez_compressed(
            buf,
            methods=methods,
            stats=np.concatenate(stats),
            columns=STATS,
            minimum=minimum,
            valid=f.valid,
            lead=f.lead,
            meta=json.dumps(
                {
                    "fit": recipe,
                    "code": sha(Path(__file__)),
                    "frame": sha(Path(wind.__file__)),
                    "development": data.TRAINING[2025],
                },
                allow_nan=False,
            ),
        )
    output.with_suffix(".part").replace(output)
    LOG.info("Saved %s %s", output, sha(output))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    ids, _ = data.history.stations()
    ops = wind.Frame.build(coordinates(catalog()["surface"])[ids])
    evaluate(a.root, ops, train(a.root, ops), a.output)
