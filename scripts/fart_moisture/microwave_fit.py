"""Matched microwave experiment with regularized forecast error corrections.

Use the same sample, architecture, correction size bounds and objective with
and without the measured channels. Select using development years only.
The 2026 execution requires a previously frozen specification and fit hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from scripts.fart_moisture.microwave_pairs import TARGETS, VIEWS, Sample, read_year
from scripts.fart_moisture.surface_scores import bounds, interval, records

LOG = logging.getLogger(__name__)
PENALTIES = (0.005, 0.04, 0.2)


def sha(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


@dataclass
class Fit:
    target: str
    view: str
    channels: bool
    center: np.ndarray
    scale: np.ndarray
    theta: np.ndarray

    def design(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((x - self.center) / self.scale, -5.0, 5.0)
        return np.column_stack((np.ones(len(z)), z))

    @classmethod
    def train(
        cls, d: Sample, name: str, view: str, channels: bool, penalty: float
    ) -> Fit:
        x, has = d.design(view, channels)
        ok = has & np.isfinite(d.response)
        if ok.sum() < 500 or not np.isfinite(d.reference[ok]).all() or penalty <= 0:
            raise ValueError("Insufficient fitting data")
        y = d.response[ok].astype(float)
        p = d.reference[ok].astype(float)
        x = x[ok].astype(float)
        center, scale = x.mean(0), x.std(0).clip(1.0e-5)
        fit = cls(name, view, channels, center, scale, np.zeros(x.shape[1] + 1))
        matrix = fit.design(x)
        if name.startswith("pop"):
            raw = logit(np.clip(p, 0.0005, 0.9995))

            def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
                lp = raw + matrix @ beta
                return np.mean(np.logaddexp(0.0, lp) - y * lp) + 0.5 * penalty * (
                    beta @ beta
                ), matrix.T @ (expit(lp) - y) / len(y) + penalty * beta

            sol = minimize(
                loss,
                fit.theta,
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 200, "ftol": 1.0e-11},
            )
            if not sol.success:
                raise ValueError(str(sol.message))
            fit.theta = sol.x
        else:
            n = len(y)
            regularizer = np.eye(matrix.shape[1]) * penalty * n
            fit.theta = np.linalg.solve(
                matrix.T @ matrix + regularizer, matrix.T @ (y - p)
            )
        if not np.isfinite(fit.theta).all():
            raise ValueError("Non-finite fit")
        return fit

    def predict(self, d: Sample) -> tuple[np.ndarray, np.ndarray]:
        x, available = d.design(self.view, self.channels)
        result = d.reference.astype(float, copy=True)
        delta = self.design(x[available]) @ self.theta
        if self.target.startswith("pop"):
            result[available] = expit(
                logit(result[available].clip(0.0005, 0.9995)) + delta.clip(-2.0, 2.0)
            )
        else:
            result[available] = np.clip(
                result[available] + delta.clip(-0.25, 0.25), 0.0, 1.0
            )
        return result, available

    def save(self, path: Path) -> str:
        if path.exists():
            raise FileExistsError(path)
        np.savez(
            path,
            target=self.target,
            view=self.view,
            channels=self.channels,
            center=self.center,
            scale=self.scale,
            theta=self.theta,
        )
        return sha(path)

    @classmethod
    def load(cls, path: Path, digest: str) -> Fit:
        if sha(path) != digest:
            raise ValueError("Calibration changed since selection")
        with np.load(path, allow_pickle=False) as z:
            return cls(
                str(z["target"]),
                str(z["view"]),
                bool(z["channels"]),
                z["center"],
                z["scale"],
                z["theta"],
            )


def evaluate(d: Sample, control: Fit, trial: Fit) -> dict:
    if (
        control.channels
        or not trial.channels
        or control.target != trial.target
        or control.view != trial.view
    ):
        raise ValueError("Unmatched experiment")
    base, ok = control.predict(d)
    candidate, covered = trial.predict(d)
    if not np.array_equal(ok, covered):
        raise ValueError("Microwave support differs")
    report = {}
    for subset, mask in {"all": np.ones_like(ok), "covered": ok}.items():
        mask = mask & np.isfinite(d.response)
        if not mask.any():
            raise ValueError("No observations")
        val = d.response[mask]
        p = np.stack((d.reference, base, candidate), axis=-1)
        if not np.isfinite(p[mask]).all():
            raise ValueError("Missing predictions")
        residual = np.where(mask[..., None], p - d.response[..., None], 0.0)
        # Group both UTC launches together, including the verification after midnight.
        groups = records(d.times // 24, span=1, draws=3000)
        out = {
            "n": int(mask.sum()),
            "days": groups[1].shape[1],
            "mean": float(val.mean()),
            "forecast": p[mask].mean(0).tolist(),
        }
        for key, diff in (("mse", residual**2), ("mae", np.abs(residual))):
            point, reps = interval(diff.sum(1), mask.sum(1), groups)
            out[key] = {
                "reference": float(point[0]),
                "control": float(point[1]),
                "microwave": float(point[2]),
                "gain_control": [
                    float(point[1] - point[2]),
                    bounds(reps[:, 1] - reps[:, 2]),
                ],
                "gain_reference": [
                    float(point[0] - point[2]),
                    bounds(reps[:, 0] - reps[:, 2]),
                ],
            }
        report[subset] = out
    return report


def paired(d: Sample, name: str, view: str, penalty: float) -> tuple[Fit, Fit]:
    return (
        Fit.train(d, name, view, False, penalty),
        Fit.train(d, name, view, True, penalty),
    )


def development(root: Path, pilot: bool) -> None:
    first = read_year(root, 2023)
    second = read_year(root, 2024)
    if pilot:
        fit, dev = first, second
    else:
        fit = {k: Sample.combine([first[k], second[k]]) for k in TARGETS}
        dev = read_year(root, 2025)
    results = {}
    for name in TARGETS:
        info = {}
        for view in VIEWS:
            for reg in PENALTIES:
                control, trial = paired(fit[name], name, view, reg)
                info[f"{view}-{reg}"] = evaluate(dev[name], control, trial)
        results[name] = info
        LOG.info("%s across %d choices", name, len(info))
    out = root / ("pilot.json" if pilot else "dev.json")
    out.write_text(json.dumps(results, indent=1, allow_nan=False))


def freeze(root: Path, view: str, penalty: float) -> None:
    path = root / "locked.json"
    if path.exists() or not (root / "dev.json").exists():
        raise ValueError("Need development results and a new selection")
    first, second = read_year(root, 2023), read_year(root, 2024)
    spec = {
        "view": view,
        "penalty": penalty,
        "trained_through": 2024,
        "primary": "pop6",
        "utc": datetime.now(UTC).isoformat(),
        "dev": sha(root / "dev.json"),
        "fit": {},
    }
    for name in TARGETS:
        sample = Sample.combine([first[name], second[name]])
        control, trial = paired(sample, name, view, penalty)
        spec["fit"][name] = {
            k: m.save(root / f"{name}-{k}.npz")
            for k, m in (("control", control), ("trial", trial))
        }
    path.write_text(json.dumps(spec, allow_nan=False, indent=1) + "\n")
    LOG.info("Sealed %s", sha(path))


def confirm(root: Path, selection: str) -> None:
    path = root / "locked.json"
    if sha(path) != selection:
        raise ValueError("Selection changed")
    record = json.loads(path.read_bytes())
    if record["trained_through"] != 2024 or record["dev"] != sha(root / "dev.json"):
        raise ValueError("Unfrozen fit")
    out = root / "test.json"
    if out.exists():
        raise FileExistsError(out)
    test = read_year(root, 2026)
    results = {}
    for name in TARGETS:
        pair = [
            Fit.load(root / f"{name}-{k}.npz", record["fit"][name][k])
            for k in ("control", "trial")
        ]
        if any(f.target != name or f.view != record["view"] for f in pair):
            raise ValueError("Wrong sensor calibration")
        results[name] = evaluate(test[name], *pair)
    out.write_text(json.dumps(results, allow_nan=False, indent=1))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot", action="store_true")
    group.add_argument("--dev", action="store_true")
    group.add_argument("--freeze", choices=VIEWS)
    group.add_argument("--test")
    parser.add_argument("--penalty", type=float, choices=PENALTIES)
    a = parser.parse_args()
    if a.test:
        confirm(a.root, a.test)
    elif a.freeze:
        if a.penalty is None:
            parser.error("Choose a prespecified penalty")
        freeze(a.root, a.freeze, a.penalty)
    else:
        development(a.root, a.pilot)
