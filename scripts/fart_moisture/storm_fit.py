"""Learn three smooth 20 dBZ adjustments from paired 2025 radar targets.

The marginal fit estimates coverage. The other two fits estimate the
probability of an appearance or of continued rain, using transitions as
training labels. The fit always sees the weather predicted at initialization.
There is no previous observation or radar-derived field in the predictors.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.fart_moisture import episode_pairs, storm_labels
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.rain_samples import timestamp

LOG = logging.getLogger(__name__)
MODES = ("point", "column", "motion")
NAMES = ("coverage", "start", "stay")
RIDGE = 0.0025
K = 4


def group(valid: np.ndarray) -> np.ndarray:
    """Alternate four-week groups. Exclude the two adjacent weeks when fitting."""
    if valid.min() < timestamp(2025) or valid.max() >= timestamp(2026):
        raise ValueError("Development is restricted to 2025")
    return ((valid - timestamp(2025)) // (28 * 24)) % K


def masks(valid: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    test = group(valid) == k
    weeks = (valid - timestamp(2025)) // 168
    used = np.unique(weeks[test])
    buffer = np.unique(np.concatenate([used + i for i in (-1, 0, 1)]))
    return ~np.isin(weeks, buffer), test


def logit(x: np.ndarray) -> np.ndarray:
    a = x.clip(0.00025, 0.99975)
    return np.log(a) - np.log1p(-a)


def design(x: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if (
        x.ndim != 2
        or x.shape[1] != len(storm_labels.COLUMNS)
        or not np.isfinite(x).all()
        or mode not in MODES
    ):
        raise ValueError("Unknown storm model")
    m = dict(zip(storm_labels.COLUMNS, x.T, strict=True))
    p = m["p20"]
    offset = logit(p)
    area = logit(m["p5"])
    head = logit(m["q20"])
    fields = [
        offset,
        area,
        logit(m["p35"]),
        head - offset,
        logit(m["anchor20"]) - offset,
        logit(m["near20"]) - offset,
        logit(m["near35"]),
        logit(m["pop"]),
        np.log1p(m["amount"] * 300),
        np.log1p(m["thunder"] * 20),
        m["lead"],
        m["temp"],
        m["spread"],
        p,
        np.maximum(offset + 1.75, 0.0),
        m["terrain"].clip(0, 2500),
    ]
    if mode in ("column", "motion"):
        fields.extend(
            [
                m["rh700"],
                m["omega"].clip(-0.5, 0.5),
                m["shear"],
                m["deficit"],
                m["saturation"],
                m["lower"],
                m["middle"],
                m["depth"],
                m["vapor"],
            ]
        )
    if mode == "motion":
        fields.extend(
            m[k]
            for k in (
                "tendency",
                "parcel",
                "import",
                "condense",
                "convergence",
                "slope",
                "speed",
                "upstream",
                "upwind_wet",
                "downstream",
                "gradient",
                "along",
                "mixing",
                "local",
                "region",
                "contrast",
            )
        )
    return np.stack(fields, axis=-1), offset


def targets(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if (
        counts.ndim != 2
        or counts.shape[1] != 4
        or not np.isfinite(counts).all()
        or counts.min() < 0
        or not np.all((counts.sum(1) >= 20) & (counts.sum(1) <= 25))
    ):
        raise ValueError("Incomplete radar support")
    dry, start, clear, stay = counts.T.astype(float)
    y = np.stack([start + stay, start, stay], axis=-1)
    n = np.stack([dry + start + clear + stay, dry + start, clear + stay], axis=-1)
    return y, n


@dataclass
class Transition:
    mode: str
    center: np.ndarray
    scale: np.ndarray
    factors: np.ndarray

    @classmethod
    def train(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        valid: np.ndarray,
        mode: str,
        seed: int = 8091,
    ) -> Transition:
        group(valid)
        if len(valid) != len(x) or len(y) != len(x) or len(np.unique(valid)) < 100:
            raise ValueError("Too few launch groups")
        rng = np.random.default_rng(seed)
        subset = rng.choice(len(x), min(240000, len(x)), replace=False)
        features, base = design(x[subset].astype("f"), mode)
        k, n = targets(y[subset])
        center = features.mean(0, dtype=float).astype("f")
        scale = features.std(0, dtype=float).clip(1e-6).astype("f")
        matrix = np.column_stack(
            [np.ones(len(subset)), ((features - center) / scale).clip(-5.0, 5.0)]
        )
        factors = np.zeros((matrix.shape[1], 3))
        for j in range(3):
            take = n[:, j] > 0
            a = matrix[take]
            events = k[take, j]
            total = n[take, j]
            # A fixed 2023/24 forecast supplies the offset. The corrections
            # away from it are regularized. The intercept can recenter the
            # onset and persistence probabilities separately.
            prior = base[take]
            if j == 2:
                prior = prior * 0.5
            coefficient = factors[:, j]
            coefficient[0] = (0.0, -1.0, 1.0)[j]
            penalty = np.eye(len(coefficient)) * RIDGE * total.sum()
            penalty[0, 0] = 0.001
            for _ in range(15):
                p = expit(prior + a @ coefficient)
                score = a.T @ (events - p * total) - penalty @ coefficient
                hessian = a.T @ (a * (total * p * (1.0 - p))[:, None]) + penalty
                diff = np.linalg.solve(hessian, score)
                coefficient += diff / max(1.0, np.max(abs(diff)))
                if abs(diff).max() < 1.0e-6:
                    break
            if not np.isfinite(coefficient).all():
                raise ValueError("Nonfinite correction")
        return cls(mode, center, scale, factors.astype("f"))

    def forecast(self, x: np.ndarray) -> np.ndarray:
        features, base = design(x.astype("f"), self.mode)
        if (
            self.factors.shape != (features.shape[1] + 1, 3)
            or self.center.shape != (features.shape[1],)
            or self.scale.shape != self.center.shape
            or np.any(self.scale <= 0)
        ):
            raise ValueError("Bad storm fit")
        residual = ((features - self.center) / self.scale).clip(
            -5.0, 5.0
        ) @ self.factors[1:] + self.factors[0]
        residual += base[:, None] * np.array([1.0, 1.0, 0.5], "f")
        p = expit(residual)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite probabilities")
        return p

    def data(self, prefix: str) -> dict:
        return {prefix + k: getattr(self, k) for k in ("center", "scale", "factors")}


def load(root: Path) -> dict:
    info = json.loads((root / "manifest.json").read_bytes())
    if (
        info["limit"] != 0
        or info["code"] != sha(Path(storm_labels.__file__))
        or info["forecast"] != episode_pairs.FORECAST
        or info["obs"] != episode_pairs.OBSERVED
        or tuple(info["columns"]) != storm_labels.COLUMNS
        or tuple(info["joint"]) != storm_labels.JOINT
    ):
        raise ValueError("Unrecognized joint targets")
    chunks = []
    for key, fingerprint in info["files"].items():
        file = root / key
        if sha(file) != fingerprint:
            raise ValueError("Modified observations")
        with np.load(file, allow_pickle=False) as z:
            chunks.append({k: z[k] for k in z})
    data = {k: np.concatenate([d[k] for d in chunks]) for k in chunks[0]}
    group(data["valid"])
    if (
        len(np.unique(data["pair"])) != 6576
        or len(np.unique(data["valid"])) < 100
        or set(data["lead"]) != {24, 36, 48, 60}
    ):
        raise ValueError("Missing development forecast")
    return data


def score(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    k, n = targets(y)
    if p.shape != n.shape or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Bad probabilities")
    return np.stack([n, k, p * n, p * p * n - 2.0 * p * k + k], axis=-1).sum(0)


def run(root: Path, out: Path) -> None:
    if out.exists():
        raise FileExistsError(out)
    t = time.monotonic()
    data = load(root)
    valid = data["valid"]
    x = data["x"]
    y = data["y"]
    LOG.info("Loaded %s samples in %.1f s", len(x), time.monotonic() - t)
    collected = {}
    methods = ["base", *MODES]
    summary = []
    for mode in methods:
        if mode == "base":
            pred = np.repeat(x[:, 0:1].astype("f"), 3, axis=1)
        else:
            pred = np.full((len(valid), 3), np.nan, "f")
            for j in range(K):
                train, test = masks(valid, j)
                f = Transition.train(x[train], y[train], valid[train], mode)
                pred[test] = f.forecast(x[test])
                collected.update(f.data(mode + str(j) + "_"))
            m = Transition.train(x, y, valid, mode)
            collected.update(m.data(mode + "_"))
        totals = np.stack(
            [
                score(pred[data["lead"] == h], y[data["lead"] == h])
                for h in (24, 36, 48, 60)
            ]
        )
        s = totals[1:].sum(0)
        summary.append(totals)
        LOG.info(
            "%s after %.1fs late Brier %s",
            mode,
            time.monotonic() - t,
            np.round(s[:, 3] / s[:, 0], 6),
        )
    archive(
        out,
        methods=methods,
        names=NAMES,
        leads=[24, 36, 48, 60],
        code=sha(Path(__file__)),
        manifest=sha(root / "manifest.json"),
        scores=np.stack(summary),
        **collected,
    )
    LOG.info("Saved %s", sha(out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.root, args.out)
