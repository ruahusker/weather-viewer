"""How much weight should a forecast give to single-step or rolling physics?

Fit on 2023–24 balloon matches. Test on 2025 only. Learn a bounded share by
pressure, lead and predicted humidity, separately for T, RH and horizontal
wind. Use the same weight for both wind components to preserve direction.
No 2026 verification data can be opened here.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pipeline.plains.records import upper_history
from scripts.fart_analysis import air_report, air_score
from scripts.fart_analysis import background as bg
from scripts.fart_analysis import feedback_run as runs
from scripts.fart_analysis.calendar import digest, freeze, issues

LOG = logging.getLogger(__name__)
TRAIN = (2023, 2024)
GROUPS = ((1, 12), (13, 35), (36, 60))
DAMPING = np.array([0.18, 2.0, 0.35, 0.35])
METRICS = {"temp": slice(0, 1), "rh": slice(1, 2), "wind": slice(2, 4)}
MODES = ("reset", "rolling")


@dataclass
class Sample:
    year: int
    time: np.ndarray
    leads: np.ndarray
    target: np.ndarray
    ref: np.ndarray
    updates: np.ndarray
    budget: np.ndarray


def read(root: Path, km: int, year: int) -> Sample:
    folder = runs.folder(root, year, km)
    plan = folder / "method.json"
    if year not in (*TRAIN, 2025):
        raise ValueError("Development and training only")
    info = json.loads(plan.read_bytes())
    rec = json.loads((folder / "receipt.json").read_bytes())
    if (
        rec["method"] != digest(plan)
        or info["code"] != digest(Path(runs.__file__))
        or info["year"] != year
        or info["km"] != km
        or info["hours"] != issues(year).tolist()
    ):
        raise ValueError("Unknown run")
    c = air_score.Cases.read(root, year)
    samples = []
    values = []
    stats = []
    for i, t in enumerate(c.time):
        path = folder / f"{t}.npz"
        if digest(path) != rec["files"][str(t)]:
            raise ValueError("Different forecast")
        with np.load(path, allow_pickle=False) as f:
            if (
                str(f["identity"]) != rec["method"]
                or int(f["t"]) != t
                or not np.array_equal(c.h[i], f["h"])
                or str(f["source"]) != digest(bg.path(root, t))
            ):
                raise ValueError("Issue time or source mismatch")
            values.append(f["values"])
            stats.append(f["pressure"])
        w = bg.Weather.load(root, t, True)
        samples.append(w.ref_air[1:, ..., 0])
    first = int(c.time[0])
    history = upper_history(first, int(c.time.max() + 60))
    observed = history[(c.time[:, None] + c.h) // 12 - first // 12][
        :, :, bg.Mesh.build().ids, : bg.NLEVEL, :
    ][..., 0]
    target = np.concatenate([observed[..., None], c.observed], -1)
    ref = np.concatenate([np.stack(samples)[..., None], c.control], -1)
    target = np.where(c.active[..., None], target, np.nan)
    return Sample(
        year,
        c.time,
        c.h,
        target,
        ref,
        np.stack(values).reshape(*ref.shape[:-1], 2, 4),
        np.stack(stats),
    )


def band(h: np.ndarray) -> np.ndarray:
    return (h >= 13).astype(int) + (h >= 36).astype(int)


def fit(cases: list[Sample]) -> np.ndarray:
    if tuple(a.year for a in cases) != TRAIN:
        raise ValueError("Wrong period for gain estimates")
    total = np.zeros((len(GROUPS), 6, 2, 2, 4, 2))
    for a in cases:
        b = band(a.leads)
        # Moisture class is the original forecast, never measured weather.
        wet = a.ref[..., 1] >= 65.0
        residual = a.target - a.ref
        for i in range(len(GROUPS)):
            for m in range(2):
                mask = ((b == i)[..., None, None] & (wet == m))[
                    ..., None, None
                ] & np.isfinite(residual[..., None, :])
                x = a.updates
                y = residual[..., None, :]
                total[i, :, m, ..., 0] += np.where(mask, x * y, 0.0).sum(
                    axis=(0, 1, 2), dtype="d"
                )
                total[i, :, m, ..., 1] += np.where(mask, x * x + DAMPING**2, 0.0).sum(
                    axis=(0, 1, 2), dtype="d"
                )
    total[..., 2:, :] = total[..., 2:, :].sum(axis=-2, keepdims=True)
    return np.clip(total[..., 0] / np.maximum(1e-9, total[..., 1]), 0.0, 1.0).astype(
        "f"
    )


def gains(table: np.ndarray, h: np.ndarray, rh: np.ndarray) -> np.ndarray:
    if table.shape != (3, 6, 2, 2, 4) or rh.shape[-1] != 6:
        raise ValueError("Check level count")
    return table[band(h), np.arange(6), (rh >= 65.0).astype(int)]


def stack(c: Sample, weight: np.ndarray) -> np.ndarray:
    beta = gains(weight, c.leads[..., None, None], c.ref[..., 1])
    x = np.concatenate(
        [np.zeros_like(c.updates[..., :1, :]), c.updates, beta * c.updates], -2
    )
    maps = x + c.ref[..., None, :]
    maps[..., 1] = maps[..., 1].clip(0.0, 100.0)
    return maps


def score(c: Sample, weight: np.ndarray) -> dict:
    if c.year != 2025:
        raise ValueError("Expected later dates")
    x = stack(c, weight)
    errors = x - c.target[..., None, :]
    group, draw = air_report.bootstrap(c.time)
    results = {}
    for name, cols in METRICS.items():
        values = errors[..., cols]
        raw = (values**2).sum(-1) if name == "wind" else abs(values).sum(-1)
        available = np.isfinite(raw).all(-1)
        if not np.array_equal(available, np.isfinite(raw).any(-1)):
            raise ValueError("Unequal observations")
        for k, (first, last) in enumerate(GROUPS):
            mask = (band(c.leads) == k)[..., None, None] & available & (bg.P >= 500)
            num = np.zeros((draw.shape[1], len(MODES) * 2 + 1))
            np.add.at(
                num,
                group,
                np.where(mask[..., None], raw, 0.0).sum((1, 2, 3), dtype="d"),
            )
            den = np.bincount(group, weights=mask.sum((1, 2, 3)), minlength=len(num))

            def reduce(n: np.ndarray, d: np.ndarray, key: str = name) -> np.ndarray:
                y = n / d[..., None]
                return y**0.5 if key == "wind" else y

            a = reduce(num.sum(0), den.sum())
            r = reduce(draw @ num, draw @ den)
            names = ("r29", "reset", "rolling", "mix_reset", "mix_rolling")
            results[f"{name}-{first}-{last}"] = {
                "scores": dict(zip(names, a.tolist(), strict=True)),
                "count": int(den.sum()),
                "changes": {
                    f"{names[i]}_vs_{names[j]}": [
                        float(a[i] - a[j]),
                        *np.quantile(r[:, i] - r[:, j], [0.025, 0.975]).tolist(),
                    ]
                    for i, j in [(1, 0), (2, 0), (2, 1), (3, 0), (4, 0), (4, 3)]
                },
            }
    return results


def run(root: Path, km: int, fitkm: int) -> None:
    folder = root / "rolling" / "tests"
    folder.mkdir(parents=True, exist_ok=True)
    beta = fit([read(root, fitkm, y) for y in TRAIN])
    sig = freeze(
        folder / f"blend-{fitkm}.json",
        {
            "train": [
                digest(runs.folder(root, y, fitkm) / "receipt.json") for y in TRAIN
            ],
            "km": fitkm,
            "weights": beta.tolist(),
            "code": digest(Path(__file__)),
        },
    )
    test = read(root, km, 2025)
    result = score(test, beta)
    for name, r in result.items():
        LOG.info("%s %d %s", name, r["count"], np.round(list(r["scores"].values()), 5))
    out = {
        "weights": sig,
        "test": digest(runs.folder(root, 2025, km) / "receipt.json"),
        "scores": result,
        "max_residual": float(test.budget[..., 0].max()),
        "max_dp": float(test.budget[..., 3].max()),
        "condensation": test.budget[..., 1].mean((0, 1)).tolist(),
    }
    LOG.info("Verification %s", freeze(folder / f"scores-{fitkm}-{km}.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--km", type=int, choices=(15, 60), default=60)
    p.add_argument("--fit", type=int, choices=(15, 60), default=60)
    a = p.parse_args()
    run(a.root, a.km, a.fit)
