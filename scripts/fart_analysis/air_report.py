"""Compare frozen wind and vapor estimates against measured balloon profiles."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis import air_score, weights
from scripts.fart_analysis.background import P
from scripts.fart_analysis.calendar import digest, flights, freeze, issues

LOG = logging.getLogger(__name__)
GAIN = "e16dc219d87c945e4af8449d7faf6eb709c3f14ea3ae04434b6eaf10c04b3d79"
NAMES = ("r29", "independent", "geometry", "joint")
REPEATS = 8000


def calibration(root: Path) -> str:
    fit = weights.fit([air_score.Cases.read(root, y) for y in weights.FIT])
    path = root / "gain.npy"
    if not path.exists():
        np.save(path, fit)
    np.testing.assert_array_equal(fit, np.load(path))
    weights.Gain.read(path, GAIN)
    return digest(path)


def bootstrap(time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # A late verification can extend into the third following day.
    days, i = np.unique(time // 24, return_inverse=True)
    if np.any(np.diff(days) < 4):
        if not np.array_equal(time, issues(2026)):
            raise ValueError("Overlapping valid periods")
        # The fixed calendar crosses some short month boundaries. Merge
        # adjacent launch periods instead of dropping or splitting flights.
        block = np.cumsum(np.r_[False, np.diff(days) >= 4])
        i = block[i]
        valid = time[:, None] + flights(time)
        dates, ids = np.unique(valid.ravel(), return_inverse=True)
        owners = np.repeat(i, valid.shape[1])
        if len(set(zip(ids, owners, strict=True))) != len(dates):
            raise ValueError("One measured flight belongs to two blocks")
    n = int(i.max()) + 1
    rng = np.random.default_rng(91283)
    return i, rng.multinomial(n, np.full(n, 1 / n), size=REPEATS)


def compare(data: np.ndarray, mask: np.ndarray, groups: tuple, kind: str) -> dict:
    if data.ndim != 5 or data.shape[-1] != len(NAMES):
        raise ValueError("Expected issue, lead, site, air level, model")
    common = np.isfinite(data)
    if not np.array_equal(common.any(-1), common.all(-1)):
        raise ValueError("Treatment changed the population")
    take = common.all(-1) & mask
    if not take.any():
        raise ValueError("Empty verification slice")
    index, matrix = groups
    n = matrix.shape[1]
    raw = np.where(take[..., None], data, 0).sum((1, 2, 3), dtype="d")
    count = np.bincount(index, weights=take.sum((1, 2, 3)), minlength=n)
    total = np.zeros((n, len(NAMES)))
    np.add.at(total, index, raw)

    def f(x: np.ndarray) -> np.ndarray:
        return np.sqrt(x) if kind == "wind" else x

    score = f(total.sum(0) / count.sum())
    den = matrix @ count
    samples = f((matrix @ total)[den > 0] / den[den > 0, None])
    pairs = {}
    for a, b in ((3, 0), (3, 1), (3, 2), (1, 0)):
        pairs[f"{NAMES[a]}_vs_{NAMES[b]}"] = {
            "delta": float(score[a] - score[b]),
            "interval": np.quantile(
                samples[:, a] - samples[:, b], [0.025, 0.975]
            ).tolist(),
            "better_periods": int(np.sum(total[:, a] < total[:, b])),
        }
    return {
        "n": int(count.sum()),
        "periods": int((count > 0).sum()),
        "score": dict(zip(NAMES, score.tolist(), strict=True)),
        **pairs,
    }


def score(c: air_score.Cases, gain: weights.Gain) -> dict:
    forecasts = {"r29": c.control}
    for name in NAMES[1:]:
        forecasts[name] = gain.predict(c, name)
    measured = c.observed
    groups = bootstrap(c.time)
    result = {}
    level = P[None, None, None, :]
    leads = c.h[:, :, None, None]
    earlier = (leads <= 10) & (level >= 500)
    later = (leads > 10) & (level >= 500)
    lon = c.z[:, 0, None]
    sections = {
        "early": earlier,
        "late": later,
        "late_west": later & (lon < -105),
        "late_central": later & (lon >= -105) & (lon < -90),
        "late_east": later & (lon >= -90),
        "late_moist": later & (measured[..., 0] >= 80),
        "late_dry": later & (measured[..., 0] < 50),
    }
    sections.update({f"late_{int(p)}": (leads > 10) & (level == p) for p in P})
    sections.update(
        {f"f{int(h):02d}": (leads == h) & (level >= 500) for h in np.unique(c.h)}
    )
    errors = [air_score.metrics(measured, forecasts[k]) for k in NAMES]
    for name in errors[0]:
        data = np.stack([v[name] for v in errors], axis=-1)
        result[name] = {
            part: compare(data, idx, groups, name) for part, idx in sections.items()
        }
    return result


def check(report: dict) -> dict:
    limits = {"humidity": 0.1, "wind": 0.05}
    lost = []
    confident = []
    for variable, max_loss in limits.items():
        for when in ("early", "late"):
            test = report[variable][when]["joint_vs_r29"]
            if test["delta"] > max_loss:
                lost.append([variable, when])
            if when == "late" and test["interval"][1] < 0.0:
                confident.append(variable)
    return {"pass": bool(confident) and not lost, "lost": lost, "improved": confident}


def run(root: Path, year: int, expected: str | None = None) -> dict:
    gain = weights.Gain.read(root / "gain.npy", GAIN)
    records = air_score.Cases.read(root, year, expected)
    metrics = score(records, gain)
    return {
        "year": year,
        "source": digest(root / "hourly" / f"inventory-{year}.json"),
        "coefficient": GAIN,
        "draws": REPEATS,
        "metrics": metrics,
        "decision": check(metrics),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, default=2025, choices=(2025, 2026))
    p.add_argument("--receipt")
    p.add_argument("--verify-fit", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.verify_fit:
        LOG.info("Reproduced %s", calibration(a.root))
    result = run(a.root, a.year, a.receipt)
    LOG.info("Matched reports %s", freeze(a.root / f"results-{a.year}.json", result))
