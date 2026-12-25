"""Calibrate wind departures by pressure and lead on the development year.

One preselected radar per launch site. Only direct mandatory wind reports
from good flights can verify a correction. Compare the exact same forecast
and observation pairs with and without the velocity adjustment.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .archive import catalog
from .doppler import LAST, LEVELS, Response, anomalies, influence
from .doppler_data import destination, sample
from .doppler_fit import fit
from .interpolation import matrix, xy
from .observations import hour, instant
from .records import coordinates
from .release import digest
from .training import parse_date, site_signature

LOG = logging.getLogger(__name__)
BANDS = ((1, 2, 0.7), (3, 4, 0.5), (6, 6, 0.25))


def norm(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=-1)


@dataclass
class Trials:
    start: np.ndarray
    lead: np.ndarray
    km: np.ndarray
    truth: np.ndarray
    original: np.ndarray
    change: np.ndarray
    sources: dict
    count: int

    @property
    def usable(self) -> np.ndarray:
        return np.isfinite(self.change + self.truth + self.original).all(-1)

    @classmethod
    def load(cls, path: Path, year: int) -> Trials:
        with np.load(path, allow_pickle=False) as db:
            sources = json.loads(str(db["metadata"]))
            dates = sample(year)
            if sources.pop("year") != year or sources["inventory"] != site_signature():
                raise ValueError("Different Doppler experiment")
            if (
                not np.array_equal(db["start"], [hour(t) for _, t, _ in dates])
                or not np.array_equal(db["sensor"], [s for s, _, _ in dates])
                or not np.array_equal(db["leads"], [h for _, _, h in dates])
            ):
                raise ValueError("Mismatched verification cases")
            which = []
            positions = []
            values = []
            for i, (r, t, _) in enumerate(dates):
                archive = destination(r, t)
                if not archive.exists():
                    continue
                with np.load(archive, allow_pickle=False) as f:
                    m = json.loads(str(f["metadata"]))
                    begin, end = (datetime.fromisoformat(m[k]) for k in ("start", "end"))
                    if not (
                        450 <= (t - begin).total_seconds() <= 1200
                        and begin < end <= t
                        and m["key"].split("/")[3] == r
                    ):
                        raise ValueError("Mismatched radar or volume timing")
                    values.append(fit(f["rings"]))
                    positions.append([m["lon"], m["lat"], m["z"]])
                    which.append(i)
            if len(values) < len(dates) * 0.75:
                raise ValueError("Insufficient archive coverage")
            index = np.asarray(which)
            locations = np.array(positions)
            pm = matrix(coordinates(catalog()["balloons"]), locations, k=13, softness=1.15)
            prior = np.einsum("ij,ijkm->ikm", pm.toarray(), db["anchors"][index, 0])
            shifted, ok = anomalies(locations[:, 2], np.asarray(values), prior)
            distance = norm(xy(locations) - xy(db["locations"][index]))
            effect = np.where(ok[:, :, None], shifted * influence(distance)[:, None, None], np.nan)
            return cls(
                db["start"][index],
                db["leads"][index],
                distance,
                db["truth"][index],
                db["forecast"][index, :, :2],
                effect,
                sources,
                len(dates),
            )


def choose(t: Trials, j: int, lo: int, hi: int, maximum: float) -> float:
    """Require reductions across seasons, vector magnitude, and squared error."""
    ok = t.usable[:, j] & (t.lead >= lo) & (t.lead <= hi)
    if np.count_nonzero(ok) < 50:
        return 0.0
    before = t.original[ok, j]
    actual = t.truth[ok, j]
    base = norm(before - actual)
    base_speed = np.abs(norm(before) - norm(actual))
    group = ((t.start[ok] - parse_date("2025-01-01")) // (24 * 91)).clip(0, 3)
    selected = 0.0
    loss = 1.0
    for k in range(1, round(maximum * 20) + 1):
        gain = k / 20
        after = before + gain * t.change[ok, j]
        error = norm(after - actual)
        mae = error.mean() / max(base.mean(), 0.1)
        mse = np.mean(error**2) / max(np.mean(base**2), 0.1)
        speed = np.mean(abs(norm(after) - norm(actual))) / max(base_speed.mean(), 0.1)
        if mae > 0.985 or mse > 0.99 or speed > 1.01:
            continue
        wins = sum((group == m).sum() >= 6 and np.mean((error - base)[group == m]) < 0 for m in range(4))
        if wins < 3:
            continue
        # Protect each observed lead, especially the longer lead in a bin.
        if any(
            (t.lead[ok] == lead).sum() < 15 or np.mean((error - base)[t.lead[ok] == lead]) > 0
            for lead in (lo, hi)
        ):
            continue
        objective = 0.6 * mae + 0.2 * np.sqrt(mse) + 0.2 * speed + 0.025 * gain**2
        if objective < loss:
            selected = gain
            loss = objective
    return selected


def calibrate(t: Trials) -> np.ndarray:
    gain = np.zeros((LAST + 1, len(LEVELS)), np.float32)
    for j in range(len(LEVELS)):
        previous = 0.7
        for lo, hi, limit in BANDS:
            selected = choose(t, j, lo, hi, min(previous, limit))
            gain[lo : hi + 1, j] = selected
            previous = selected
    gain[0] = gain[1]
    gain[5] = (gain[4] + gain[6]) * 0.5
    return gain


def paired(start: np.ndarray, baseline: np.ndarray, actual: np.ndarray, proposed: np.ndarray) -> dict:
    n = len(start)
    if n < 2:
        return {"n": n}
    d0 = norm(baseline - actual)
    d = norm(proposed - actual)
    weeks, idx = np.unique(start // 168, return_inverse=True)
    sums = np.bincount(idx, weights=d0 - d)
    counts = np.bincount(idx)
    draw = np.random.default_rng(42013).integers(0, len(weeks), size=(1000, len(weeks)))
    delta = sums[draw].sum(1) / counts[draw].sum(1)
    return {
        "n": n,
        "weeks": len(weeks),
        "base": round(float(np.mean(d0)), 5),
        "adjusted": round(float(np.mean(d)), 5),
        "base_rmse": round(float(np.sqrt(np.mean(d0**2))), 5),
        "adjusted_rmse": round(float(np.sqrt(np.mean(d**2))), 5),
        "speed_base": round(float(np.mean(abs(norm(baseline) - norm(actual)))), 5),
        "speed_adjusted": round(float(np.mean(abs(norm(proposed) - norm(actual)))), 5),
        "savings95": np.quantile(delta, [0.025, 0.975]).round(4).tolist(),
    }


def score(t: Trials, gain: np.ndarray) -> dict:
    result = {}
    used = t.usable & (gain[t.lead] > 0)
    revised = t.original + np.where(used[:, :, None], t.change * gain[t.lead, :, None], 0.0)
    all_good = np.isfinite(t.original + t.truth).all(2)
    selected = np.where(used)

    def stats(index: tuple) -> dict:
        return paired(t.start[index[0]], t.original[index], t.truth[index], revised[index])

    for lo, hi, _ in BANDS:
        group = {}
        for j, level in enumerate(LEVELS):
            if gain[lo, j] <= 0:
                continue
            valid = (t.lead >= lo) & (t.lead <= hi)
            ok = valid & t.usable[:, j]
            idx = np.flatnonzero(ok)
            group[str(level)] = {
                **stats((idx, j)),
                "pairs": int((valid & all_good[:, j]).sum()),
                "gain": round(float(gain[lo, j]), 3),
            }
        if group:
            result[f"{lo}-{hi}"] = group
    return {
        "sources": t.sources,
        "first": instant(int(t.start.min())).isoformat(),
        "last": instant(int(t.start.max())).isoformat(),
        "attempted": t.count,
        "volumes": len(t.start),
        "bands": result,
        "applied": stats(selected),
        "pooled": stats(np.where(all_good)),
        "by_hour": {str(h): stats(np.where(used & (t.lead[:, None] == h))) for h in np.unique(t.lead)},
        "distance": {
            str(k): stats(np.where(used & condition[:, None]))
            for k, condition in [("near", t.km < 15), ("far", t.km >= 15)]
        },
    }


def run(cases: Path, model_path: Path, test: Path | None) -> None:
    t = Trials.load(cases, 2026 if test else 2025)
    if test:
        model = Response.load(model_path)
        if model.info["sources"] != t.sources or model.info["year"] != 2025:
            raise ValueError("Incorrect wind adjustment")
        report = score(t, model.gain)
        report.update(year=2026, model=digest(model_path))
        out = test
    else:
        gain = calibrate(t)
        report = score(t, gain)
        report.update(year=2025)
        model = Response(gain, report)
        model.save(model_path)
        out = model_path.with_suffix(".json")
    LOG.info("Weights %s", model.gain.tolist())
    LOG.info("Paired Doppler scores %s", report["applied"])
    out.write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("--test", type=Path)
    args = ap.parse_args()
    run(args.cases, args.model, args.test)
