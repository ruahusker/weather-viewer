"""Compare two frozen FART forecasts on exactly the same station reports.

The compact files hold loss totals by issue time and lead, so two full
national replays never need to occupy memory at once. All stations from an
issue stay together during resampling to preserve spatial dependence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = (
    "temperature_mae_f",
    "dewpoint_mae_f",
    "wind_mae_mph",
    "gust_mae_mph",
    "pressure_mae_hpa",
    "sky_mae_pct",
    "visibility_mae_mi",
    "rain_brier",
    "rain_mae_in",
)
REFERENCE_METRICS = ("temperature_mae_f", "rain_brier", "rain_mae_in")


def save_losses(data: dict, output: Path, *, uscrn: bool = False) -> None:
    """Use all available reports and reject missing predictions at verified cells."""
    issues, leads, ids = (np.asarray(data[key]) for key in ("times", "leads", "ids"))
    if any(a.ndim != 1 or not len(a) or len(np.unique(a)) != len(a) for a in (issues, leads, ids)):
        raise ValueError("Missing or duplicate verification coordinates")
    shape = (len(issues), len(leads), len(ids))
    pred, obs = data["pred"], data["obs"]
    if pred.shape[:3] != shape or obs.shape[:3] != shape:
        raise ValueError("Station report array is inconsistent with coordinates")
    variables = REFERENCE_METRICS if uscrn else METRICS
    if uscrn and (pred.shape[3:] != (4,) or obs.shape[3:] != (2,)):
        raise ValueError("Unexpected reference network channels")
    totals = np.zeros((*shape[:2], len(variables)), np.float64)
    counts = np.zeros_like(totals, dtype=np.int64)
    reports = hashlib.sha256()
    for j in range(len(leads)):
        f, y = pred[:, j], obs[:, j]
        rain = y[..., 1 if uscrn else 8]
        wet = np.where(np.isfinite(rain), rain >= 0.01, np.nan)
        if uscrn:
            fields = [(f[..., 0], y[..., 0]), (f[..., 2], wet), (f[..., 2] * f[..., 3], rain)]
        else:
            fields = [
                (f[..., a], y[..., b]) for a, b in ((0, 0), (1, 1), (4, 4), (5, 5), (6, 6), (7, 9), (8, 10))
            ]
            fields.extend([(f[..., 10], wet), (f[..., 10] * f[..., 11], rain)])
        for k, (name, (forecast, observed)) in enumerate(zip(variables, fields, strict=True)):
            valid = np.isfinite(observed)
            if not np.isfinite(forecast[valid]).all():
                raise ValueError(f"Missing {name} prediction at an observed station")
            reports.update(np.packbits(valid).tobytes())
            reports.update(observed[valid].astype("<f8").tobytes())
            error = np.where(valid, forecast.astype(np.float64) - observed, 0.0)
            loss = np.square(error) if name.endswith("_brier") else np.abs(error)
            totals[:, j, k] = loss.sum(axis=1)
            counts[:, j, k] = valid.sum(axis=1)
    with output.open("wb") as stream:
        np.savez_compressed(
            stream,
            issues=issues,
            leads=leads,
            ids=ids,
            metrics=variables,
            reports=reports.hexdigest(),
            totals=totals,
            counts=counts,
            source=data.get("source", ""),
        )


def weekly_intervals(issues: np.ndarray, gain: np.ndarray, count: np.ndarray) -> dict[int, list[float]]:
    """Resample whole issue weeks, retaining all paired stations for each forecast."""
    if gain.ndim != 2 or gain.shape != count.shape or gain.shape[0] != len(issues):
        raise ValueError("Expected paired loss totals by issue time and variable")
    if not len(issues):
        return {}
    weeks, block = np.unique((issues - issues.min()) // (7 * 24), return_inverse=True)
    if len(weeks) < 12:
        return {}
    draw = np.random.default_rng(14079).integers(0, len(weeks), size=(1200, len(weeks)))
    weights = np.stack([np.bincount(row, minlength=len(weeks)) for row in draw]).astype(float)
    per_week = np.zeros((len(weeks), count.shape[1]), np.float64)
    change = np.zeros_like(per_week)
    np.add.at(per_week, block, count)
    np.add.at(change, block, gain)
    denom = weights @ per_week
    numer = weights @ change
    return {
        k: np.quantile(numer[:, k] / denom[:, k], [0.025, 0.975]).tolist()
        for k in range(count.shape[1])
        if np.count_nonzero(per_week[:, k]) >= 10 and denom[:, k].min() > 0
    }


def compare(reference: Path, candidate: Path) -> dict:
    """Positive change denotes lower error in the candidate. Never select weights here."""
    with (
        np.load(reference, allow_pickle=False) as a,
        np.load(candidate, allow_pickle=False) as b,
    ):
        for key in ("issues", "leads", "ids", "metrics", "reports", "counts"):
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Unpaired forecast comparison, different {key}")
        issues, leads, n = a["issues"], a["leads"], a["counts"]
        variables = tuple(a["metrics"].tolist())
        if variables not in (METRICS, REFERENCE_METRICS):
            raise ValueError("Scoring contract changed")
        if n.shape != (len(issues), len(leads), len(variables)) or (n < 0).any() or (n > len(a["ids"])).any():
            raise ValueError("Invalid number of paired station reports")
        prior, new = a["totals"], b["totals"]
        sources = [str(item["source"]) for item in (a, b)]
        digest = str(a["reports"])
    for loss in (prior, new):
        if loss.shape != n.shape or not np.isfinite(loss).all() or (loss < 0).any():
            raise ValueError("Invalid verification loss")
    weeks = np.unique((issues - issues.min()) // (7 * 24))

    def summarize(x: np.ndarray, y: np.ndarray, count: np.ndarray) -> dict:
        total = count.sum(axis=0)
        intervals = weekly_intervals(issues, x - y, count)
        scores = {}
        for k, key in enumerate(variables):
            if not total[k]:
                continue
            before, after = (
                float(x[:, k].sum() / total[k]),
                float(y[:, k].sum() / total[k]),
            )
            row = {
                "pairs": int(total[k]),
                "reference": before,
                "candidate": after,
                "error_reduction": before - after,
            }
            if k in intervals:
                row["interval95"] = intervals[k]
            scores[key] = row
        return scores

    return {
        "reference": reference.name,
        "candidate": candidate.name,
        "sources": sources,
        "reports_sha256": digest,
        "starts": len(issues),
        "first_hour": int(issues.min()),
        "last_hour": int(issues.max()),
        "weeks": len(weeks),
        "method": "Positive reduction means lower error. Approximate paired intervals use 1,200 weekly block resamples.",
        "all": summarize(prior.sum(1), new.sum(1), n.sum(1)),
        "leads": {str(h): summarize(prior[:, j], new[:, j], n[:, j]) for j, h in enumerate(leads)},
    }


def verified_change(report: dict, comparison: dict) -> dict:
    """Match the published surface verification to the candidate's paired loss totals."""
    from datetime import UTC, datetime

    def hour(key: str) -> int:
        return int(datetime.fromisoformat(report[key]).astimezone(UTC).timestamp() // 3600)

    if (
        report["starts"] != comparison["starts"]
        or hour("first") != comparison["first_hour"]
        or hour("last") != comparison["last_hour"]
        or json.loads(comparison["sources"][1]) != report["source"]
        or len(comparison["reports_sha256"]) != 64
    ):
        raise ValueError("Comparison and candidate verification do not match")
    for h, row in comparison["leads"].items():
        if h not in report["by_hour"]:
            raise ValueError("Different verification leads")
        for k, values in row.items():
            if k not in METRICS or not 0 < values["pairs"] <= report["starts"] * report["sites"]:
                raise ValueError("Unexpected variable or station count")
            reduction = values["reference"] - values["candidate"]
            if not np.isfinite(reduction) or abs(reduction - values["error_reduction"]) > 1e-9:
                raise ValueError("Invalid error comparison")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    args.destination.write_text(json.dumps(report, indent=2, allow_nan=False))
