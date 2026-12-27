"""Audit the viewer-sized 24-hour probability after enforcing nesting.

These are secondary checks on the two previously scored gauge cohorts.
The original decision, coefficients and individual predictions are pinned.
No new fit is made here. Forecast first, then recompute scores.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import wet_day
from scripts.fart_moisture import (
    rain_amount,
    rain_dist_dev,
    rain_distribution,
    rain_evidence,
    rain_lock,
    rain_nested,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.rain_calendar import LEADS
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
ORIGINAL = {
    "cooperative": "80c3b12fc22018ebb58142a778b31cbe45737a21e3e36f68c043ba0565826c83",
    "daily": "3344c5b3db96f1bee5e8d89a6af2cd210b59c4a92d8862735ff7c9ac9b7083a1",
}
METHODS = ("fixed", "frozen", "six", "heavy", "map")
SIZES = {"cooperative": 328617, "daily": 402063}


def predict(root: Path, source: str, year: int, limit: int = 0) -> dict:
    if (
        year not in (2025, 2026)
        or source not in ORIGINAL
        or limit < 0
        or (limit and year != 2025)
    ):
        raise ValueError("Unknown wet-day study")
    base = root / f"{source}-{year}"
    origin = base / "selection.json"
    plan = json.loads(origin.read_bytes())
    digest = sha(origin)
    nested = sha(Path(rain_nested.__file__))
    curve = rain_lock.check(root, wet_day.DECISION)
    model = wet_day.Probability.load(rain_lock.DECISION)
    cases = []
    files = {}
    worst = [0.0, 0.0, 0.0]
    for i, row in enumerate(
        rain_dist_dev.daily(root, year, source, rain_amount.ALTERNATIVES["mean"])
    ):
        if limit and i >= 3 * limit:
            break
        valid = int(row["valid"][0])
        lead = LEADS[i % 3]
        k = i % 3
        target = f"{valid}.npz"
        if k == 0:
            weather = base / "weather" / target
            bound = base / "nesting" / target
            files[target] = sha(bound)
            with np.load(weather, allow_pickle=False) as z:
                original = z["forecast"]
            with np.load(bound, allow_pickle=False) as z:
                if (
                    int(z["valid"]) != valid
                    or str(z["source"]) != sha(weather)
                    or str(z["selection"]) != digest
                    or str(z["code"]) != nested
                    or tuple(z["columns"]) != rain_nested.COLUMNS
                ):
                    raise ValueError("Changed six-hour forecasts")
                bounds = z["values"]
        six, heavy, peak0 = bounds[k].T
        p, t, f, _, _, tq, fq, _, _, u, _, _ = np.moveaxis(original[k], -1, 0)
        # Compute every hourly contribution again through the deployable method.
        amount = np.stack(
            [
                wet_day.water(lead - 23 + j, *(a[:, j] for a in (p, t, f, tq, fq, u)))
                for j in range(24)
            ],
            axis=1,
        )
        inputs = rain_distribution.gather(p, amount, lead)
        total, peak, depth, _, _ = inputs.T
        raw = model.raw(lead, total, peak, depth)
        frozen = curve.predict(row["stats"])[0][:, 0]
        fixed = rain_distribution.controls(row["stats"], row["independent"])["fixed"]
        checked = model.forecast(lead, total, peak, depth, six, heavy)
        percent = np.maximum(100 * checked, 100 * np.maximum(six, heavy))
        packed = np.rint(percent * 100) / 10000.0
        # No nesting violation before or after the viewer's 0.01 percent rounding.
        for other in (peak, six, heavy):
            if np.any(checked + 1e-7 < other) or np.any(
                packed < np.rint((other * 100) * 100) / 10000.0
            ):
                raise ValueError("Combined probability is inconsistent")
        errors = [
            abs(inputs - row["stats"]).max(),
            abs(raw - frozen).max(),
            abs(peak - peak0).max(),
        ]
        worst = [float(max(a, b)) for a, b in zip(errors, worst, strict=True)]
        if any(v > bound for v, bound in zip(worst, (2e-5, 1e-6, 3e-5), strict=True)):
            raise ValueError(f"Port discrepancy {worst}")
        cases.append(
            {
                "valid": row["valid"],
                "rows": row["rows"],
                "lead": np.full(len(p), lead),
                "prob": np.column_stack([fixed, frozen, six, heavy, packed]),
            }
        )
        if (i + 1) % 300 == 0:
            LOG.info("Reconstructed %d dates", len(files))
    if len(files) != (limit or len(plan["days"])):
        raise ValueError("Unexpected dates")
    data = {k: np.concatenate([r[k] for r in cases]) for k in cases[0]}
    proof = {
        "calendar": digest,
        "files": files,
        "worst": worst,
        "methods": METHODS,
        "code": sha(Path(__file__)),
        "wet_day": sha(Path(wet_day.__file__)),
        "nest": nested,
        "fit": wet_day.DECISION,
        "year": year,
        "source": source,
    }
    if year == 2026:
        previous = base / "predictions.npz"
        if sha(previous) != ORIGINAL[source]:
            raise ValueError("Prior probability receipt changed")
        with np.load(previous, allow_pickle=False) as z:
            for k in ("valid", "rows"):
                np.testing.assert_array_equal(data[k], z[k])
            np.testing.assert_array_equal(data["lead"], z["stats"][:, -1])
            for n, name in enumerate(("fixed", "simple")):
                j = list(z["methods"]).index(name)
                np.testing.assert_array_equal(data["prob"][:, n], z["outputs"][j, :, 0])
        proof["forecasts"] = ORIGINAL[source]
    return {"info": json.dumps(proof, sort_keys=True, allow_nan=False), **data}


def evaluate(root: Path, data: dict) -> dict:
    proof = json.loads(str(data["info"]))
    year = proof["year"]
    source = proof["source"]
    y = rain_dist_dev.reports(root, year, source, data)
    valid = np.isfinite(y)
    if year == 2026 and int(valid.sum()) != SIZES[source]:
        raise ValueError("Changed verification sample")
    obs = (y >= 0.009999).astype(float)
    p = data["prob"]
    if (
        p.shape != (len(y), len(METHODS))
        or not np.isfinite(p).all()
        or p.min() < 0
        or p.max() > 1
    ):
        raise ValueError("Missing probability")
    result = {
        "source": source,
        "year": year,
        "worst": proof["worst"],
        "count": int(valid.sum()),
    }
    for lead in (*LEADS, 0):
        use = valid & ((data["lead"] == lead) | (lead == 0))
        f = p[use]
        event = obs[use]
        week = (data["valid"][use] - timestamp(year)) // 168
        score = (f - event[:, None]) ** 2

        def weekly(v: np.ndarray | None = None, week: np.ndarray = week) -> np.ndarray:
            return np.bincount(week, weights=v, minlength=53)

        stats = {}
        for k in (0, 1, 4):
            name = METHODS[k]
            wet = f[:, k] >= 0.5
            bins = np.minimum((f[:, k] * 10).astype(int), 9)
            stats[name] = {
                "brier": float(score[:, k].mean()),
                "mean": float(f[:, k].mean()),
                "observed": float(event.mean()),
                "false": float(wet[y[use] < 1e-5].mean()),
                "detected": float(wet[event > 0].mean()),
                "bins": [
                    [
                        int(np.count_nonzero(bins == j)),
                        float(f[bins == j, k].sum(dtype=float)),
                        int(event[bins == j].sum()),
                    ]
                    for j in range(10)
                ],
            }
            if k != 4 and len(np.unique(week)) >= 40:
                stats[name]["comparison"] = rain_evidence.comparison(
                    weekly(score[:, k]), weekly(score[:, 4]), weekly()
                )
        stats["size"] = len(f)
        stats["adjusted"] = int((np.maximum(f[:, 2], f[:, 3]) > f[:, 1] + 1e-6).sum())
        stats["mean_change"] = float((f[:, 4] - f[:, 1]).mean())
        stats["max_change"] = float((f[:, 4] - f[:, 1]).max())
        result[f"F{lead:02d}" if lead else "all"] = stats
    return result


def run(folder: Path, source: str, year: int, limit: int, output: Path) -> None:
    if output.exists() or output.with_suffix(".json").exists():
        raise ValueError("Fresh output required")
    result = predict(folder, source, year, limit)
    archive(output, **result)
    digest = sha(output)
    with np.load(output, allow_pickle=False) as z:
        for k, v in result.items():
            np.testing.assert_array_equal(z[k], v)
        summary = evaluate(folder, z)
    summary["receipt"] = digest
    write(output.with_suffix(".json"), summary)
    LOG.info("Saved %s %s", output, digest)
    for label in ("F24", "F42", "F60", "all"):
        s = summary[label]
        LOG.info(
            "%s n=%d Brier fixed, fit, nested %.6f %.6f %.6f changed=%d",
            label,
            s["size"],
            s["fixed"]["brier"],
            s["frozen"]["brier"],
            s["map"]["brier"],
            s["adjusted"],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", choices=tuple(ORIGINAL))
    p.add_argument("year", type=int, choices=(2025, 2026))
    p.add_argument("output", type=Path)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    run(args.root, args.source, args.year, args.limit, args.output)
