"""Direct 24-hour gauge training with temporal gaps and a withheld year."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np

from scripts.fart_moisture import rain_amount, rain_calendar, rain_daily
from scripts.fart_moisture import rain_distribution as dist
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.rain_samples import timestamp

LOG = logging.getLogger(__name__)
MODES = ("simple", "duration")


def daily(root: Path, year: int, source: str, choice: rain_amount.Choice):
    """Independent of labels. Iterate through every selected gauge, even dry and missing."""
    folder = root / f"{source}-{year}"
    plan = folder / "selection.json"
    fingerprint = sha(plan)
    meta = json.loads(plan.read_bytes())
    if (
        year not in (2025, 2026)
        or meta["year"] != year
        or meta["source"] != source
        or tuple(meta["end_leads"]) != rain_calendar.LEADS
    ):
        raise ValueError("Unrecognized gauge plan")
    for day in meta["days"]:
        moment = day["valid"]
        file = folder / "weather" / f"{moment}.npz"
        ids = day["indices"]
        with np.load(file, allow_pickle=False) as z:
            if (
                str(z["sha256"]) != fingerprint
                or int(z["valid"]) != moment
                or tuple(z["columns"]) != rain_daily.COLUMNS
                or tuple(z["leads"]) != rain_calendar.LEADS
            ):
                raise ValueError("Unrecognized forecast")
            data = z["forecast"]
        if (
            data.shape != (3, len(ids), 24, len(rain_daily.COLUMNS))
            or not np.isfinite(data).all()
        ):
            raise ValueError("Missing weather")
        for lead, block in zip(rain_calendar.LEADS, data, strict=True):
            p, t, f, w, _, tq, fq, _, e, u, _, _ = np.moveaxis(block, -1, 0)
            amount, tenth, half = choice.predict(
                np.arange(lead - 23, lead + 1), p, t, f, w, tq, fq, e, u
            )
            lo, hi = rain_amount.bounds(p, tenth, half)
            if np.any((amount < lo - 1.0e-6) | (amount > hi + 1.0e-6)):
                raise ValueError("Invalid expected amount")
            yield {
                "valid": np.full(len(ids), moment),
                "rows": np.asarray(ids),
                "stats": dist.gather(p, amount, lead),
                "independent": 1.0 - (1.0 - p).prod(-1),
                "old": w.sum(-1),
            }


def summarize(root: Path, year: int, source: str, choice: rain_amount.Choice) -> dict:
    rows = list(daily(root, year, source, choice))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}


def reports(root: Path, year: int, source: str, rows: dict) -> np.ndarray:
    p = rain_calendar.path(root, year, source)
    plan = json.loads((root / f"{source}-{year}" / "selection.json").read_bytes())
    raw = np.load(p, mmap_mode="r", allow_pickle=False)
    if (
        plan["sha256"] != sha(p)
        or raw.dtype != rain_calendar.FIELDS
        or not np.array_equal(raw["valid"][rows["rows"]], rows["valid"])
    ):
        raise ValueError("Wrong gauge reports")
    return raw["water"][rows["rows"]]


def predictions(rows: dict, models: dict[str, dist.Calibration]) -> dict:
    summary = rows["stats"]
    controls = dist.controls(summary, rows["independent"])
    mu = summary[:, 2]
    result = {name: np.stack([p, mu], axis=-1) for name, p in controls.items()}
    result["r28a"] = np.stack([rows["old"] >= 0.0095, rows["old"]], axis=-1)
    for name, m in models.items():
        p, b = m.predict(summary)
        result[name] = np.stack([p[:, 0], b], axis=-1)
    return result


def block_scores(rows: dict, year: int, values: np.ndarray, out: dict) -> dict:
    mask = np.isfinite(values)
    y = values[mask]
    s = rows["stats"][mask]
    week = (rows["valid"][mask] - timestamp(year)) // 168
    if week.min() < 0 or week.max() > 52:
        raise ValueError("Wrong year")
    x = np.stack([dist.assess(y, *data[mask].T) for data in out.values()], axis=1)
    q = np.zeros((3, 53, x.shape[1], x.shape[2] + 1))
    for i, lead in enumerate(rain_calendar.LEADS):
        use = s[:, -1] == lead
        np.add.at(q[i, ..., :-1], week[use], x[use])
        q[i, ..., -1] = np.bincount(week[use], minlength=53)[:, None]
    return {
        "methods": list(out),
        "sums": q,
        "leads": rain_calendar.LEADS,
        "labels": (*dist.STATS, "n"),
    }


def fit(root: Path, dest: Path, recipe: str, source: str) -> None:
    t = time.monotonic()
    if dest.exists():
        raise FileExistsError(dest)
    choice = rain_amount.ALTERNATIVES[recipe]
    rows = summarize(root, 2025, source, choice)
    values = reports(root, 2025, source, rows)
    week = (rows["valid"] - timestamp(2025)) // 168
    LOG.info(
        "%d forecasts, %d water totals, %d blocks",
        len(values),
        np.isfinite(values).sum(),
        len(set(week)),
    )
    ok = np.isfinite(values)
    out = predictions(rows, {})
    for mode in MODES:
        out[mode] = np.full((len(values), 2), np.nan, "f")
    for i in range(5):
        test = (week // 4) % 5 == i
        avoid = np.unique(week[test])
        excluded = np.unique(np.concatenate([avoid + j for j in (-1, 0, 1)]))
        learn = ~np.isin(week, excluded) & ok
        subset = rows["stats"][test]
        if not test.any() or np.any(test & learn):
            raise ValueError("Overlapping blocks")
        for mode in MODES:
            model = dist.Calibration.fit(
                rows["stats"][learn], values[learn], rows["valid"][learn], mode
            )
            p, med = model.predict(subset)
            out[mode][test] = np.stack([p[:, 0], med], axis=-1)
        LOG.info("Fold %d %d predictions, %.1f s", i, test.sum(), time.monotonic() - t)
    data = block_scores(rows, 2025, values, out)
    complete = {}
    for mode in MODES:
        model = dist.Calibration.fit(
            rows["stats"][ok], values[ok], rows["valid"][ok], mode
        )
        for key in ("center", "scale", "weights", "strength"):
            complete[mode + "_" + key] = getattr(model, key)
    evidence = {
        "recipe": recipe,
        "parameters": vars(choice),
        "source": source,
        "calendar": sha(root / f"{source}-2025" / "selection.json"),
        "implementation": sha(Path(dist.__file__)),
        "fit": sha(Path(__file__)),
    }
    archive(dest, info=json.dumps(evidence, sort_keys=True), **complete, **data)
    LOG.info("%s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--recipe", default="mean")
    p.add_argument("--source", choices=rain_calendar.SOURCES, default="cooperative")
    args = p.parse_args()
    fit(args.root, args.dest, args.recipe, args.source)
