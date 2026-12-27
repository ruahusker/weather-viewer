"""Measure precipitation probability and expected depth on independent gauges.

Each contribution is assigned to one seven-day block by valid UTC time.
No resampling of individual pixels, gauges, or lead times.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import rain_calendar as calendar
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_amount import DEV, Choice, bounds
from scripts.fart_moisture.rain_daily import COLUMNS
from scripts.fart_moisture.rain_samples import LAYOUT, timestamp
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
STATS = (
    "observed",
    "mean",
    "mae",
    "mse",
    "dry",
    "heavy_bias",
    "heavy_mae",
    "on_dry",
    "capture",
    "false_heavy",
    "heavy_hit",
)
PROB_STATS = ("observed", "mean", "brier")


class Scores:
    def __init__(self, year: int, trials: dict[str, Choice]) -> None:
        self.year = year
        self.start = timestamp(year)
        self.trials = trials
        self.blocks = {}
        self.quality = {k: np.zeros(5, np.int64) for k in trials}

    def check(
        self, k: str, p: np.ndarray, t: np.ndarray, f: np.ndarray, a: np.ndarray
    ) -> None:
        lo, hi = bounds(p, t, f)
        if (
            not np.isfinite(p + t + f + a).all()
            or (p > 1.0).any()
            or (f < 0).any()
            or (f > t).any()
            or (t > p).any()
            or (a < 0).any()
            or (a > 8.0).any()
        ):
            raise ValueError("Invalid forecast values")
        packed = (
            np.rint(1000 * a) / 1000,
            *(np.rint((100 * x) * 100) / 10000 for x in (p, t, f)),
        )
        lo_round, _ = bounds(*packed[1:])
        self.quality[k] += [
            a.size,
            np.sum(a + 0.0006 < lo),
            np.sum(a - 1e-6 > hi),
            np.sum(a + 1e-6 < lo),
            np.sum(packed[0] + 0.0006 < lo_round),
        ]
        if not self.trials[k].release and (self.quality[k][1:4] > 0).any():
            raise ValueError("Incoherent probabilities or expected quantity")

    def add(
        self,
        kind: str,
        name: str,
        y: np.ndarray,
        forecasts: np.ndarray,
        time: np.ndarray,
        prob: bool = False,
        heavy: float = 1.0,
    ) -> None:
        ok = np.isfinite(y)
        if not ok.any():
            return
        block = (np.broadcast_to(time, y.shape)[ok] - self.start) // 168
        actual = y[ok].astype(float)
        z = forecasts[:, ok].astype(float)
        if (
            block.min() < 0
            or block.max() >= 53
            or not np.isfinite(z).all()
            or np.any(actual < 0)
            or np.any(z < 0)
        ):
            raise ValueError("Wrong year or invalid gauge forecast")
        diff = z - actual
        columns = PROB_STATS if prob else STATS
        key = f"{kind}/{name}"
        stats = self.blocks.setdefault(
            key, np.zeros((53, len(self.trials), len(columns), 2))
        )
        if stats.shape[2] != len(columns):
            raise ValueError("Unexpected score schema")
        for i, (observed, estimate, error) in enumerate(
            zip(np.broadcast_to(actual, z.shape), z, diff, strict=True)
        ):

            def total(v: np.ndarray) -> np.ndarray:
                return np.bincount(block, weights=v, minlength=53)

            n = np.bincount(block, minlength=53)
            if prob:
                vals = [total(observed), total(estimate), total(error**2)]
                counts = [n] * 3
            else:
                dry = observed < 0.00001
                intense = observed >= heavy - 1.0e-6
                trace = 0.1 if kind.startswith("snow") or kind == "kuchera" else 0.01
                meaningful = 1.0 if trace == 0.1 else 0.10
                actual_wet = observed >= trace - 1.0e-6
                advertised = np.rint(estimate * 1000) >= trace * 1000
                significant = np.rint(estimate * 1000) >= meaningful * 1000
                vals = [
                    total(observed),
                    total(estimate),
                    total(abs(error)),
                    total(error**2),
                    total(dry * estimate),
                    total(intense * error),
                    total(intense * abs(error)),
                    total(dry & advertised),
                    total(actual_wet & advertised),
                    total(dry & significant),
                    total(intense & significant),
                ]
                counts = [n] * 4 + [
                    total(dry),
                    total(intense),
                    total(intense),
                    total(dry),
                    total(actual_wet),
                    total(dry),
                    total(intense),
                ]
            stats[:, i] += np.stack([vals, counts], axis=-1).transpose(1, 0, 2)

    def save(self, dest: Path, metadata: dict) -> None:
        if dest.exists():
            raise FileExistsError(dest)
        temp = dest.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(
                f,
                methods=list(self.trials),
                year=self.year,
                quality=np.stack(list(self.quality.values())),
                meta=json.dumps(metadata, sort_keys=True),
                **self.blocks,
            )
        temp.replace(dest)


def hourly(base: Path, s: Scores) -> dict:
    path = base / f"hourly-{s.year}.npy"
    meta = json.loads(path.with_suffix(".json").read_bytes())
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if (
        data.dtype != np.dtype(LAYOUT)
        or meta["period"] != s.year
        or meta["data"] != sha(path)
        or meta["trained_until"] > timestamp(2026)
        or len(data) != meta["total"]
    ):
        raise ValueError("Unexpected hourly gauge inputs")
    for i in range(0, len(data), 65536):
        a = data[i : i + 65536]
        h, p, t, f, w, tq, fq, e, u = [
            np.ascontiguousarray(a[k])
            for k in (
                "lead",
                "pop",
                "tenth",
                "half",
                "amount",
                "tenth_q",
                "half_q",
                "expected",
                "lower_sum",
            )
        ]
        q = []
        for k, recipe in s.trials.items():
            amount, tenth, half = recipe.predict(h, p, t, f, w, tq, fq, e, u)
            s.check(k, p, tenth, half, amount)
            q.append((amount, tenth, half))
        pred = np.stack(q)
        if (
            h.min() < 1
            or h.max() > 60
            or a["valid"].min() < s.start
            or a["valid"].max() >= timestamp(s.year + 1)
        ):
            raise ValueError("Unexpected hourly observations")
        y = np.rint(a["gauge"] * 100) / 100
        for name, mask in [
            ("all", slice(None)),
            ("F01-06", h <= 6),
            ("F07-24", (h > 6) & (h <= 24)),
            ("F25-48", (h > 24) & (h <= 48)),
            ("F49-60", h > 48),
        ]:
            valid = a["valid"][mask]
            s.add("hour", name, y[mask], pred[:, 0, mask], valid, heavy=0.10)
            for col, label, total in ((1, "tenth", 0.1), (2, "half", 0.5)):
                s.add(
                    label,
                    name,
                    (y[mask] >= total).astype("f"),
                    pred[:, col, mask],
                    valid,
                    prob=True,
                )
    return meta


def daily(base: Path, s: Scores, source: str) -> dict:
    root = base / f"{source}-{s.year}"
    src = calendar.path(base, s.year, source)
    path = root / "selection.json"
    plan = json.loads(path.read_bytes())
    fingerprint = sha(path)
    obs = np.load(src, allow_pickle=False, mmap_mode="r")
    if (
        plan["year"] != s.year
        or plan["source"] != source
        or plan["sha256"] != sha(src)
        or tuple(plan["end_leads"]) != calendar.LEADS
        or obs.dtype != calendar.FIELDS
    ):
        raise ValueError("Wrong daily station data")
    dates = {}
    for day in plan["days"]:
        t = day["valid"]
        if t in dates or t % 24 != calendar.hour_of_day(t // 24):
            raise ValueError("Non-unique or unexpected verification date")
        rows = calendar.choose(obs, t)
        reports = obs[rows]
        if not np.array_equal(rows, day["indices"]) or not np.array_equal(
            calendar.adjusted(reports), (day["rows"], day["cols"])
        ):
            raise ValueError("Gauge selection or location changed")
        file = root / "weather" / f"{t}.npz"
        dates[t] = sha(file)
        with np.load(file, allow_pickle=False) as f:
            if (
                str(f["sha256"]) != fingerprint
                or int(f["valid"]) != t
                or not np.array_equal(f["leads"], calendar.LEADS)
                or not np.array_equal(f["columns"], COLUMNS)
            ):
                raise ValueError("Forecast daily window changed")
            data = f["forecast"]
        if (
            data.shape != (3, len(rows), 24, len(COLUMNS))
            or not np.isfinite(data).all()
        ):
            raise ValueError("Incomplete 24 h forecast")
        p, old_t, old_f, w, _, tq, fq, _, e, u, share, ratio = np.moveaxis(data, -1, 0)
        leads = np.array(calendar.LEADS)[:, None, None] + np.arange(-23, 1)
        arrivals = []
        for k, recipe in s.trials.items():
            amount, tenth, half = recipe.predict(
                leads, p, old_t, old_f, w, tq, fq, e, u
            )
            s.check(k, p, tenth, half, amount)
            arrivals.append(amount)
        liquid = np.stack(arrivals)
        for key, y, z, limit in (
            ("water", "water", liquid, 1.0),
            ("snow10", "snow", liquid * share * 10, 3.0),
            ("kuchera", "snow", liquid * share * ratio, 3.0),
        ):
            for i, h in enumerate(calendar.LEADS):
                s.add(
                    key,
                    f"F{h:02d}",
                    reports[y],
                    z[:, i].sum(-1),
                    np.asarray(t),
                    heavy=limit,
                )
        if len(dates) % 100 == 0:
            LOG.info("%s dates", len(dates))
    return {"files": dates, "plan": fingerprint, "source": sha(src)}


def report(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as s:
        result = {
            "year": int(s["year"]),
            "sha256": sha(path),
            "methods": s["methods"].tolist(),
            "quality": s["quality"].tolist(),
            "scores": {},
        }
        for key in s.files:
            if "/" not in key:
                continue
            v = s[key].sum(0)
            point = np.divide(
                v[..., 0],
                v[..., 1],
                out=np.full_like(v[..., 0], np.nan),
                where=v[..., 1] > 0,
            )
            labels = STATS if point.shape[1] == len(STATS) else PROB_STATS
            result["scores"][key] = {
                name: {
                    k: float(value) if np.isfinite(value) else None
                    for k, value in zip(labels, row, strict=True)
                }
                for name, row in zip(result["methods"], point, strict=True)
            }
    return result


def evaluate(
    base: Path, dest: Path, year: int, methods: dict[str, Choice], source: str
) -> None:
    experiment = Scores(year, methods)
    hours = hourly(base, experiment)
    LOG.info("%d hourly cases", hours["total"])
    calendar_data = daily(base, experiment, source)
    experiment.save(
        dest,
        {
            "hourly": hours,
            "days": calendar_data,
            "choices": {k: vars(v) for k, v in methods.items()},
        },
    )
    out = report(dest)
    write(dest.with_suffix(".json"), out)
    LOG.info("Scores %s %s", dest, out["sha256"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--source", choices=calendar.SOURCES, default="cooperative")
    a = p.parse_args()
    evaluate(a.base, a.dest, 2025, DEV, a.source)
