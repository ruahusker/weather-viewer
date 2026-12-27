"""Check how dependent a development result is on individual weeks.

Leave one block of weather out at a time. Also tabulate how often the
same direction survives drawing weeks with replacement. These summaries
use opened cases only and cannot register or approve a challenger.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_lifetime import review, weather
from scripts.fart_moisture import episode_pairs, late_decision, metrics, placement
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def delta(a: np.ndarray) -> np.ndarray:
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("Expected two arms")
    return a[:, 1] - a[:, 0]


def votes(
    score: np.ndarray, same: np.ndarray, hours: list[tuple[np.ndarray, np.ndarray]]
) -> dict:
    if len(hours) not in (1, 2):
        raise ValueError("Invalid diagnostic duration")
    n, y, p, h = np.moveaxis(score[..., :4], -1, 0)
    gain = delta(metrics.ratio(score[..., 4], score[..., 5]))
    farther = delta(metrics.ratio(p - h, p))
    false = delta(metrics.ratio(1000 * (p - h), n - y))
    placement_change = delta(placement.compute(same))
    changes = {
        "skill": gain >= 0.010,
        "placement": placement_change > 0,
        "false_share": farther <= 0,
        "false_count": false <= 3.0,
        "detection": delta(metrics.ratio(h, y)) > 0,
        "critical": delta(metrics.ratio(h, y + p - h)) > 0,
    }
    discrimination = np.zeros_like(gain)
    better_event = np.zeros_like(gain, dtype=bool)
    for i, (v, activity) in enumerate(hours):
        stale, stay = [
            metrics.ratio(row[:, 1:], row[:, :1]) for row in v[:, :2].transpose(1, 0, 2)
        ]
        changes[f"lingering{i + 1}"] = delta(stale) <= 0.01
        changes[f"retention{i + 1}"] = delta(stay) >= -0.01
        discrimination += delta(stay - stale)
        if np.any(activity < 0):
            raise ValueError("Negative transitions")
        event, predicted, hit = np.moveaxis(activity, -1, 0)
        skill = metrics.ratio(hit, event + predicted - hit)
        better_event |= np.any(skill[:, 1] > skill[:, 0], axis=1)
    changes["direction"] = discrimination > 0
    changes["formation_or_exit"] = better_event
    changes["joint"] = np.logical_and.reduce(list(changes.values()))
    return changes


def check(folder: Path, tag: str, mode: str, recent: bool) -> dict:
    file = (
        folder
        / ("review" if recent else "dev")
        / tag
        / ((mode if recent else "pairs") + ".npz")
    )
    with np.load(file, allow_pickle=False) as f:
        meta = json.loads(str(f["meta"]))
        if (
            meta["source"] != (review.STUDY if recent else episode_pairs.RECEIPT)
            or meta["limit"]
        ):
            raise ValueError("Use completed development cases only")
        method = meta["methods"].index(mode)
        if recent:
            if (
                meta["rule"] != mode
                or not f["primary"].all()
                or len(f["start"]) != 17560
            ):
                raise ValueError("Not the earlier study")
            scans = f["base"] >= 36
            starts = f["start"][scans]
            forecast = f["scores"][scans, :, 1]
            equal = f["placed"][scans]
            spans = []
            for step in (1, 2):
                transitions = (f["pair_span"] == step) & (f["pair_base"] >= 36)
                spans.append(
                    (
                        f["pair_start"][transitions],
                        f["pair_common"][transitions],
                        f["pair_transitions"][transitions],
                    )
                )
        else:
            if len(f["valid"]) != 6576 or meta["development"] != "pairs":
                raise ValueError("Not the 2025 study")
            scans = f["lead"] >= 36
            starts = f["valid"][scans] - 1
            forecast = f["scores"][scans, method, :, 1]
            equal = f["matched"][scans, method]
            spans = [
                (starts, f["common"][scans, method], f["transition"][scans, method])
            ]

    def week(t: np.ndarray) -> np.ndarray:
        return (t - starts.min()) // 168

    weeks, groups = np.unique(week(starts), return_inverse=True)
    n = len(weeks)
    sparse = 1 - np.eye(n, dtype="i4")
    replace = np.random.default_rng(727301).multinomial(n, np.full(n, 1 / n), size=8000)
    weights = np.concatenate((sparse, replace))

    def total(x: np.ndarray, group: np.ndarray) -> np.ndarray:
        return late_decision.combine(x, group, weights)

    hours = []
    for t, c, activity in spans:
        q = week(t)
        if not np.isin(q, weeks).all():
            raise ValueError("Unmatched weather")
        g = np.searchsorted(weeks, q)
        hours.append((total(c, g), total(activity, g)))
    stats = votes(total(forecast, groups), total(equal, groups), hours)
    return {
        "blocks": n,
        "digest": sha(file),
        "diagnostic": {
            key: {
                "pooled": bool(v[0]),
                "omitted": int(v[1 : n + 1].sum()),
                "resampled": float(v[n + 1 :].mean()),
            }
            for key, v in stats.items()
        },
    }


def run(folder: Path, dest: Path, names: list[str]) -> None:
    results = {}
    for name in names:
        tag, mode = name.split("/")
        if not tag.isidentifier() or not mode.isidentifier() or name in results:
            raise ValueError("Invalid method")
        results[name] = {}
        for recent in (False, True):
            year = "2026" if recent else "2025"
            found = check(folder, tag, mode, recent)
            results[name][year] = found
            LOG.info("%s %s %s", name, year, found["diagnostic"]["joint"])
    weather.keyfile(dest, {"code": sha(Path(__file__)), "results": results})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("methods", nargs="+")
    a = cli.parse_args()
    run(a.root, a.output, a.methods)
