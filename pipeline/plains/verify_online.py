"""Walk forward through measured weather to compare the daily and local learners."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from . import feedback as fb
from . import online, online_fit
from .archive import catalog
from .compare_versions import weekly_intervals
from .immediate import Immediate
from .observations import instant
from .records import coordinates, surface_history
from .reforecast import HOURS, Replay
from .release import digest
from .training import TrainingBudget, parse_date
from .verification import station_pixels
from .verify_feedback import recent_blocks

LOG = logging.getLogger(__name__)


def window(
    blocks: list[tuple[int, int, np.ndarray]], now: int, ids: np.ndarray
) -> tuple[fb.Cases, np.ndarray, np.ndarray, np.ndarray]:
    """Limit working memory to one rolling period and separate the unseen outcomes."""
    first = now // 24 * 24 - fb.DAYS * 24
    past = np.empty((now - first, len(fb.LEADS), len(ids), len(fb.FIELDS)), np.float32)
    cursor = first
    current = None
    for start, end, raw in blocks:
        if start > now or end <= first:
            continue
        left, right = max(first, start), min(end, now)
        if left != cursor:
            raise ValueError("Missing segment of the rolling replay")
        past[left - first : right - first] = raw[left - start : right - start, 1:, :, fb.FIELDS]
        cursor = right
        if start <= now < end:
            current = raw[now - start, 1:].astype(np.float32)
    if current is None or cursor != now:
        raise ValueError("Truncated rolling replay")
    t = np.arange(first, now)
    actual = fb.truth(surface_history(first, now + fb.HORIZON)[:, ids].astype(np.float32))
    times = t[:, None] + fb.LEADS
    checked = actual[times.clip(max=now) - first]
    checked[times > now] = np.nan
    history = fb.Cases(t, past, checked, initial=actual[: now - first, :, : online.N])
    return (
        history,
        actual[now - first, :, : online.N],
        current,
        actual[now - first + fb.LEADS, :, : online.N],
    )


def histories(
    blocks: Iterator[tuple[int, int, np.ndarray]], stamps: np.ndarray, ids: np.ndarray
) -> Iterator[tuple[fb.Cases, np.ndarray, np.ndarray, np.ndarray]]:
    """Keep just the trailing window, even with hourly short-term adjustments."""
    active = []
    for now in stamps:
        first = now // 24 * 24 - fb.DAYS * 24
        active = [row for row in active if row[1] > first]
        while not active or active[-1][1] <= now:
            row = next(blocks, None)
            if row is None:
                raise ValueError("Missing forecast history")
            if row[1] > first:
                active.append(row)
        yield window(active, int(now), ids)


def score(archive: Path, first: int, end: int, stride: int, device: str, recent: Path | None = None) -> dict:
    cache = Replay(archive)
    if not np.array_equal(HOURS[1:], fb.LEADS) or stride < 24:
        raise ValueError("Unexpected replay leads or stride")
    if first // 24 * 24 < cache.start + fb.DAYS * 24 or end > cache.end or end <= first + fb.HORIZON:
        raise ValueError("Not enough forecast history for the requested period")
    sites = catalog()["surface"]
    points = coordinates(sites)[cache.ids]
    matrix = fb.projection(station_pixels(sites, cache.ids))
    model = Immediate.load(recent) if recent else None
    adjusted = model is not None and model.gain.any()
    blocks = recent_blocks(cache, model) if adjusted else iter(cache.blocks())
    stamps = np.arange(first, end - fb.HORIZON, stride)
    stream = histories(blocks, stamps, cache.ids)
    totals = np.zeros((len(stamps), len(fb.LEADS), online.N, 3), np.float64)
    approvals = np.zeros((len(fb.LEADS), online.N), int)
    budget = TrainingBudget()
    for i, now in enumerate(stamps):
        budget.yield_capacity()
        history, initial, base, actual = next(stream)
        # The daily model is fitted once at midnight. The incumbent moving
        # window is recomputed for each requested issue, up to 23 hours later.
        rows = online.sample(now // 24 * 24, history, points)
        local = slice(-fb.DAYS * 24, None)
        history = fb.Cases(
            history.issue[local], history.base[local], history.actual[local], initial=history.initial[local]
        )
        baseline = fb.learn(now, history, points, matrix)
        regular = np.stack([baseline.apply(f, int(h), matrix) for f, h in zip(base, fb.LEADS, strict=True)])
        if rows is None:
            raise ValueError("Insufficient observations for a rolling fit")
        net = online_fit.Network.load(online_fit.fit(rows, device))
        update = online.gate(net, now, history, initial, points, matrix, baseline)
        approvals += update.allowed[fb.LEADS]
        baseline.attach(update)
        trained = np.stack([baseline.apply(f, int(h), matrix) for f, h in zip(base, fb.LEADS, strict=True)])
        totals[i, ..., 0] = np.isfinite(actual).sum(1)
        for j, forecast in enumerate((regular, trained), start=1):
            error = np.abs(actual - forecast[..., fb.LINEAR])
            if not np.isfinite(error[np.isfinite(actual)]).all():
                raise ValueError("Missing forecast at a verified site")
            totals[i, ..., j] = np.nansum(error, axis=1, dtype=np.float64)
        LOG.info(
            "Scored %s %d/%d, accepted %d bands",
            instant(now),
            i + 1,
            len(stamps),
            update.info["adopted"],
        )
        del history, baseline, update, initial, base, actual

    def scores(series: np.ndarray) -> dict:
        result = {}
        intervals = weekly_intervals(stamps, series[..., 1] - series[..., 2], series[..., 0])
        for j, name in enumerate(fb.LABELS[: online.N]):
            values = series[:, j]
            count, old, new = values.sum(0)
            if count:
                result[name] = {
                    "pairs": int(count),
                    "before": old / count,
                    "after": new / count,
                    "reduction": (old - new) / count,
                    "issues_better": int((values[:, 1] > values[:, 2]).sum()),
                    "issues_worse": int((values[:, 1] < values[:, 2]).sum()),
                }
                if j in intervals:
                    result[name]["interval95"] = intervals[j]
        return result

    return {
        "version": online.VERSION,
        "device": device,
        "starts": len(stamps),
        "stride": stride,
        "first": int(stamps[0]),
        "last": int(stamps[-1]),
        "source": cache.meta,
        "immediate": digest(recent) if adjusted else None,
        "method": (
            ("Both sides include the selected short-term correction. " if adjusted else "")
            + "Core forecast with local updates versus the same forecast plus gated daily updates. "
            "Positive reduction means lower error. Intervals resample paired issue weeks 1,200 times."
        ),
        "all": scores(totals.sum(1)),
        "groups": {
            f"{low}-{high}": scores(totals[:, (fb.LEADS >= low) & (fb.LEADS <= high)].sum(1))
            for low, high in fb.GROUPS
            if high <= online.LAST
        },
        "leads": {str(h): scores(totals[:, j]) for j, h in enumerate(fb.LEADS)},
        "fields": fb.LABELS[: online.N],
        "accepted": approvals.tolist(),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=parse_date, required=True)
    parser.add_argument("--end", type=parse_date, required=True)
    parser.add_argument("--stride", type=int, default=241)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    parser.add_argument(
        "--recent", type=Path, help="Apply the same frozen short-term correction to both forecasts"
    )
    args = vars(parser.parse_args())
    dest = args.pop("out")
    outcome = score(**args)
    dest.write_text(json.dumps(outcome, indent=2, allow_nan=False))
