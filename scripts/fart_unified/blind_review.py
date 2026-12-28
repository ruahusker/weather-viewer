"""Recount paired results and select illustrations after the decision.

Use integer summed-area tables for independent FSS33 arithmetic and the
unchanged storm-study rules for time transitions and example selection.
Rehearsal is limited to the previously scored 2025 development calendar.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, evidence, recount, score
from scripts.fart_unified import (
    arrays,
    blind_quality,
    blind_run,
    blind_score,
    portable_pairs,
    portable_score,
    trial_decision,
)

LOG = logging.getLogger(__name__)


def inputs(root: Path, pin: str, rehearsal: bool) -> tuple:
    """Authenticate all evidence before opening a single review image."""
    if rehearsal:
        if pin != trial_decision.CPU["fit"]:
            raise ValueError("Use the 2025 rehearsal only")
        blind_score.replay(root, "fit", pin)
        path = root / "unified/portable-pairs-v3/fit"
        item = archive.read(path / "report.json", pin)
        spec = archive.read(path / "verification/method.json", item["signature"])
        path, info, rec = portable_score.validate(root, "fit", spec["maps"])
        obs = arrays.receipt(root, "fit", "outcomes", arrays.OUTCOMES["fit"])
        verified = {"main": item}
        retained = set()
        dest = root / "unified/qc/illustrations-fit"
    else:
        published, info, rec, obs, _ = blind_quality.check(root, pin)
        path = blind_run.folder(root)
        verified = {k: published[k] for k in ("main", "sensitivity")}
        retained = set(map(tuple, blind_run.selected(root, info)))
        dest = path / "review"

    def read(t: int) -> tuple:
        row, _ = portable_pairs.read_pair(
            path / f"{t}.npz", rec["files"][str(t)], info, t, rec["method"]
        )
        if rehearsal:
            _, y = arrays.read_file(
                root / "unified/fit/outcomes", obs, t, "y", (row.s, row.h)
            )
        else:
            y = blind_score.observations(
                blind_score.reserve(root) / "labels", obs, info, t
            )
        return row, y

    return info, read, verified, retained, dest


def count(h: int, y: np.ndarray, x: np.ndarray) -> tuple:
    if (
        not 13 <= h <= 58
        or y.shape != (3, 128, 128)
        or x.shape != (3, 2, 128, 128)
        or np.isinf(y).any()
        or not np.isfinite(x).all()
    ):
        raise ValueError("Incomplete forecast or observation window")
    a, b = x[:, 0], x[:, 1]
    early = (h + np.arange(3)) <= 15
    if (
        not np.array_equal(a[early], b[early])
        or not np.array_equal(a >= 35, b >= 35)
        or not np.array_equal(a[a >= 35], b[b >= 35])
    ):
        raise ValueError("Protected lead or intensity changed")
    totals = np.zeros((2, 2, 6))
    timing = np.zeros((2, 2, 8, 3), dtype="i8")
    frames = np.zeros(2, dtype="i8")
    for k in range(3):
        late = int(h + k >= 36)
        values = recount.frame(y[k], x[k])
        totals[late] += values
        frames[late] += int(values[0, 0] > 0)
        for j in range(k):
            timing[late, k - j - 1] += recount.transition(y, x, j, k)
    return totals, timing, frames


class Tally:
    def __init__(self) -> None:
        self.totals = np.zeros((2, 2, 6))
        self.timing = np.zeros((2, 2, 8, 3), dtype="i8")
        self.frames = np.zeros(2, dtype="i8")
        self.forecasts = 0
        self.daily = {}

    def add(self, t: int, values: tuple) -> None:
        totals, timing, frames = values
        self.totals += totals
        self.timing += timing
        self.frames += frames
        self.forecasts += 3
        self.daily.setdefault(str(t), np.zeros((2, 6)))
        self.daily[str(t)] += totals[1]

    def verify(self, card: dict, n: int) -> dict:
        if self.forecasts != n:
            raise ValueError("Wrong calendar size")
        record = {
            "days": recount.changes(self.daily),
            "forecasts": n,
            "measured_frames": int(self.frames.sum()),
        }
        for k, band in enumerate(("earlier", "late")):
            if card[band]["frames"] != self.frames[k]:
                raise ValueError("Missing measured radar")
            record[band] = recount.verification(
                card[band], self.totals[k], self.timing[k]
            )
        return record


def scene(row, y: np.ndarray, j: int) -> tuple:
    s = slice(3 * j, 3 * j + 3)
    return y[s], np.stack((row.b[s], row.m[s]), axis=1)


def review(info: dict, read: Callable, verified: dict, retained: set) -> tuple:
    tally = {k: Tally() for k in verified}
    pool = []
    for i, t in enumerate(sorted(cases.launches(info)), 1):
        row, y = read(t)
        for j, (s, h) in enumerate(cases.pairs(info, t)):
            actual, maps = scene(row, y, j)
            totals = count(h, actual, maps)
            tally["main"].add(t, totals)
            if (s, t, h) in retained:
                tally["sensitivity"].add(t, totals)
            selected = evidence.window(t, s, h, actual, maps)
            if selected is not None:
                pool.append(selected)
        LOG.info("Recounted %d launches", i)
    n = {"main": info["frames"], "sensitivity": 3 * len(retained)}
    checked = {k: v.verify(verified[k], n[k]) for k, v in tally.items()}
    chosen = []
    plots = []
    for label, item in evidence.rank(pool):
        t, s, h = item["issue"], item["site"], item["lead"]
        j = cases.pairs(info, t).index((s, h))
        actual, maps = scene(*read(t), j)
        if evidence.window(t, s, h, actual, maps) != item:
            raise ValueError("Changed example")
        plots.append(np.concatenate((maps, actual[:, None]), axis=1))
        chosen.append(
            {
                **item,
                "selection": label,
                "location": evidence.ANTENNAS[s],
                "also_retained": (s, t, h) in retained if retained else None,
            }
        )
    return (
        checked,
        {
            "complete": len(pool),
            "wet": sum(
                e["observed"] >= evidence.MIN_WET and e["delta"] is not None
                for e in pool
            ),
            "quiet": sum(e["observed"] == 0 for e in pool),
            "min_area": evidence.MIN_AREA,
            "min_wet": evidence.MIN_WET,
            "illustrations": chosen,
        },
        np.stack(plots),
    )


def save(dest: Path, pin: str, tiles: np.ndarray) -> str:
    path = dest / "examples.npz"
    tmp = path.with_suffix(".part")
    if path.is_symlink() or tmp.is_symlink():
        raise ValueError("Unexpected linked output")
    if not path.exists():
        with tmp.open("wb") as f:
            np.savez_compressed(f, report=pin, tiles=tiles)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as z:
        if str(z["report"]) != pin or not np.array_equal(
            z["tiles"], tiles, equal_nan=True
        ):
            raise ValueError("Examples disagree")
    return digest(path)


def run(root: Path, pin: str, rehearsal: bool = False) -> str:
    info, reader, cards, retained, dest = inputs(root, pin, rehearsal)
    checked, meta, plots = review(info, reader, cards, retained)
    dest.mkdir(parents=True, exist_ok=True)
    proof = freeze(
        dest / "recount.json",
        {
            "report": pin,
            "independent": not rehearsal,
            "verified": checked,
            "reader": digest(Path(__file__)),
            "arithmetic": digest(Path(recount.__file__)),
        },
    )
    return freeze(
        dest / "examples.json",
        {
            "report": pin,
            "recount": proof,
            "file": save(dest, pin, plots),
            "selector": digest(Path(evidence.__file__)),
            **meta,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--rehearsal", action="store_true")
    LOG.info("Checked examples %s", run(**vars(p.parse_args())))
