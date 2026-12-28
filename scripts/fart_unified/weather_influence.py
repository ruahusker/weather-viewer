"""Separate removal sensitivity of an adjustment from the complete map.

Use official counts for the prespecified development sets. Site, date and
overlapping 72-hour exclusions are diagnostics only. Never drop these cases
from the original score or use the gross radar counts at issuance.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    satellite,
    timing_stability,
    trio_score,
    verification,
    window_maps,
)

LOG = logging.getLogger(__name__)
TERMS = ("stale", "retained")


def sensitivity(
    n: np.ndarray,
    base: np.ndarray,
    candidate: np.ndarray,
    labels: np.ndarray,
    times: np.ndarray,
) -> dict:
    if (
        n.ndim != 1
        or not len(n)
        or any(x.shape != n.shape for x in (base, candidate, labels, times))
        or np.any(n < 0)
        or np.any(n < base)
        or np.any(n < candidate)
        or np.any((base < 0) | (candidate < 0))
        or not n.sum()
    ):
        raise ValueError("Bad omission denominator")
    n = n.astype("i8")
    y = candidate.astype("i8") - base.astype("i8")
    total = int(n.sum())
    delta = int(y.sum())

    def stats(keys: np.ndarray, num: np.ndarray, change: np.ndarray) -> dict:
        use = total - num > 0
        if not use.all():
            return {"complete": False}
        diffs = (delta - change) / (total - num)
        low, high = np.argmin(diffs), np.argmax(diffs)
        return {
            "complete": True,
            "omit_one": [float(diffs[low]), float(diffs[high])],
            "rows": [[str(keys[j]), int(num[j]), int(change[j])] for j in [low, high]],
            "largest_gain": int(np.max(change)),
            "largest_drop": int(np.min(change)),
        }

    def by(group: np.ndarray) -> dict:
        names, idx = np.unique(group, return_inverse=True)
        denom = np.zeros(len(names), "i8")
        diff = np.zeros(len(names), "i8")
        np.add.at(denom, idx, n)
        np.add.at(diff, idx, y)
        return stats(names, denom, diff)

    order = np.argsort(times, kind="stable")
    sorted_t = times[order]
    starts = np.unique(sorted_t)
    left = np.searchsorted(sorted_t, starts, side="left")
    right = np.searchsorted(sorted_t, starts + 72, side="left")

    def interval(x: np.ndarray) -> np.ndarray:
        prefix = np.r_[0, np.cumsum(x[order])]
        return prefix[right] - prefix[left]

    return {
        "total": total,
        "delta": delta,
        "change": delta / total,
        "neg": int(np.sum(y < 0)),
        "pos": int(np.sum(y > 0)),
        "site": by(labels),
        "date": by(times.astype("datetime64[h]").astype("datetime64[D]")),
        "window": stats(
            np.array([instant(int(t)).isoformat() for t in starts]),
            interval(n),
            interval(y),
        ),
    }


def read(root: Path, g: str, name: str, pin: str) -> dict:
    folder = window_maps.folder(root, g, name)
    daily = g == "triplets"
    place = folder / "timing" if daily else folder
    rec = archive.read(place / "report.json", pin)
    raw = (
        trio_score.join(place, rec["files"])
        if daily
        else verification.join(place / "verification", rec["files"])
    )
    timing_stability.summarize(raw, rec)
    values = {g: raw}
    if daily:
        ref = cases.load(root, "fit", satellite.PLANS["fit"])
        values["separated"] = trio_score.separate(raw, np.asarray(cases.launches(ref)))
        timing_stability.summarize(values["separated"], rec["separate"])
    return values


def compare(a: dict, b: dict) -> dict:
    if not np.array_equal(a.get("pair_issue"), b.get("pair_issue")) or any(
        not np.array_equal(a[key], b[key])
        for key in (
            "pair_valid",
            "pair_site",
            "pair_offset",
            "pair_span",
            "pair_start",
            "pair_primary",
            "pair_base",
        )
    ):
        raise ValueError("Calendar changed")
    use = (
        a["pair_primary"].astype(bool) & (a["pair_base"] >= 36) & (a["pair_span"] == 2)
    )
    sites, times = a["pair_site"][use], a["pair_valid"][use]
    same = a["pair_fixed"][use]
    other = b["pair_fixed"][use]
    if not np.array_equal(same[:, :2, :2], other[:, :2, :2]):
        raise ValueError("Fixed r29a denominator changed")
    out = {}
    for key in ("all", "fixed", "increment"):
        source = b["pair_common"][use] if key == "all" else other
        left = same[:, :, 2] if key == "increment" else source[:, :, 1]
        out[key] = {
            k: sensitivity(source[:, j, 0], left[:, j], source[:, j, 2], sites, times)
            for j, k in enumerate(TERMS)
        }
    return out


def run(root: Path, name: str, base: str, prior: str, pin: str) -> None:
    source = root / "unified" / "timing-stability"
    spec = {
        "name": name,
        "base": base,
        "prior": prior,
        "pin": pin,
        "code": digest(Path(__file__)),
    }
    cards = [
        archive.read(source / f"{k}.json", s) for k, s in ((base, prior), (name, pin))
    ]
    for g in timing_stability.BASELINE:
        a, b = [read(root, g, v["name"], v["reports"][g]) for v in cards]
        for k in a:
            spec[k] = compare(a[k], b[k])
            LOG.info("%s removed one site %s", k, spec[k]["all"]["stale"]["site"])
    LOG.info("Event influence %s", freeze(source / f"{name}-events.json", spec))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("prior")
    p.add_argument("pin")
    args = p.parse_args()
    run(args.root, args.name, args.base, args.prior, args.pin)
