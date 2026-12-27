"""Make the reflectivity test schedule from date and location metadata only.

The earlier outcome catalogs are present on the M1. Different launches may
verify against the same scan. Preserve this pairing in the confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_lifetime import calendar as old
from scripts.fart_lifetime.roster import LOCK as PREVIOUS

LOG = logging.getLogger(__name__)
SEED = 712991
BANDS = (range(13, 34), range(36, 59))
COUNT = 8


def earlier(root: Path) -> tuple[dict[int, set[str]], dict]:
    groups, hashes = old.prior(root)
    source = root / "lifetime/sample/design.json"
    if digest(source) != PREVIOUS:
        raise ValueError("Wrong lifetime calendar")
    for item in json.loads(source.read_bytes())["design"]:
        for j in range(3):
            t = item["valid"] + j
            if t in groups:
                raise ValueError("Unexpected previous overlap")
            groups[t] = set(item["sites"])
    if len(groups) != 2522:
        raise ValueError("Missing earlier outcomes")
    return groups, {**hashes, "lifetime": PREVIOUS}


def plan(blocked: dict[int, set[str]]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    use = Counter()
    starts = Counter()
    leads = Counter()
    all_sites = set(old.old.SITES)
    candidates = {}
    for t in issues(2026).tolist():
        for band in BANDS:
            slots = []
            for h in band:
                start = t + h
                if any(j in blocked for j in range(start, start + 3)):
                    continue
                available = all_sites - old.avoid(blocked, start)
                if len(available) >= COUNT:
                    pad = sum(j in blocked for j in range(start - 2, start + 5))
                    slots.append((start, pad, sorted(available)))
            candidates[t, band.start] = slots
    entries = list(candidates)
    rng.shuffle(entries)
    selected = []
    for key in sorted(entries, key=lambda k: len(candidates[k])):
        t = key[0]
        options = candidates[key]
        rng.shuffle(options)

        # Balance the lead histogram and prefer times furthest from old scans.
        def priority(item: tuple, t: int = t) -> float:
            s, p, choices = item
            return (
                leads[s - t] * 1.3 + starts[s] * 0.25 + p * 0.6 - len(choices) * 0.005
            )

        for start, _, choices in sorted(options, key=priority):
            best = []
            for attempt in range(30):
                rng.shuffle(choices)
                pool = sorted(choices, key=use.__getitem__) if attempt < 12 else choices
                sites = []
                excluded = set()
                for name in pool:
                    if name in excluded:
                        continue
                    sites.append(name)
                    excluded.update(old.nearby(name))
                    if len(sites) == COUNT:
                        break
                if len(sites) > len(best):
                    best = sites
                if len(best) == COUNT:
                    break
            if len(best) == COUNT:
                lead = start - t
                selected.append(
                    {"issue": t, "start": start, "lead": lead, "sites": best}
                )
                use.update(best)
                starts[start] += 1
                leads[lead] += 1
                break
        else:
            raise ValueError(f"No valid radar sites for launch {key}")
    return sorted(selected, key=lambda x: (x["issue"], x["lead"]))


def scans(records: list[dict]) -> list[tuple[str, int]]:
    return sorted(
        {(s, j["start"] + i) for j in records for s in j["sites"] for i in range(3)}
    )


def validate(records: list[dict], blocked: dict[int, set[str]] | None = None) -> None:
    expected = Counter((int(t), b.start) for t in issues(2026) for b in BANDS)
    got = Counter()
    leads = set()
    stations = set()
    for j in records:
        h = j["lead"]
        t = j["start"]
        names = j["sites"]
        if (
            j["issue"] + h != t
            or len(set(names)) != COUNT
            or len(names) != COUNT
            or not set(names) <= set(old.old.SITES)
            or not any(h in b for b in BANDS)
        ):
            raise ValueError("Invalid radar job")
        if blocked is not None and (
            any(t + i in blocked for i in range(3))
            or old.avoid(blocked, t).intersection(names)
        ):
            raise ValueError("Overlap with prior measurements")
        if any(old.nearby(s) & set(names[:i]) for i, s in enumerate(names)):
            raise ValueError("Repeated or nearby radar sites")
        got[j["issue"], 13 if h < 36 else 36] += 1
        leads.update(range(h, h + 3))
        stations.update(names)
    if got != expected or leads != set(range(13, 61)) or stations != set(old.old.SITES):
        raise ValueError("Missing leads, issues or coverage")


def build(folder: Path) -> dict:
    prior, hashes = earlier(folder)
    jobs = plan(prior)
    validate(jobs, prior)
    return {
        "seed": SEED,
        "prior": hashes,
        "blocked_hours": len(prior),
        "sites_per_window": COUNT,
        "unique_scans": len(scans(jobs)),
        "jobs": jobs,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("file", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = build(a.study)
    LOG.info(
        "%d scans %d jobs %s",
        result["unique_scans"],
        len(result["jobs"]),
        freeze(a.file, result),
    )


if __name__ == "__main__":
    main()
