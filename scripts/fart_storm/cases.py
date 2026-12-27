"""Split launch days and choose radar patches using clocks and geography only.

No radar outcome, previous score, or other provider forecast is an input.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest, freeze, issues
from scripts.fart_lifetime import calendar as past
from scripts.fart_moisture.following_inputs import center

LOG = logging.getLogger(__name__)
PLAN = "f54bc418d67d1dd6e69c7579ea76d47a32090d47086a93e57a4661f2c571a646"
BANDS = ((13, 21), (24, 33), (36, 45), (48, 58))
SEED = 601214
FAMILIES = {"fit": 2025, "extra": 2024, "audit": 2026, "reserve": 2026}
REF = "9ef280c7bd81b3769af742d161588aace04a8dd779cb82436a0be9dd7b8f2af2"
COUNT = 16


def choose_issues(jobs: list) -> list[int]:
    """Use the balanced launches of the previous 12 km diagnostic."""
    per: dict[int, list] = defaultdict(list)
    for _, t, h, n in jobs:
        if n != 3:
            raise ValueError("Missing history")
        per[t].extend(range(h, h + n))
    days: dict[int, list] = defaultdict(list)
    for t, leads in per.items():
        a = sum(h < 36 for h in leads)
        days[t // 24].append((min(a, len(leads) - a), len(leads), -max(leads), t))
    return sorted(max(x)[-1] for x in days.values())


def expand_sites(
    original: list[str],
    used: Counter,
    rng: np.random.Generator,
    count: int = COUNT,
    excluded: frozenset = frozenset(),
) -> list[str]:
    names = list(original)
    blocked = set(excluded)
    for site in names:
        if site in blocked:
            raise ValueError("Conflicting sites")
        blocked.update(past.nearby(site))
    pool = sorted(set(past.old.SITES) - blocked)
    rng.shuffle(pool)
    for s in sorted(pool, key=used.__getitem__):
        if len(names) == count:
            break
        if s not in blocked:
            names.append(s)
            blocked.update(past.nearby(s))
    if len(names) != count:
        raise ValueError("Short site list")
    used.update(names)
    return sorted(names)


def add_leads(
    starts: list[int], rng: np.random.Generator, lead_use: Counter, n: int = 7
) -> list[int]:
    starts = list(starts)
    bands = [list(range(a, b + 1)) for a, b in BANDS]
    while len(starts) < n:
        choices = [
            h for band in bands for h in band if all(abs(h - s) > 2 for s in starts)
        ]
        if not choices:
            raise ValueError("No free lead")
        rng.shuffle(choices)

        def key(h: int, current=tuple(starts)) -> tuple:
            band = next(b for b in bands if h in b)
            return (
                sum(s in band for s in current),
                lead_use[h],
                -min((abs(s - h) for s in current), default=1),
            )

        starts.append(min(choices, key=key))
    lead_use.update(starts)
    return sorted(starts)


def training(root: Path, group: str) -> tuple[list, dict]:
    path = root / "extended-dev/plan.json"
    if digest(path) != PLAN or group not in ("fit", "extra"):
        raise ValueError("Missing or unexpected development roster")
    data = json.loads(path.read_bytes())["jobs"]
    initial: dict[int, dict] = defaultdict(lambda: defaultdict(list))
    if group == "fit":
        ticks = choose_issues(data)
        for s, t, h, n in data:
            if t in ticks:
                initial[t][h].append(s)
    else:
        # One distinct launch each month. Valid times stay in 2024.
        ticks = [int(row[i % 12]) for i, row in enumerate(issues(2024).reshape(12, 12))]
    rng = np.random.default_rng(SEED + FAMILIES[group])
    site_count: Counter = Counter()
    lead_use: Counter = Counter()
    records = []
    for t in ticks:
        slots = add_leads(sorted(initial[t]), rng, lead_use)
        for h in slots:
            avoid = frozenset(
                s for j in slots if 0 < abs(j - h) < 3 for s in initial[t][j]
            )
            names = expand_sites(sorted(initial[t][h]), site_count, rng, excluded=avoid)
            initial[t][h] = names
            records.append({"issue": t, "lead": h, "sites": names})
    if len(site_count) != len(past.old.SITES):
        raise ValueError("Site distribution")
    return records, {
        "schedule": PLAN,
        "initial_windows": sum(len(v) for v in initial.values()),
    }


def case_file(root: Path, group: str) -> Path:
    if group not in FAMILIES:
        raise ValueError("Unknown cohort")
    return root / "storm" / "rosters" / (group + ".json")


def validate(info: dict, group: str) -> list:
    if (
        info["group"] != group
        or info["r29a"] != REF
        or info["duration"] != 3
        or group not in FAMILIES
    ):
        raise ValueError("Unexpected cohort")
    rows = info["cases"]
    seen = set()
    coords = {}
    dates = {}
    for e in rows:
        t, h, sites = e["issue"], e["lead"], e["sites"]
        if (
            instant(t).year != FAMILIES[group]
            or not 13 <= h <= 58
            or len(sites) != len(set(sites))
            or any(
                s not in past.old.SITES or past.nearby(s) & set(sites[:i])
                for i, s in enumerate(sites)
            )
        ):
            raise ValueError("Bad clock or radar sites")
        if dates.setdefault(t // 24, t) != t:
            raise ValueError("Duplicate issue day")
        for s in sites:
            coords[s] = list(map(int, center(s)))
            for k in range(3):
                if (s, t + h + k) in seen:
                    raise ValueError("Duplicate verification")
                seen.add((s, t + h + k))
    if coords != info["centers"] or not rows or len(seen) != info["frames"]:
        raise ValueError("Incomplete geography or verification")
    return rows


def load(root: Path, group: str, pin: str) -> dict:
    path = case_file(root, group)
    if len(pin) != 64 or digest(path) != pin:
        raise ValueError("Unregistered plan")
    info = json.loads(path.read_bytes())
    validate(info, group)
    return info


def save(root: Path, group: str, records: list, prior: dict) -> str:
    dest = case_file(root, group)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sites = sorted({s for x in records for s in x["sites"]})
    info = {
        "group": group,
        "r29a": REF,
        "duration": 3,
        "seed": SEED,
        "prior": prior,
        "cases": records,
        "frames": 3 * sum(len(r["sites"]) for r in records),
        "centers": {s: list(map(int, center(s))) for s in sites},
    }
    validate(info, group)
    return freeze(dest, info)


def launches(info: dict) -> list[int]:
    # Mix seasons early in the run. The order does not consult weather.
    ordered = sorted({e["issue"] for e in info["cases"]})
    return np.random.default_rng(SEED + 18).permutation(ordered).tolist()


def pairs(info: dict, t: int) -> list[tuple[str, int]]:
    return sorted(
        [(s, e["lead"]) for e in info["cases"] if e["issue"] == t for s in e["sites"]],
        key=lambda r: (r[1], r[0]),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "extra"))
    a = p.parse_args()
    rows, proof = training(a.root, a.group)
    LOG.info("%s %s", a.group, save(a.root, a.group, rows, proof))
