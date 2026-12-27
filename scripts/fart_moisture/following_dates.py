"""Reserve unused valid hours for a second test of reflectivity and clearing.

Daily sequences avoid the earlier calendars by more than three hours. This is
a disjoint weather sample within the same year. Whole storms can span windows.
The possible launch echo checks begin at F04. The main test begins at F36.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from scripts.fart_moisture import storm_holdout as h

SEED = 11282357
PRIOR = "8dbc6dd9083a82c25123f937457bb1120d36d120797e223c334936db93fbd634"
PER_WINDOW = 10
COUNT = 120


def calendar(blocked: set[int], seed: int = SEED) -> list[int]:
    rng = np.random.default_rng(seed)
    first = h.hour(datetime(2026, 1, 6, tzinfo=UTC))
    end = h.hour(datetime(2026, 12, 16, tzinfo=UTC))
    eligible = defaultdict(list)
    for start in range(first, end - 2):
        if blocked.isdisjoint(range(start - 3, start + 6)):
            eligible[start // 24].append(start)
    if len(eligible) < COUNT:
        raise ValueError("Insufficient unseen dates")
    months = Counter()
    days = list(eligible)
    rng.shuffle(days)
    times = Counter()
    selected = []
    while days and len(selected) < COUNT:
        day = min(days, key=lambda d: months[h.stamp(d * 24).month])
        days.remove(day)
        choices = [u for u in eligible[day] if all(abs(u - t) >= 9 for t in selected)]
        rng.shuffle(choices)
        if choices:
            choice = min(choices, key=lambda t: times[t % 24])
            selected.append(choice)
            times[choice % 24] += 1
            months[h.stamp(choice).month] += 1
    if len(selected) != COUNT or len(months) != 12:
        raise ValueError("Insufficient separated dates")
    return sorted(selected)


def schedule(times: list[int]) -> list[dict]:
    rng = np.random.default_rng(SEED + 1)
    used = Counter()
    data = []
    for start in times:
        candidates = list(h.SITES)
        rng.shuffle(candidates)
        picked = []
        for name in sorted(candidates, key=used.__getitem__):
            if all(h.storm_spatial.separation(name, s) > 350 for s in picked):
                picked.append(name)
                used[name] += 1
                if len(picked) == PER_WINDOW:
                    break
        if len(picked) != PER_WINDOW:
            raise ValueError("Insufficient distinct locations")
        data.append(
            {"valid": start, "utc": h.stamp(start).isoformat(), "sites": picked}
        )
    if len(used) != len(h.SITES) or max(used.values()) - min(used.values()) > 2:
        raise ValueError("Unbalanced sample")
    return data


def make(folder: Path, earlier: Path, path: Path) -> None:
    blocked, hashes = h.exclusions(folder)
    if h.sha(earlier) != PRIOR:
        raise ValueError("Earlier sample changed")
    previous = json.loads(earlier.read_bytes())
    if previous["excluded"] != hashes:
        raise ValueError("Inconsistent exclusion calendars")
    for w in previous["design"]:
        blocked.update(range(w["valid"], w["valid"] + 3))
    times = calendar(blocked)
    record = {
        "seed": SEED,
        "excluded": dict(hashes, sequences=PRIOR),
        "buffer": 3,
        "hours": 3,
        "early_base": 4,
        "leads": [13, 24, 36, 48, 58],
        "design": schedule(times),
    }
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x") as f:
        json.dump(record, f, sort_keys=True, indent=1)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    make(a.prior, a.previous, a.output)
