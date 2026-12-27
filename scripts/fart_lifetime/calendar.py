"""Reserve new 3-hour NEXRAD sequences using times and site coordinates only.

In the 2026 test exclude all outcome hours used in the earlier campaigns
and protect extra space around the previous radars. Each day has the five
fixed windows and two rotating windows to cover intervening hours.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.fart_moisture import storm_holdout as old
from scripts.fart_moisture.storm_holdout import sha

LOG = logging.getLogger(__name__)
SEED = 719964
PRIMARY = (13, 24, 36, 48, 58)
GAPS = (
    (16, 17, 18, 19, 20, 21, 27, 28, 29, 30, 31, 32, 33),
    (39, 40, 41, 42, 43, 44, 45, 51, 52, 53, 54, 55),
)
SPACING = 320
PAD = 2
LOCAL = 6
SIZE = 160
SITES = 12
HOURS = 3
MIN_HOURS = 12
OLD = 2042


def prior(folder: Path) -> tuple[dict[int, set], dict]:
    """Use old schedules, including unavailable radar observations, never field data."""
    from scripts.fart_moisture import following_dates, following_inputs

    times, hashes = old.exclusions(folder / "v1")
    groups = defaultdict(set)
    for g in ("main", "replication"):
        for j in json.loads((folder / "v1" / (g + ".json")).read_bytes())["cases"]:
            if j["year"] == 2026:
                groups[j["valid"]].update(s["site"] for s in j["sites"])
    audit = old.storm_archive.ROOT / "storm_growth" / "echo-audit-v1" / "roster.json"
    for date, launch, lead, sites in json.loads(audit.read_bytes()):
        t = old.hour(datetime.fromisoformat(date).replace(tzinfo=UTC)) + launch + lead
        groups[t].update(sites)
    if set(groups) != times:
        raise ValueError("Different previous times")
    for name, lock in (
        ("independent", following_dates.PRIOR),
        ("following", following_inputs.CALENDAR),
    ):
        path = folder / name / "design.json"
        if sha(path) != lock:
            raise ValueError("Unrecognized calendar")
        hashes[name] = lock
        for w in json.loads(path.read_bytes())["design"]:
            for j in range(3):
                groups[w["valid"] + j].update(w["sites"])
    if len(groups) != OLD:
        raise ValueError("Calendar changed")
    return dict(groups), hashes


@lru_cache(None)
def nearby(site: str) -> set[str]:
    return {s for s in old.SITES if old.storm_spatial.separation(site, s) < SPACING}


def avoid(groups: dict[int, set], start: int) -> set[str]:
    earlier = set().union(
        *(groups.get(t, set()) for t in range(start - LOCAL, start + HOURS + LOCAL))
    )
    return set().union(*(nearby(s) for s in earlier))


def sites(
    start: int, groups: dict[int, set], used: Counter, rng: np.random.Generator
) -> list[str]:
    taken = avoid(groups, start)
    result = []
    options = sorted(set(old.SITES) - taken)
    rng.shuffle(options)
    for s in sorted(options, key=used.__getitem__):
        if s not in taken:
            result.append(s)
            taken.update(nearby(s))
            if len(result) == SITES:
                break
    return result


def schedule(groups: dict[int, set]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    calendar = defaultdict(list)
    for t in range(
        old.hour(datetime(2026, 1, 6, tzinfo=UTC)),
        old.hour(datetime(2026, 12, 16, tzinfo=UTC)) - 2,
    ):
        if all(h not in groups for h in range(t - PAD, t + HOURS + PAD)):
            calendar[t // 24].append(t)
    month_counts = Counter()
    hour_counts = Counter()
    use = Counter()
    days = sorted(calendar)
    rng.shuffle(days)
    result = []
    while days and len(result) < SIZE:
        day = min(days, key=lambda d: month_counts[old.stamp(d * 24).month])
        days.remove(day)
        slots = [
            t
            for t in calendar[day]
            if all(abs(t - e["valid"]) >= MIN_HOURS for e in result)
        ]
        rng.shuffle(slots)
        for t in sorted(
            slots, key=lambda j: (hour_counts[j % 24], len(avoid(groups, j)))
        ):
            chosen = sites(t, groups, use, rng)
            if len(chosen) != SITES:
                continue
            use.update(chosen)
            hour_counts[t % 24] += 1
            month_counts[old.stamp(t).month] += 1
            result.append(
                {"valid": t, "utc": old.stamp(t).isoformat(), "sites": chosen}
            )
            break
    if len(result) != SIZE or len(use) != len(old.SITES) or len(month_counts) != 12:
        raise ValueError(
            f"Incomplete schedule {len(result)} windows {len(use)} radars {len(month_counts)} months"
        )
    for group in GAPS:
        offsets = np.resize(np.array(group), SIZE)
        rng.shuffle(offsets)
        for w, j in zip(result, offsets, strict=True):
            w.setdefault("additional", []).append(int(j))
    return sorted(result, key=lambda r: r["valid"])


def validate(records: list[dict], blocked: dict[int, set] | None = None) -> None:
    times = set()
    all_sites = Counter()
    count = Counter()
    for r in records:
        t = r["valid"]
        if (
            not 2026 == old.stamp(t).year
            or old.stamp(t).isoformat() != r["utc"]
            or any(abs(t - j) < MIN_HOURS or t // 24 == j // 24 for j in times)
        ):
            raise ValueError("Invalid or repeated time")
        times.add(t)
        a = r["sites"]
        if (
            len(a) != SITES
            or not set(a) <= set(old.SITES)
            or any(s in nearby(q) for i, q in enumerate(a) for s in a[:i])
        ):
            raise ValueError("Missing, unknown or nearby sites")
        if blocked is not None and (
            any(j in blocked for j in range(t - PAD, t + HOURS + PAD))
            or avoid(blocked, t).intersection(a)
        ):
            raise ValueError("Old outcome too close")
        all_sites.update(a)
        if len(r["additional"]) != 2 or any(
            k not in choices for k, choices in zip(r["additional"], GAPS, strict=True)
        ):
            raise ValueError("Invalid secondary forecast hours")
        hours = [h + off for h in (*PRIMARY, *r["additional"]) for off in range(HOURS)]
        if len(set(hours)) != 21:
            raise ValueError("Duplicate forecast hours")
        count.update(hours)
    if (
        len(times) != SIZE
        or set(count) != set(range(13, 61))
        or set(all_sites) != set(old.SITES)
    ):
        raise ValueError("Incomplete roster")


def create(folder: Path, dest: Path) -> None:
    blocked, hashes = prior(folder)
    data = schedule(blocked)
    validate(data, blocked)
    roster = {
        "seed": SEED,
        "excluded": hashes,
        "blocked_hours": len(blocked),
        "primary": list(PRIMARY),
        "hours": HOURS,
        "minimum_separation_km": SPACING,
        "excluded_neighbor_hours": LOCAL,
        "excluded_hours": PAD,
        "design": data,
    }
    text = json.dumps(roster, indent=1, sort_keys=True) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with dest.open("x") as f:
            f.write(text)
    if dest.read_text() != text:
        raise ValueError("Cannot change reserved roster")
    used = Counter(s for w in data for s in w["sites"])
    LOG.info(
        "Saved %d dates, %d scans, %d sites (%d to %d), %s",
        len(data),
        SIZE * SITES * HOURS,
        len(used),
        min(used.values()),
        max(used.values()),
        sha(dest),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    create(a.folder, a.dest)
