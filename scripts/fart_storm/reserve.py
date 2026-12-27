"""Propose new 2026 launch dates without reading any previous radar values or scores."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains.observations import hour, instant
from scripts.fart_analysis.calendar import digest, issues
from scripts.fart_lifetime import calendar as past
from scripts.fart_storm import cases

LOG = logging.getLogger(__name__)
LATE = "84ee02a963b0f4cc0e4e3f505c7addd75c15a38f5f9cebde6331a541087efa1c"
SHORT = "7ebbffbd748c6e942a6dc9c0f3346551f7b911de7abafa0446465dba2cb3ac54"
START = hour(datetime(2026, 1, 4, tzinfo=UTC))
END = hour(datetime(2026, 12, 14, tzinfo=UTC))
OFFSETS = (2, 6, 14, 18)


def exclusions(root: Path) -> dict[int, set[str]]:
    """Include unsuccessful measurements as well as every previous requested time."""
    folder = root.parent
    roster = root / "storm/rosters"
    plan = root / "radar-plan.json"
    short = roster / "short.json"
    if digest(plan) != LATE or digest(short) != SHORT:
        raise ValueError("Missing experiment roster")
    data = json.loads(plan.read_bytes())
    times = defaultdict(set)
    for name, pin in data["prior"].items():
        if name == "audit":
            path = roster / "audit.json"
        elif name in ("main", "replication"):
            path = folder / "v1" / f"{name}.json"
        else:
            path = (
                folder
                / ("lifetime/sample" if name == "lifetime" else name)
                / "design.json"
            )
        if digest(path) != pin:
            raise ValueError("Changed earlier calendar")
        rows = json.loads(path.read_bytes())
        if name == "audit":
            for day, t, h, ss in rows:
                times[
                    hour(datetime.fromisoformat(day).replace(tzinfo=UTC)) + t + h
                ].update(ss)
        elif name in ("main", "replication"):
            for e in rows["cases"]:
                if e["year"] == 2026:
                    times[e["valid"]].update(s["site"] for s in e["sites"])
        else:
            for e in rows["design"]:
                for j in range(3):
                    times[e["valid"] + j].update(e["sites"])
    if len(times) != 2522:
        raise ValueError("Prior calendars incomplete")
    for e in data["jobs"]:
        for j in range(3):
            times[e["start"] + j].update(e["sites"])
    for keys in json.loads(short.read_bytes())["jobs"].values():
        for t, h, site in keys:
            times[t + h].add(site)
    if set().union(*times.values()) - set(past.old.SITES):
        raise ValueError("Unexpected previous site")
    return dict(times)


def choices(blocked: dict, pad: int = 2) -> dict:
    allowed = {}
    for start in range(START, END + 61):
        if not any(i in blocked for i in range(start - pad, start + 3 + pad)):
            removed = past.avoid(blocked, start)
            if len(removed) < len(past.old.SITES) - 23:
                try:
                    cases.expand_sites(
                        [],
                        Counter(),
                        np.random.default_rng(start),
                        excluded=frozenset(removed),
                    )
                except ValueError:
                    continue
                allowed[start] = frozenset(removed)
    return allowed


def windows(
    t: int,
    allowed: dict,
    blocked: dict,
    used: Counter,
    rng: np.random.Generator,
    total: int = 7,
) -> tuple:
    """Select from non-overlapping triplets with at least four late windows."""
    bands = [[h for h in range(a, b + 1) if h + t in allowed] for a, b in cases.BANDS]
    if any(not b for b in bands):
        return ()
    # Keep the least represented valid leads, prefer larger gaps to previous experiments.
    states = {0: (0.0, ())}
    for band in bands:
        local = {1: [], 2: [], 3: []}
        cost = {
            h: sum(used[h + j] for j in range(3))
            + 0.4 * sum(i in blocked for i in range(t + h - 2, t + h + 5))
            + len(allowed[t + h]) * 0.006
            + rng.random() * 0.3
            for h in band
        }
        for i, h in enumerate(band):
            local[1].append((cost[h], (h,)))
            for j, k in enumerate(band[i + 1 :], i + 1):
                if k - h < 3:
                    continue
                local[2].append((cost[h] + cost[k], (h, k)))
                for p in band[j + 1 :]:
                    if p - k >= 3:
                        local[3].append((cost[h] + cost[k] + cost[p], (h, k, p)))
        new = {}
        for n, (score, prior) in states.items():
            for m, opts in local.items():
                if not opts or n + m > total or (band[0] <= 33 and n + m > 3):
                    continue
                extra, hs = min(opts)
                candidate = (score + extra + float(m == 3), prior + hs)
                new[n + m] = min(candidate, new.get(n + m, candidate))
        states = new
    return states.get(total, ())


def schedule(root: Path, size: int = 30) -> tuple[list, dict]:
    blocked = exclusions(root)
    allowed = choices(blocked, 0)
    seed = cases.SEED + 2026
    rng = np.random.default_rng(seed)
    previous = set(issues(2026).tolist())
    pool = [
        d + x
        for d in range(START, END, 24)
        for x in OFFSETS
        if d + x not in previous and windows(d + x, allowed, blocked, Counter(), rng)
    ]
    months = {t: instant(t).month for t in pool}
    # One launch per seven days, across seasons. No date selection based on precipitation.
    for _ in range(500):
        usage = Counter()
        candidates = pool.copy()
        selected = []
        while candidates and len(selected) < size:
            rng.shuffle(candidates)
            t = min(candidates, key=lambda i: usage[months[i]])
            selected.append(t)
            usage[months[t]] += 1
            candidates = [
                i for i in candidates if abs(t - i) >= 168 and usage[months[i]] < 3
            ]
        if len(selected) == size and len(usage) == 12 and min(usage.values()) >= 1:
            break
    else:
        raise ValueError("Insufficient launches")
    sites = Counter()
    leads = Counter()
    records = []
    for t in selected:
        _, slots = windows(t, allowed, blocked, leads, rng)
        for h in slots:
            for _ in range(12):
                try:
                    names = cases.expand_sites([], sites, rng, excluded=allowed[t + h])
                    break
                except ValueError:
                    continue
            else:
                names = cases.expand_sites(
                    [], Counter(), np.random.default_rng(t + h), excluded=allowed[t + h]
                )
                sites.update(names)
            leads.update(range(h, h + 3))
            records.append({"issue": t, "lead": h, "sites": names})
    if set(leads) != set(range(13, 61)) or set(sites) != set(past.old.SITES):
        raise ValueError(f"Incomplete sampling {sorted(leads)}, {len(sites)} sites")
    rows = sorted(records, key=lambda e: (e["issue"], e["lead"]))
    seen = set()
    for row in rows:
        start = row["issue"] + row["lead"]
        if past.avoid(blocked, start).intersection(row["sites"]):
            raise ValueError("Overlapping radar neighborhood")
        for i in range(start, start + 3):
            if i in blocked or i in seen:
                raise ValueError("Repeated weather")
            seen.add(i)
    return rows, {
        "late": LATE,
        "short": SHORT,
        "excluded_hours": len(blocked),
        "hours": len(seen),
        "exclusion_radius_km": 320,
        "exclusion_hours": 6,
        "months": dict(usage),
        "leads": dict(leads),
        "seed": seed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    result, prior = schedule(a.root)
    LOG.info(
        "Reserve calendar %s, %d windows",
        cases.save(a.root, "reserve", result, prior),
        len(result),
    )
