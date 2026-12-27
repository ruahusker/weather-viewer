"""Blind two-arm scores for the late FART echo lifetime experiment.

Group each three-hour period across all forecast launches and sites. A
missing measurement does not enter a neighborhood, transition, or score.
The direction everywhere in this module is r29 then challenger.
"""

from __future__ import annotations

import numpy as np

from scripts.fart_moisture import late_decision as decision
from scripts.fart_moisture import metrics, placement, sequence_common, surface_scores

SPANS = ((0, 1), (1, 2), (0, 2))
FIELDS = ("site", "start", "base", "offset", "primary")


def metadata(row: dict) -> dict:
    offset = int(row["offset"])
    return {
        "site": str(row["name"]),
        "start": int(row["valid"]) - offset,
        "base": int(row["lead"]) - offset,
        "offset": offset,
        "primary": bool(row["primary"]),
    }


def check(row: dict, y: np.ndarray) -> None:
    maps = row["maps"]
    if (
        maps.shape != (2, 128, 128)
        or y.shape != maps.shape[1:]
        or row["support"].shape != y.shape
        or row["support"].dtype != bool
        or not np.isfinite(y).any()
        or np.any(np.isfinite(y) & ~row["support"])
        or not np.isfinite(maps).all()
        or not 13 <= row["lead"] <= 60
        or int(row["offset"]) not in range(3)
        or not 13 <= row["lead"] - row["offset"] <= 58
        or (row["lead"] <= 15 and not np.array_equal(maps[0], maps[1]))
        or not np.array_equal(maps[0] >= 35, maps[1] >= 35)
        or not np.array_equal(maps[0][maps[0] >= 35], maps[1][maps[1] >= 35])
    ):
        raise ValueError("Invalid forecast, measurement, or core")


def single(row: dict, y: np.ndarray) -> dict:
    check(row, y)
    maps = row["maps"]
    obs = metrics.Match(y, maps[0])
    scores = np.stack([obs.score(m) for m in maps])
    same = placement.matched(obs, maps)[0, 0]
    if not np.array_equal(scores[0, 2:], scores[1, 2:]):
        raise ValueError("Intensity scores changed")
    old, new = maps >= 20.0
    edits = []
    for change in (new & ~old, old & ~new):
        edits.append(
            [
                np.count_nonzero(change & obs.valid),
                np.count_nonzero(change & (y >= 20.0)),
            ]
        )
    return {
        **metadata(row),
        "scores": scores,
        "placed": same,
        "edits": np.array(edits),
        "system": metrics.largest_echo(y),
    }


def pair(a: dict, b: dict, first: np.ndarray, last: np.ndarray) -> dict:
    check(a, first)
    check(b, last)
    m = metadata(a)
    n = metadata(b)
    if (
        (m["offset"], n["offset"]) not in SPANS
        or any(m[k] != n[k] for k in FIELDS if k != "offset")
        or not np.array_equal(a["at"], b["at"])
        or not np.array_equal(a["support"], b["support"])
    ):
        raise ValueError("Transitions require one uninterrupted forecast")
    valid = np.isfinite(first) & np.isfinite(last)
    if not valid.any():
        raise ValueError("No common observations")
    p, q = a["maps"], b["maps"]
    common = sequence_common.compare(p, q, first, last, 20.0)[0]

    def totals(x: np.ndarray) -> np.ndarray:
        return np.count_nonzero(x, axis=(-1, -2))

    counts = []
    for initial in (False, True):
        event = valid & ((first >= 20.0) == initial) & ((last >= 20.0) != initial)
        forecast = valid & ((p >= 20.0) == initial) & ((q >= 20.0) != initial)
        counts.append(
            np.stack(
                [np.full(2, event.sum()), totals(forecast), totals(event & forecast)],
                -1,
            )
        )
    # The shared-hit denominator can change if a challenger removes echoes.
    # Also report both outcomes on a fixed set of previous r29 hits.
    fixed = valid & (p[0] >= 20.0) & (first >= 20.0)
    prior = []
    for keep in (False, True):
        mask = fixed & ((last >= 20.0) == keep)
        prior.append(np.r_[mask.sum(), totals(mask & (q >= 20.0))])
    return {
        **n,
        "span": n["offset"] - m["offset"],
        "common": common,
        "transitions": np.stack(counts, 1),
        "fixed": np.stack(prior),
    }


def pack(rows: list[dict], prefix: str = "") -> dict:
    if not rows:
        raise ValueError("No measured scans")
    return {prefix + k: np.stack([r[k] for r in rows]) for k in rows[0]}


def combine(data: dict, which: np.ndarray, prefix: str, draws: int):
    blocks, multiplicity = surface_scores.records(
        data[prefix + "start"][which], draws=draws
    )

    def totals(key: str) -> np.ndarray:
        return decision.combine(data[prefix + key][which], blocks, multiplicity)

    return totals, multiplicity.shape[1]


def timing(totals) -> dict:
    tracked = totals("common")
    transition = totals("transitions")
    result = decision.rates(transition, tracked)

    def separation(counts: np.ndarray) -> dict:
        stale, stay = (
            metrics.ratio(a[:, 1:], a[:, :1]) for a in counts[:, :2].transpose(1, 0, 2)
        )
        return decision.paired(stay - stale)

    result["separation"] = separation(tracked)
    fixed = totals("fixed")
    result["reference_hits"] = {"separation": separation(fixed)}
    for j, name in enumerate(("stale", "retained")):
        v = fixed[:, j]
        result["reference_hits"][name] = {
            **decision.paired(metrics.ratio(v[:, 1:], v[:, :1])),
            "eligible": int(v[0, 0]),
        }
    return result


def group(data: dict, ok: np.ndarray, pairs: np.ndarray, draws: int) -> dict:
    if not ok.any() or not pairs.any():
        raise ValueError("Empty comparison group")
    total, blocks = combine(data, ok, "", draws)
    scores = total("scores")
    same = total("placed")
    summary = {
        "frames": int(ok.sum()),
        "weeks": blocks,
        "sites": len(np.unique(data["site"][ok])),
        "windows": len(np.unique(data["start"][ok])),
        "thresholds": {
            str(int(level)): decision.measures(scores[:, :, j])
            for j, level in enumerate(metrics.LEVELS)
        },
        "equal_area20": {
            **decision.paired(placement.compute(same)),
            "pairs": int(np.count_nonzero(data["placed"][ok, 0])),
            "cells_per_method": int(same[0, 0]),
        },
        "added_removed": total("edits")[0].astype(int).tolist(),
    }
    for span, key in ((1, "movement20"), (2, "two_hour20")):
        select = pairs & (data["pair_span"] == span)
        pool, _ = combine(data, select, "pair_", draws)
        summary[key] = {**timing(pool), "pairs": int(select.sum())}
    return summary


def card(
    data: dict, primary: bool = True, independent: bool = False, draws: int = 8000
) -> dict:
    if independent and draws != decision.DRAWS:
        raise ValueError("Paired-week draw count changed")
    selected = data["primary"] == primary
    transitions = data["pair_primary"] == primary
    h = data["base"]
    p = data["pair_base"]
    early = group(data, selected & (h < 36), transitions & (p < 36), draws)
    late = group(data, selected & (h >= 36), transitions & (p >= 36), draws)
    screen = decision.screen(late, early, 3.0, independent)
    checks = screen["checks"]
    flow = late["two_hour20"]
    for k, sign in (("stale", 1), ("retained", -1)):
        delta = flow[k]["change"]
        checks["two_hour_" + k] = delta is not None and sign * delta <= 0.010
    # A larger area can increase both retention and stale returns. Demand
    # a gain in discrimination, and at least one better change score.
    deltas = [late[k]["separation"]["change"] for k in ("movement20", "two_hour20")]
    change = [
        late[k][q]["change"]
        for k in ("movement20", "two_hour20")
        for q in ("onset_csi", "exit_csi")
    ]
    checks["separates_continuing_and_clearing"] = (
        all(d is not None for d in deltas) and sum(deltas) > 0.0
    )
    checks["development_or_exit"] = any(v is not None and v > 0 for v in change)
    screen["failed"] = [k for k, v in checks.items() if not v]
    if screen["failed"]:
        screen["decision"] = "hold"
    if not primary:
        screen["decision"] = "transfer diagnostic"
    return {"late": late, "earlier": early, "summary": screen}


def detail(data: dict, draws: int = 8000) -> dict:
    return {
        str(h): group(data, data["base"] == h, data["pair_base"] == h, draws)
        for h in np.unique(data["base"][data["primary"]])
    }
