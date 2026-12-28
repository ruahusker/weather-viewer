"""Recount the 2025 displacement study and write an auditable aggregate report.

All confidence intervals resample whole launches. No candidate selection
or inference on untouched weather. Run this on either host with the small
per-launch result files and original case roster, without the raw fields.
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

from pipeline.plains.observations import instant
from scripts.fart_analysis.calendar import digest
from scripts.fart_storm import archive, cases, clock_replay, placement_run
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
PINS = {
    "position": "53e33ed9a4bee15336b888ee57e45aea398eeb79f6e76365f20f0bfe24f87af4",
    "phase": "68723be99f0b41767878fdb5ba1e885e7f28274e4b3773e2ef95fe99532bc0d1",
    "motion": "cb2765272d3f85d96534723cc2e9ced43cf65fde0887ba0289d23eada2ca680e",
    "steering_score": "8f370d03869e6f706e48d717db4ef19974ddeb139b6f1da8b7ba69074a4caae7",
    "upstream": "4918ee8dbde4b89429f8dae1053343631da472688961d8d90addcf4e95f899a4",
    "gauge": "d5408fcebf7329819e5097a380f3af37507850e2bfbee7c3f85750b9a8f0295d",
    "texture_score": "70dd4cbc572c5d7164f251db72009d6b1af58b81f0b8e0fc8a0451c0a0b50c3a",
}
RECOUNT = "de28893468bd0c87aff89204f66efd400c93c02edeabf77d64575d954ff5e332"
SOURCES = {
    "position": "placement_run",
    "motion": "motion_check",
    "gauge": "gauge_check",
}
BANDS = ((13, 23), (24, 35), (36, 47), (48, 60))
DRAWS = 8000
SEED = 12282026


@lru_cache(maxsize=32)
def weights(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + n)
    return rng.multinomial(n, np.full(n, 1 / n), DRAWS)


def frac(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=np.asarray(b) > 0,
    )


def interval(values: np.ndarray) -> list:
    """First row is the estimate. Exclude undefined bootstrap draws only."""
    return [values[0], *np.nanquantile(values[1:], [0.025, 0.975], axis=0)]


def sums(a: np.ndarray) -> np.ndarray:
    data = np.asarray(a, dtype="d")
    return np.vstack(
        [data.sum(axis=0, keepdims=True), np.tensordot(weights(len(a)), data, axes=1)]
    )


def share(x: np.ndarray, n: np.ndarray) -> list:
    a = sums(np.column_stack([x, n]))
    return interval(frac(a[:, 0], a[:, 1]))


def paired(v: np.ndarray, base: int = 0) -> dict:
    """Paired ratios of sums, and their changes relative to the baseline."""
    z = sums(v)
    r = frac(z[..., 0], z[..., 1])
    return {"value": r[0], "delta95": interval(r - r[:, base : base + 1])}


def best(p: np.ndarray) -> int:
    """Use first maximum, so a tie on a spatial curve prefers smaller shifts."""
    score = frac(p[:, 0], p[:, 1])
    return int(np.nanargmax(score)) if np.isfinite(score).any() else 0


def transfer(a: np.ndarray, b: np.ndarray) -> dict:
    k = best(a.sum(0))
    return {"selected": d.POSITIONS[k], "test": paired(b[:, [0, k], :2])}


def leave_out(a: np.ndarray) -> dict:
    indices = [best(a.sum(0) - z) for z in a]
    actual = a[np.arange(len(a)), indices]
    totals = np.stack([a[:, 0].sum(0), actual.sum(0)])
    return {
        "offsets": [d.POSITIONS[k] for k in indices],
        "score": frac(totals[:, 0], totals[:, 1]),
    }


def load(folder: Path, keys: list, field: str, role: str = "") -> tuple:
    path = folder / field
    rec = archive.read(path / "receipt.json", PINS[field])
    method = archive.read(path / "method.json", rec["method"])
    source = Path(__file__).with_name(SOURCES.get(field, field) + ".py")
    if method["plan"] != clock_replay.PLAN or digest(source) != method["code"]:
        raise ValueError("Wrong calendar or score code")
    bundle = {}
    for t in keys:
        file = path / f"{role + '-' if role else ''}{t}.npz"
        if (
            file.is_symlink()
            or digest(file) != rec["files"][file.name if role else str(t)]
        ):
            raise ValueError(f"Changed scores for {field}")
        with np.load(file, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != rec["method"]
                or (role and str(z["role"]) != role)
            ):
                raise ValueError("Unmatched issue")
            bundle[t] = {
                k: z[k] for k in z.files if k not in ("role", "issue", "method")
            }
    return bundle, method


def assemble(root: Path) -> tuple:
    info = cases.load(root, "fit", clock_replay.PLAN)
    ticks = cases.launches(info)
    pilot = [ticks[i - 1] for i in placement_run.GROUP]
    parent = clock_replay.path(root).parent
    data, meta = {}, {}
    for field in PINS:
        if field == "position":
            data["base"], meta[field] = load(parent, ticks, field, "base")
            data["maps"], _ = load(parent, pilot, field, "maps")
        else:
            data[field], meta[field] = load(parent, ticks, field)
    if meta["position"]["algorithm"] != digest(Path(d.__file__)) or not np.array_equal(
        meta["position"]["positions"], d.POSITIONS
    ):
        raise ValueError("Different shift convention")
    old = parent.parent / "products/check12/verification"
    rec = archive.read(old / "recount.json", RECOUNT)
    if rec["report"] != placement_run.PILOT:
        raise ValueError("Different pilot")
    data["overlap"] = {}
    for t in ticks:
        b = data["base"][t]
        totals = b["scores"][:, 1].sum(0)
        for field in ("texture_score", "steering_score"):
            z = data[field][t]
            use = b["k"] > 0 if field == "steering_score" else b["k"] >= 0
            ref = z["scores"][:, 0, 1] if field == "steering_score" else z["original"]
            if not np.allclose(
                b["scores"][use, 1], ref, rtol=0, atol=1.0e-9
            ) or not all(
                np.array_equal(z[key], b[key][use]) for key in ("row", "k", "lead")
            ):
                raise ValueError("Changed baseline in velocity check")
        z = data["upstream"][t]
        if not np.allclose(z["scores"][:, 0, 0].sum(0), totals, rtol=0, atol=1.0e-8):
            raise ValueError("Changed coverage in ranking check")
        for limit in (1, 3, 6):
            z = data["phase"][t]
            prefix = f"r{limit}_"
            idx = 3 * b["row"] + b["k"]
            numbers = 3 * z[prefix + "row"] + z[prefix + "k"]
            indices = np.searchsorted(idx, numbers)
            if (
                not np.array_equal(idx[indices], numbers)
                or not np.array_equal(z[prefix + "lead"], b["lead"][indices])
                or not np.allclose(
                    z[prefix + "scores"][:, limit],
                    b["scores"][indices, 1],
                    rtol=0,
                    atol=1.0e-9,
                )
                or np.any(
                    z[prefix + "opportunity"][:, -1, -1]
                    > b["near"][indices, 0, :, -1].sum(1)
                )
            ):
                raise ValueError("Different time-zero support")
            if limit > 1 and not np.allclose(
                z[prefix + "shift"][:, limit // 3],
                b["angles"][indices],
                rtol=0,
                atol=1.0e-9,
            ):
                raise ValueError("Different spatial sample at time zero")
        if t in pilot:
            m = data["maps"][t]
            for key in ("row", "k", "lead", "site", "largest"):
                if not np.array_equal(b[key], m[key]):
                    raise ValueError("Unmatched network rows")
            if not np.array_equal(b["scores"][:, 2], m["scores"][:, 2]):
                raise ValueError("Different 35 dBZ decisions")
        _, h, _ = archive.order(info, t)
        # Distinct windows can coincide for an hour, even with different sites.
        leading, counts = np.unique(
            (h[:, None] + np.arange(3)).ravel(), return_counts=True
        )
        data["overlap"][t] = leading[counts > cases.COUNT]
    for section, lo, hi in (("earlier", 13, 35), ("late", 36, 60)):
        for i, role in enumerate(("base", "maps")):
            s = collect(data[role], pilot, "scores", lo, hi)[:, 1].sum(0)
            expected = rec[section]
            if (
                s[0] != expected["cells"]
                or s[1] != expected["observed"]
                or s[3] != expected["hits"][i]
                or s[2] - s[3] != expected["false"][i]
                or abs(s[4] / s[5] - expected["fss33"][i]) > 1.0e-10
            ):
                raise ValueError("Pilot recount failed")
    return data, meta, ticks, pilot


def collect(
    inputs: dict,
    seq: list,
    name: str,
    lo: int = 36,
    hi: int = 60,
    lead: str = "lead",
    narrow: str = "",
    exclude: dict | None = None,
) -> np.ndarray:
    result = []
    for t in seq:
        z = inputs[t]
        h = z[lead]
        use = (h >= lo) & (h <= hi)
        if narrow == "large":
            use &= z["largest"] >= 121
        if exclude is not None:
            use &= ~np.isin(h, exclude[t])
        result.append(z[name][use].sum(0))
    return np.array(result)


def summary(
    inputs: dict,
    seq: list,
    lo: int = 36,
    hi: int = 60,
    narrow: str = "",
    exclude: dict | None = None,
) -> dict:
    def get(key: str) -> np.ndarray:
        return collect(inputs, seq, key, lo, hi, narrow=narrow, exclude=exclude)

    scores, near, features = get("scores"), get("near"), get("centers")
    s = scores.sum(0)
    a = near.sum(2)
    obs = scores[:, 1, 1]
    shapes = get("angles")
    curve = shapes.sum(0)
    selected = best(curve)
    n = 0
    active = np.zeros(3, dtype=int)
    sites = set()
    for t in seq:
        z = inputs[t]
        mask = (z["lead"] >= lo) & (z["lead"] <= hi)
        if narrow == "large":
            mask &= z["largest"] >= 121
        if exclude is not None:
            mask &= ~np.isin(z["lead"], exclude[t])
        yes = z["scores"][mask, 1, 1] > 0
        n += int(mask.sum())
        sites.update(z["site"][mask])
        active += np.array(
            [
                yes.sum(),
                (yes & (z["near"][mask, 0, :, -1].sum(1) > 0)).sum(),
                (yes & (z["scores"][mask, 1, 2] > 0)).sum(),
            ]
        )
    return {
        "scans": n,
        "sites": len(sites),
        "wet_scans": active[0],
        "wet_empty_tile": active[1],
        "wet_both_measured": active[2],
        "counts": s[:, :4].astype(int),
        "fss": frac(s[:, 4], s[:, 5]),
        "score_terms": s[:, 4:],
        "distance": a.sum(0),
        "zone": get("zones").sum(0),
        "blocked95": share(get("zones")[:, 0, 1], obs),
        "impossible95": share(get("zones")[:, :2, 1].sum(1), obs),
        "empty_tile95": share(a[:, 0, -1], obs),
        "within33_95": share(a[:, 0, :3].sum(1), obs),
        "exact95": share(scores[:, 1, 3], obs),
        "shift_windows": int(get("windows").sum()),
        "shift_fss": frac(curve[:, 0], curve[:, 1]),
        "spatial_pattern": frac(curve[:, 2], curve[:, 3]),
        "best": d.POSITIONS[selected],
        "features": features.sum(0),
        "feature_mean_km95": share(features[:, 0, 5], features[:, 0, 2]),
        "east95": share(features[:, 0, 3], features[:, 0, 2]),
        "north95": share(features[:, 0, 4], features[:, 0, 2]),
    }


def timing(data: dict, seq: list, radius: int = 6, lo: int = 36, hi: int = 60) -> dict:
    p = data["phase"]
    prefix = f"r{radius}_"

    def gather(k: str) -> np.ndarray:
        return collect(p, seq, prefix + k, lo, hi, lead=prefix + "lead")

    scores = gather("scores")
    op = gather("opportunity")
    gate = gather("support")
    n = scores[:, radius, 1]
    missing = n - op[:, -1, 0]
    count = np.array(
        [
            np.count_nonzero(
                (p[t][prefix + "lead"] >= lo) & (p[t][prefix + "lead"] <= hi)
            )
            for t in seq
        ]
    )
    out = {
        "scans": int(count.sum()),
        "dates": int((count > 0).sum()),
        "counts": scores.sum(0)[:, :4].astype(int),
        "offsets": list(range(-radius, radius + 1)),
        "fss": paired(scores[:, :, 4:], radius),
        "when": op.sum(0),
        "support": gate.sum(0),
        "absent33_95": share(op[:, 1, -1], n),
        "always_empty95": share(op[:, -1, -1], n),
        "still_missing95": share(op[:, -1, -1], missing),
        "blocked95": share(gate[:, 0, -1], n),
    }
    if radius > 1:
        x = gather("shift").sum(0)
        q = frac(x[..., 0], x[..., 1])
        j, k = np.unravel_index(np.argmax(q), q.shape)
        # A conditional check on large scenes with any 33 km match anywhere
        # in the symmetric window. Never select on only the on-time result.
        matched = []
        n_matched = 0
        for t in seq:
            z = p[t]
            h = z[prefix + "lead"]
            near = z[prefix + "opportunity"][:, 1, :4].sum(1) > 0
            use = near & (z[prefix + "system"] >= 121) & (h >= lo) & (h <= hi)
            matched.append(z[prefix + "scores"][use, :, 4:].sum(0))
            n_matched += int(use.sum())
        out.update(
            best_joint=[3 * j - radius, *d.POSITIONS[k], q[j, k]],
            fixed=q[radius // 3, 0],
            nearby_large_scans=n_matched,
            nearby_large=paired(np.stack(matched), radius),
            late_only_share95=share(op[:, 1, 2], op[:, 1, 1] + op[:, 1, 2]),
            dates_more_late=int((op[:, 1, 2] > op[:, 1, 1]).sum()),
        )
    else:
        out["reverse"] = paired(
            collect(data["base"], seq, "short", lo, hi, "mid")[:, 1, :, 4:], 1
        )
        if all(t in data["maps"] for t in seq):
            out["network"] = paired(gather("candidate_scores")[:, :, 4:], 1)
            out["network_reverse"] = paired(
                collect(data["maps"], seq, "short", lo, hi, "mid")[:, 1, :, 4:], 1
            )
    return out


def moving(
    data: dict,
    seq: list,
    field: int = 1,
    minimum: int = 121,
    colocated: bool = True,
    lo: int = 36,
    hi: int = 60,
) -> dict:
    rows = []
    daily = []
    transitions = []
    for t in seq:
        z = data["motion"][t]
        use = (z["lead"] >= lo) & (z["lead"] <= hi)
        events = z["events"][:, field - 1]
        transitions.append(
            np.stack([events[use & (z["gap"] == i)].sum(0) for i in (1, 2)])
        )
        v = z["motion"][:, [0, field]]
        keep = (
            use
            & (z["gap"] == 1)
            & (v[:, :, :2].min((1, 2)) >= minimum)
            & (v[:, :, 6].min(1) >= 0.3)
            & (v[:, :, 7].max(1) == 0)
        )
        if colocated:
            f = z["overlap"][:, field - 1]
            keep &= frac(f[:, :, 4], f[:, :, 5]).min(1) >= 0.1
        a = v[keep, :, 4]
        rows.append(a)
        daily.append(
            [len(a), np.count_nonzero(a[:, 1] < a[:, 0]), (a[:, 1] - a[:, 0]).sum()]
        )
    n, slower, diff = np.asarray(daily).T
    speeds = np.concatenate(rows)
    return {
        "pairs": len(speeds),
        "dates": int((n > 0).sum()),
        "slower": int(slower.sum()),
        "slower95": share(slower, n),
        "mean_delta95": share(diff, n),
        "median": np.median(speeds, 0),
        "median_delta": np.median(speeds[:, 1] - speeds[:, 0]),
        "flow": np.sum(transitions, axis=0),
    }


def velocity(data: dict, seq: list, lo: int = 36, hi: int = 60) -> dict:
    inputs = data["steering_score"]

    def values(name: str) -> np.ndarray:
        return collect(inputs, seq, name, lo, hi)

    scores = values("scores")
    times = []
    for k in (1, 2):
        b = []
        for t in seq:
            z = inputs[t]
            use = (z["lead"] >= lo) & (z["lead"] <= hi) & (z["k"] == k)
            b.append(z["scores"][use, :, 1].sum(0))
        times.append(paired(np.stack(b)[:, :, 4:]))
    moves = np.concatenate(
        [
            inputs[t]["moves"][(inputs[t]["lead"] >= lo) & (inputs[t]["lead"] <= hi)]
            for t in seq
        ]
    )
    # The fixed-pattern negative control is never a constraint on eligibility.
    keep = (
        (moves[:, :5, :2].min((1, 2)) >= 121)
        & (moves[:, :5, 6].min(1) >= 0.3)
        & (moves[:, :5, 7].max(1) == 0)
    )
    vectors = moves[keep, :, 2:4]
    return {
        "frames": len(keep),
        "fss": paired(scores[:, :, 1, 4:]),
        "by_step": times,
        "changes": values("changes").sum(0),
        "counts": scores.sum(0)[:, :, :4].astype(int),
        "clip": values("clip").sum(0) / len(keep),
        "current_motion_sample": int(keep.sum()),
        "speed": np.nanmedian(moves[keep, :, 4], 0),
        "vector_error": np.nanmedian(
            np.linalg.norm(vectors - vectors[:, :1], axis=-1), axis=0
        ),
        "downstream": values("downstream").sum(0),
        "events": values("events").sum(0),
    }


def ranking(data: dict, seq: list, lo: int = 36, hi: int = 60) -> dict:
    inputs = data["upstream"]
    size = 7 if all(t in data["maps"] for t in seq) else 6
    areas = []
    blocked = []
    for t in seq:
        z = inputs[t]
        use = (z["lead"] >= lo) & (z["lead"] <= hi)
        areas.append(z["scores"][use, :, :size].sum(0))
        blocked.append(z["blocked_hits"][use, :, :size].sum(0))
    cells = np.stack(areas)
    n = cells[:, 0, 0, 3]
    expected = collect(inputs, seq, "expected", lo, hi)
    return {
        "counts": cells.sum(0)[:, :, :4].astype(int),
        "blocked_hits": np.sum(blocked, 0),
        "random": expected.sum(0),
        "days_above_site_random": int((n > expected[:, 0]).sum()),
        "share_beyond_site95": share(n - expected[:, 0], n),
        "fss": [paired(a[:, :, 4:]) for a in cells.transpose(1, 0, 2, 3)],
        "pop": collect(inputs, seq, "pop", lo, hi).sum(0),
        "rate": collect(inputs, seq, "rate", lo, hi).sum(0),
    }


def gauges(data: dict, seq: list, lo: int = 36, hi: int = 60) -> dict:
    items = []
    days = []
    for t in seq:
        a = data["gauge"][t]["gauges"]
        valid = a[(a[:, 3] >= lo) & (a[:, 3] <= hi)]
        items.append(valid)
        days.extend([t] * len(valid))
    a = np.concatenate(items)
    if len(np.unique(a[:, :2], axis=0)) != len(a):
        raise ValueError("Repeated station and time")
    (
        _,
        station,
        _,
        _,
        _,
        inch,
        after,
        obs,
        x,
        zone,
        local,
        _,
        near,
        tile,
        pop,
        rate,
        direct,
        _net,
        _dist,
    ) = a.T
    out = {
        "n": len(a),
        "stations": len(set(station)),
        "wet_hour": int((inch >= 0.01).sum()),
        "pop_mean": pop.mean(),
        "observed_mean": (obs >= 20).mean(),
        "p20_mean": direct.mean(),
    }
    for key, mask in (
        ("overhead", obs >= 20),
        ("gauge", inch >= 0.01),
        ("both", (obs >= 20) & (inch >= 0.01)),
        ("either_hour", (obs >= 20) & (np.maximum(inch, after) >= 0.01)),
        ("within9", (local >= 20) & (np.maximum(inch, after) >= 0.01)),
        ("heavy", (obs >= 20) & (np.maximum(inch, after) >= float(np.float16(0.1)))),
    ):
        n = np.array([np.count_nonzero(mask & (np.array(days) == t)) for t in seq])
        dry = np.array(
            [np.count_nonzero(mask & (zone == 0) & (np.array(days) == t)) for t in seq]
        )
        out[key] = {
            "hours": int(mask.sum()),
            "days": int((n > 0).sum()),
            "stations": len(set(station[mask])),
            "blocked": int(dry.sum()),
            "blocked95": share(dry, n),
            "cap": int((zone[mask] < 2).sum()),
            "hit": int((x[mask] >= 20).sum()),
            "within33": int((near[mask] >= 20).sum()),
            "empty": int((tile[mask] < 20).sum()),
            "with_rate_blocked": int((mask & (rate > 0) & (zone == 0)).sum()),
        }
    return out


def repeat(data: dict, seq: list, lo: int = 36, hi: int = 60) -> dict:
    rows = data["texture_score"]

    def steps(key: str, k: int) -> np.ndarray:
        a = []
        for t in seq:
            z = rows[t]
            use = (z["lead"] >= lo) & (z["lead"] <= hi) & (z["k"] == k)
            a.append(z[key][use].sum(0))
        return np.array(a)

    first = steps("scores", 1)
    last = steps("scores", 2)
    s = first + last
    votes = collect(rows, seq, "hits", lo, hi)
    overlap = collect(rows, seq, "overlap", lo, hi)
    baseline = collect(rows, seq, "original", lo, hi)
    consensus = collect(rows, seq, "coverage", lo, hi)
    return {
        "scores": [paired(v[:, :, 4:]) for v in s.transpose(1, 0, 2, 3)],
        "pooled": paired(s.sum(1)[:, :, 4:]),
        "by_step": [paired(v.sum(1)[:, :, 4:]) for v in (first, last)],
        "occurrence": votes.sum(0),
        "same_cells": overlap.sum(0) / baseline[:, 2].sum(),
        "same_cells95": share(overlap.mean(1), baseline[:, 2]),
        "same_area_vote": paired(np.stack([baseline, consensus], 1)[:, :, 4:]),
        "vote_hits": int(consensus[:, 3].sum()),
        "flow_1": steps("flow", 1).sum((0, 1)),
        "counts": s.sum((0, 1))[:, :4].astype(int),
    }


def table(data: dict, seq: list) -> dict:
    a = data["base"]
    pilot = all(t in data["maps"] for t in seq)
    out = {
        "dates": seq,
        "r29a": summary(a, seq),
        "stages": collect(a, seq, "stages").sum(0),
        "time": {str(k): timing(data, seq, k) for k in (1, 3, 6)},
        "movement": moving(data, seq),
        "speed": velocity(data, seq),
        "random": repeat(data, seq),
        "environment": ranking(data, seq),
        "gauges": gauges(data, seq),
    }
    if pilot:
        out["network"] = summary(data["maps"], seq)
        out["network_movement"] = moving(data, seq, 4)
    return out


def clean(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(x) for x in obj]
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            raise ValueError("Undefined diagnostic")
        return round(float(obj), 9)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def report(root: Path) -> dict:
    data, meta, ticks, pilot = assemble(root)
    others = [t for t in ticks if t not in pilot]
    a = data["base"]
    aa = collect(a, ticks, "angles")
    first = collect(a, pilot, "angles")
    second = collect(a, others, "angles")
    eligible = collect(a, ticks, "upper").sum(0)
    by_season = {}
    for k, name in enumerate(("DJF", "MAM", "JJA", "SON")):
        group = [t for t in ticks if instant(t).month % 12 // 3 == k]
        z = collect(a, group, "near").sum((0, 2))[0]
        p = collect(data["phase"], group, "r6_opportunity", lead="r6_lead").sum(0)
        by_season[name] = {
            "dates": group,
            "observed": int(z.sum()),
            "distance": z,
            "missing33_six_hours": float(p[1, -1] / p[1].sum()),
        }
    day = []
    for t in ticks:
        b = collect(a, [t], "scores")[0, 1]
        dist = collect(a, [t], "near").sum((0, 2))[0]
        day.append(
            {
                "issue": t,
                "utc": instant(t).strftime("%Y-%m-%d %HZ"),
                "pilot": t in pilot,
                "observed": int(b[1]),
                "forecast": int(b[2]),
                "hits": int(b[3]),
                "fss": b[4] / b[5],
                "empty": int(dist[-1]),
                "within33": int(dist[:3].sum()),
            }
        )
    return clean(
        {
            "kind": "2025 development diagnosis only",
            "pins": PINS,
            "code": digest(Path(__file__)),
            "recount": RECOUNT,
            "analysis": meta,
            "resamples": DRAWS,
            "seed": SEED,
            "all": table(data, ticks),
            "pilot": table(data, pilot),
            "other": table(data, others),
            "large": summary(a, ticks, narrow="large"),
            "without_overlapping_windows": summary(a, ticks, exclude=data["overlap"]),
            "overlap_hours": {t: v for t, v in data["overlap"].items() if len(v)},
            "bands": {
                f"{lo}-{hi}": {
                    "r29a": summary(a, ticks, lo, hi),
                    "network": summary(data["maps"], pilot, lo, hi),
                    "pilot": summary(a, pilot, lo, hi),
                    "time": timing(data, ticks, 1, lo, hi),
                }
                for lo, hi in BANDS
            },
            "season": by_season,
            "daily": day,
            "transfer": {
                "pilot_to_other": transfer(first, second),
                "other_to_pilot": transfer(second, first),
                "leave_one_date_out": leave_out(aa),
                "eligible_curve": frac(eligible[:, 0], eligible[:, 1]),
            },
            "sensitivity": {
                "less_area": moving(data, ticks, minimum=24),
                "same_scan": moving(data, ticks, colocated=False),
                "early_motion": moving(data, ticks, lo=13, hi=35),
                "earlier": summary(a, ticks, 13, 35),
                "earlier_gauges": gauges(data, ticks, 13, 35),
                "earlier_speeds": velocity(data, ticks, 13, 35),
                "earlier_repeats": repeat(data, ticks, 13, 35),
            },
        }
    )


def write(root: Path, dest: Path) -> None:
    result = report(root)
    serialized = (
        json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    )
    if dest.exists():
        if dest.read_text() != serialized:
            raise ValueError("Refusing to overwrite a different report")
    else:
        with dest.open("x") as f:
            f.write(serialized)
    LOG.info("Placement report %s", digest(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.root, args.output)
