"""Paired radar scores with full-launch resampling and a separate attribution check."""

from __future__ import annotations

import numpy as np

from scripts.fart_lifetime import scoring
from scripts.fart_moisture import late_decision, metrics, placement, surface_scores

BANDS = ((13, 15), (13, 23), (16, 23), (24, 35), (36, 47), (48, 60))
CUTS = np.array(
    [
        0,
        0.01,
        0.025,
        0.05,
        0.075,
        0.10,
        0.125,
        0.15,
        0.175,
        0.20,
        0.225,
        0.25,
        0.275,
        0.30,
        0.35,
        0.40,
        0.50,
        0.6,
        0.75,
        1.01,
    ]
)
PRED = (
    "p5",
    "p20",
    "p35",
    "local_start",
    "local_growth",
    "local_keep",
    "flow_start",
    "flow_growth",
    "flow_keep",
    "direct_p20",
)


def binary(mask: np.ndarray, truth: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Proper scoring on every contributing radar cell including fractional weights."""
    return np.array(
        [
            np.sum(mask, dtype="d"),
            np.sum(truth, dtype="d"),
            np.sum(mask * prob, dtype="d"),
            np.sum(mask * prob**2 + truth * (1 - 2 * prob), dtype="d"),
        ]
    )


def probabilistic(y: np.ndarray, x: np.ndarray) -> tuple:
    """Input shapes are (64,64,T) and (arms,64,64,P)."""
    (
        area,
        a,
        b,
        c,
        _,
        dry,
        weak,
        wet,
        init,
        growth,
        keep,
        dry2,
        weak2,
        wet2,
        init2,
        growth2,
        keep2,
    ) = np.moveaxis(y, -1, 0)
    prob = x.astype("f")
    rows = []
    hist = []
    for p in prob:
        arrays = [
            (area, a, 0),
            (area, b, 1),
            (area, c, 2),
            (dry, init, 12),
            (weak, growth, 13),
            (wet, keep, 14),
            (dry2, init2, 15),
            (weak2, growth2, 16),
            (wet2, keep2, 17),
            (area, b, 18),
        ]
        rows.append(np.stack([binary(w, q, p[..., k]) for w, q, k in arrays]))
        idx = np.searchsorted(CUTS, p[..., 1].ravel(), side="right") - 1
        hist.append(
            np.stack(
                [
                    np.bincount(idx, weights=value.ravel(), minlength=len(CUTS) - 1)
                    for value in (area, b, area * p[..., 1])
                ],
                axis=-1,
            )
        )
    return np.stack(rows), np.stack(hist)


def strata(y: np.ndarray, maps: np.ndarray, dry: np.ndarray) -> np.ndarray:
    """At 20 dBZ, count where the unmodified envelope would forbid all returns."""
    ok = np.isfinite(y)
    wet = ok & (y >= 20)
    x = maps >= 20
    return np.stack(
        [
            np.asarray(
                [
                    [
                        np.count_nonzero(region & ok),
                        np.count_nonzero(region & wet),
                        np.count_nonzero(region & ok & active),
                        np.count_nonzero(region & wet & active),
                    ]
                    for active in x
                ]
            )
            for region in (dry, ~dry)
        ]
    )


def sample(row: dict, y: np.ndarray, dry: np.ndarray) -> dict:
    out = scoring.single(row, y)
    out["strata"] = strata(y, row["maps"], dry)
    if not np.array_equal(out["strata"].sum(axis=0), out["scores"][:, 1, :4]):
        raise ValueError("Missing support in verification")
    return out


def compare(
    obs: np.ndarray,
    forecast: np.ndarray,
    h: int,
    t: int,
    site: str,
    at: np.ndarray,
    support: np.ndarray,
    dry: np.ndarray,
) -> tuple:
    valid = []
    frames = []
    changes = []
    for k in range(3):
        if not np.isfinite(obs[k]).any():
            valid.append(None)
            continue
        row = {
            "name": site,
            "lead": h + k,
            "valid": t + h + k,
            "offset": k,
            "primary": True,
            "maps": forecast[k],
            "support": support,
            "at": at,
        }
        valid.append(row)
        frames.append(sample(row, obs[k], dry[k]))
    for i, j in scoring.SPANS:
        if (
            valid[i] is not None
            and valid[j] is not None
            and np.any(np.isfinite(obs[i]) & np.isfinite(obs[j]))
        ):
            changes.append(scoring.pair(valid[i], valid[j], obs[i], obs[j]))
    # Keep every site and lead of this launch in the same bootstrap block.
    # Leads here index the frame being scored or the end of a transition.
    for r in frames + changes:
        r["valid"] = r["start"] + r["offset"]
        r["start"] = t
        r["base"] += r["offset"]
    return frames, changes


def aggregate(frames: list, changes: list) -> dict:
    return {**scoring.pack(frames), **scoring.pack(changes, "pair_")}


def summarize_strata(data: dict, valid: np.ndarray) -> dict:
    totals = data["strata"][valid].sum(0)
    out = {}
    for name, pair in zip(("zero", "permitted"), totals, strict=True):
        n, w, m, k = pair.T
        out[name] = {
            "measured": int(n[0]),
            "wet": int(w[0]),
            "predicted": m.tolist(),
            "hits": k.tolist(),
            "false": (m - k).tolist(),
            "extra_hits": int(k[1] - k[0]),
            "extra_false": int((m - k)[1] - (m - k)[0]),
        }
    return out


def by_scene(data: dict, valid: np.ndarray) -> dict:
    """Dry, scattered and organized by largest contiguous observed 20 dBZ area."""
    n = data["system"]
    masks = {"dry": n == 0, "small": (n > 0) & (n < 121), "organized": n >= 121}
    summary = {}
    for key, q in masks.items():
        used = q & valid
        scores = data["scores"][used].sum(0)[:, 1]
        summary[key] = {
            "frames": int(used.sum()),
            "counts": scores[:, :4].astype(int).tolist(),
            "fss33": [late_decision.number(x) for x in metrics.scores(scores)[:, 0]],
        }
    return summary


def decision(
    data: dict, independent: bool, draws: int = 8000, detail: bool = True
) -> dict:
    if independent and draws != 8000:
        raise ValueError("Wrong resampling count")
    r = scoring.card(data, independent=independent, draws=draws)
    h = data["base"]
    p = data["pair_base"]
    for name, active in (("earlier", h < 36), ("late", h >= 36)):
        r[name]["weather_support"] = summarize_strata(data, active)
        r[name]["systems"] = by_scene(data, active)
    if detail:
        groups = {}
        for lo, hi in BANDS:
            ok = (lo <= h) & (h <= hi)
            pairs = (lo <= p) & (p <= hi) & (p - data["pair_span"] >= lo)
            if ok.any() and all(
                (pairs & (data["pair_span"] == s)).any() for s in (1, 2)
            ):
                groups[f"{lo}-{hi}"] = scoring.group(data, ok, pairs, draws)
            else:
                groups[f"{lo}-{hi}"] = {
                    "frames": int(ok.sum()),
                    "pairs": int(pairs.sum()),
                }
        r["bands"] = groups
        r["per_lead"] = {}
        for i in sorted(set(h)):
            totals = data["scores"][h == i].sum(axis=0)[:, 1]
            r["per_lead"][str(i)] = {
                "frames": int(np.sum(h == i)),
                "counts": totals[:, :4].astype(int).tolist(),
                "fss33": [
                    late_decision.number(x) for x in metrics.scores(totals)[:, 0]
                ],
            }
    return r


def risk_report(arrays: dict, draws: int = 8000) -> dict:
    if not np.isfinite(arrays["probability"]).all():
        raise ValueError("Nonfinite reliability")

    def summarize(mask: np.ndarray) -> dict:
        idx, weights = surface_scores.records(arrays["issue"][mask], draws=draws)
        table = late_decision.combine(arrays["probability"][mask], idx, weights)
        n, yes, total, error = np.moveaxis(table, -1, 0)
        if not np.array_equal(n[:, 0], n[:, 1]) or not np.array_equal(n[:, 1], n[:, 2]):
            raise ValueError("Unmatched probabilities")
        skill = metrics.ratio(error, n)
        data = {}
        for k, name in enumerate(PRED):
            data[name] = {
                "brier": [late_decision.number(v) for v in skill[0, :, k]],
                "rate": late_decision.number(metrics.ratio(yes, n)[0, 0, k]),
                "mean": [
                    late_decision.number(v) for v in metrics.ratio(total, n)[0, :, k]
                ],
                "physics_minus_alone": late_decision.paired(skill[:, [0, 1], k]),
                "physics_minus_opposite": late_decision.paired(skill[:, [2, 1], k]),
            }
        data["calibration"] = {
            "boundaries": CUTS.tolist(),
            "order": ["area", "observed", "expected"],
            "p20": arrays["histogram"][mask].sum(0).tolist(),
        }
        return data

    return {
        k: summarize(mask)
        for k, mask in (
            ("earlier", arrays["lead"] < 36),
            ("late", arrays["lead"] >= 36),
        )
    }


def signature() -> tuple:
    return (
        scoring,
        late_decision,
        metrics,
        placement,
        surface_scores,
        scoring.sequence_common,
    )
