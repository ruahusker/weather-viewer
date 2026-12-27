"""Produce an auditable paired scorecard for a single late radar change.

Use only score components summed over common valid observations. A
development pass can never authorize a forecast change.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import metrics, placement, surface_scores
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
DRAWS = 8000
LATE = (36, 48, 60)


def combine(values: np.ndarray, groups: np.ndarray, draws: np.ndarray) -> np.ndarray:
    if len(values) != len(groups) or not np.isfinite(values).all():
        raise ValueError("Different periods or nonfinite counts")
    totals = np.zeros((draws.shape[1], *values.shape[1:]), dtype="d")
    np.add.at(totals, groups, values)
    samples = draws @ totals.reshape(len(totals), -1)
    return np.concatenate(
        [
            totals.sum(axis=0, keepdims=True),
            samples.reshape(len(draws), *totals.shape[1:]),
        ]
    )


def number(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def paired(values: np.ndarray) -> dict:
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 2:
        raise ValueError("Expected a pair and resamples")
    delta = values[:, 1] - values[:, 0]
    draws = delta[1:]
    valid = draws[np.isfinite(draws)]
    lower, upper = (
        np.quantile(valid, [0.025, 0.975])
        if len(valid) >= 0.95 * len(draws)
        else (np.nan, np.nan)
    )
    return {
        "reference": number(values[0, 0]),
        "candidate": number(values[0, 1]),
        "change": number(delta[0]),
        "interval": [number(lower), number(upper)],
    }


def measures(totals: np.ndarray) -> dict:
    if (
        totals.ndim != 3
        or totals.shape[1:] != (2, len(metrics.TOTALS))
        or np.any(totals < 0)
    ):
        raise ValueError("Expected nonnegative paired score components")
    n, y, p, h = np.moveaxis(totals[..., :4], -1, 0)
    if (
        np.any(totals[:, 0, :2] != totals[:, 1, :2])
        or np.any(y > n)
        or np.any(p > n)
        or np.any(h > y)
        or np.any(h > p)
        or np.any(p - h > n - y)
    ):
        raise ValueError("Incompatible radar denominators")
    score = metrics.scores(totals)
    report = {
        k: paired(score[..., metrics.SCORES.index(k)])
        for k in ("fss33", "fss99", "csi", "detection", "far", "bias")
    }
    report["false_per_1000"] = paired(metrics.ratio(1000 * (p - h), n - y))
    report["counts"] = {
        k: [int(v) for v in a[0]]
        for k, a in (
            ("measured", n),
            ("observed_echo", y),
            ("predicted_echo", p),
            ("hit", h),
            ("miss", y - h),
            ("false", p - h),
        )
    }
    return report


def rates(transition: np.ndarray, common: np.ndarray) -> dict:
    if (
        common.shape != (len(transition), 4, 3)
        or transition.shape[1:] != (2, 2, 3)
        or np.any(common[..., 1:] > common[..., :1])
        or np.any(common < 0)
        or np.any(transition < 0)
        or np.any(transition[..., 2:] > transition[..., :2])
    ):
        raise ValueError("Invalid forecast-change counts")
    obs, active, hit = np.moveaxis(transition, -1, 0)
    if np.any(obs[:, 0] != obs[:, 1]):
        raise ValueError("Different truth for the two forecasts")
    csi = metrics.ratio(hit, obs + active - hit)
    out = {"onset_csi": paired(csi[:, :, 0]), "exit_csi": paired(csi[:, :, 1])}
    for i, name in enumerate(("stale", "retained", "new", "false_start")):
        x = common[:, i]
        out[name] = {
            **paired(metrics.ratio(x[:, 1:], x[:, :1])),
            "eligible": int(x[0, 0]),
        }
    return out


def summarize(values: dict, select: np.ndarray, draws: int = DRAWS) -> dict:
    groups, indices = surface_scores.records(values["valid"][select] - 1, draws=draws)

    def pool(key: str) -> np.ndarray:
        return combine(values[key][select], groups, indices)

    score = pool("scores")
    matched = pool("matched")
    return {
        "pairs": int(select.sum()),
        "weeks": indices.shape[1],
        "sites": len(np.unique(values["site"][select])),
        "hours": len(np.unique(values["valid"][select])),
        "leads": [int(i) for i in np.unique(values["lead"][select])],
        "thresholds": {
            str(int(v)): measures(score[:, :, k]) for k, v in enumerate(metrics.LEVELS)
        },
        "equal_area20": {
            **paired(placement.compute(matched)),
            "pairs": int((values["matched"][select, 0] > 0).sum()),
            "cells_per_method": int(matched[0, 0]),
        },
        "movement20": rates(pool("transition"), pool("common")),
    }


def screen(
    late: dict, earlier: dict, allowance: float, independent: bool = False
) -> dict:
    """Point-estimate safeguards for the trial. Additional gates apply before release."""
    if not 0 <= allowance <= 3:
        raise ValueError("Invalid proposed false coverage limit")
    values = late["thresholds"]
    t = values["20"]
    flow = late["movement20"]
    prior = earlier["thresholds"]["20"]

    def delta(q: dict) -> float:
        return np.nan if q["change"] is None else float(q["change"])

    checks = {
        "primary": delta(t["fss33"]) >= 0.010,
        "equal_area": delta(late["equal_area20"]) > 0,
        "detection": delta(t["detection"]) > 0,
        "critical_success": delta(t["csi"]) > 0,
        "false_alarm_ratio": delta(t["far"]) <= 0,
        "false_coverage": delta(t["false_per_1000"]) <= allowance,
        "stale": delta(flow["stale"]) <= 0.010,
        "retained": delta(flow["retained"]) >= -0.010,
        "weak_fss": delta(values["5"]["fss33"]) >= 0,
        "strong": all(
            values[k]["counts"]["predicted_echo"][0]
            == values[k]["counts"]["predicted_echo"][1]
            and delta(values[k]["fss33"]) == 0
            for k in ("35", "45")
        ),
        "earlier_fss": delta(prior["fss33"]) >= 0,
        "earlier_csi": delta(prior["csi"]) >= 0,
    }
    if independent:
        q = t["fss33"]["interval"][0]
        checks["paired_gain"] = q is not None and q > 0
    failed = [k for k, ok in checks.items() if not ok]
    decision = (
        "hold"
        if failed
        else ("national trial only" if independent else "independent check only")
    )
    return {
        "decision": decision,
        "false_allowance_per_1000": allowance,
        "failed": failed,
        "checks": checks,
    }


def development(path: Path, allowance: float) -> dict:
    from scripts.fart_moisture import late_replay as replay

    with np.load(path, allow_pickle=False) as data:
        info = json.loads(str(data["info"]))
        values = {k: data[k] for k in data if k != "info"}
    lead = values["lead"]
    if (
        info["source"] != "development"
        or info["year"] != 2025
        or info["methods"] != list(replay.METHODS)
        or info["pilot"] != replay.PILOT
        or info["code"]["late_replay.py"] != sha(Path(replay.__file__))
        or info["levels"] != metrics.LEVELS.tolist()
        or len(lead) != 6576
        or any(np.sum(lead == h) != 1644 for h in (24, *LATE))
        or len(set(zip(values["site"], values["valid"], lead, strict=True)))
        != len(lead)
    ):
        raise ValueError("Incomplete or unexpected development sample")
    earlier = summarize(values, lead == 24)
    late = summarize(values, lead >= 36)
    return {
        "source": info,
        "verification": sha(path),
        "scorecard": sha(Path(__file__)),
        "paired_weekly_draws": DRAWS,
        "confidence": 0.95,
        "summary": screen(late, earlier, allowance),
        "earlier": earlier,
        "late": late,
        "by_lead": {str(h): summarize(values, lead == h) for h in LATE},
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--allowance", type=float, required=True)
    a = p.parse_args()
    result = development(a.source, a.allowance)
    with a.out.open("x") as out:
        out.write(json.dumps(result, sort_keys=True, allow_nan=False, indent=1) + "\n")
    LOG.info("Development decision %s %s", result["summary"]["decision"], sha(a.out))
