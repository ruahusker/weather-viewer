"""Paired, valid-time grouped evaluation for observation-only FART station forecasts."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture.surface_pairs import AMOUNTS, COLUMNS, PROBS, labels

LOG = logging.getLogger(__name__)
ALL = (*COLUMNS, "vector")
TAILS = {
    "temp": (15, 95),
    "dew": (10, 68),
    "speed": (None, 20),
    "peak": (None, 30),
    "mslp": (-10, 30),
    "visibility": (3, None),
}


def records(
    valid: np.ndarray, span: int = 168, draws: int = 3000
) -> tuple[np.ndarray, np.ndarray]:
    """Week (or date) multiplicities. Keep all sites and leads together."""
    if not len(valid) or span < 1:
        raise ValueError("Missing verification times")
    _, group = np.unique((valid - valid.min()) // span, return_inverse=True)
    n = int(group.max()) + 1
    draw = np.random.default_rng(727301).multinomial(n, np.full(n, 1 / n), size=draws)
    return group, draw


def bounds(draw: np.ndarray) -> list[float] | None:
    if not np.isfinite(draw).all():
        return None
    return [float(x) for x in np.quantile(draw, [0.025, 0.975])]


def interval(
    num: np.ndarray, den: np.ndarray, blocks: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    group, draw = blocks
    if num.ndim != 2 or num.shape[0] != len(den) or len(num) != len(group):
        raise ValueError("Unmatched station errors")
    table = np.zeros((draw.shape[1], num.shape[1] + 1), float)
    np.add.at(table, group, np.column_stack((num, den)))
    sample = draw @ table
    return table[:, :-1].sum(0) / max(1, den.sum()), np.divide(
        sample[:, :-1],
        sample[:, -1:],
        out=np.full_like(sample[:, :-1], np.nan),
        where=sample[:, -1:] > 0,
    )


def average(x: np.ndarray) -> float | None:
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


def single(
    name: str,
    forecasts: dict[str, np.ndarray],
    truth: np.ndarray,
    blocks: tuple[np.ndarray, np.ndarray],
    controls: list[str],
) -> dict:
    """Forecasts are aligned arrays of the selected field. Report positive gains for lower error."""
    vector = name == "vector"
    prob = name in PROBS
    values = list(forecasts)
    if not set(controls).issubset(values) or not values:
        raise ValueError("Unknown paired control")
    valid = np.isfinite(truth)
    if vector:
        valid = valid.all(-1)
    if not valid.any():
        return {}
    if prob and np.any((truth[valid] != 0) & (truth[valid] != 1)):
        raise ValueError("Invalid event observations")
    den = valid.sum(1)
    obs = truth[valid]
    rows = {}
    sums = []
    for k in values:
        x = forecasts[k]
        if x.shape != truth.shape or not np.isfinite(x[valid]).all():
            raise ValueError(f"Unmatched support for {k} {name}")
        diff = x - truth
        if vector:
            diff = np.hypot(diff[..., 0], diff[..., 1])
        error = np.where(valid, diff, 0.0).astype(np.float64)
        goal = np.square(error) if prob else np.abs(error)
        sums.append(goal.sum(1))
        rows[k] = row = {
            "bias": None if vector else float(error.sum() / den.sum()),
            "mse": float(np.square(error).sum() / den.sum()),
        }
        if vector:
            continue
        a = x[valid]
        row["mean"] = average(a)
        if prob:
            if np.min(a) < 0.0 or np.max(a) > 1.0:
                raise ValueError("Out of range probability")
            edges = [0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.00001]
            indices = np.searchsorted(edges, a, side="right")
            row["bins"] = []
            for i, edge in enumerate(edges[:-1], 1):
                inside = indices == i
                row["bins"].append(
                    [edge, int(inside.sum()), average(a[inside]), average(obs[inside])]
                )
        if name in AMOUNTS:
            wet = obs >= 0.01
            heavy = obs >= ({"qpf": 0.10, "qpf6": 0.5, "qpf12": 0.5}[name])
            row["wet_mae"] = average(np.abs(a[wet] - obs[wet]))
            row["dry_mean"] = average(a[~wet])
            row["heavy_mae"] = average(np.abs(a[heavy] - obs[heavy]))
            row["heavy_count"] = int(heavy.sum())
            row["top_1pct"] = float(np.quantile(a, 0.99))
        if name in TAILS:
            lo, hi = TAILS[name]
            extreme = np.zeros(len(obs), bool)
            if lo is not None:
                extreme |= obs < lo
            if hi is not None:
                extreme |= obs >= hi
            row["tail_mae"] = average(np.abs(a[extreme] - obs[extreme]))
            row["tail_n"] = int(extreme.sum())
    metric, sampled = interval(np.stack(sums, axis=1), den, blocks)
    for j, k in enumerate(values):
        rows[k]["brier" if prob else "mae"] = float(metric[j])
        rows[k]["gain"] = {}
        for ctrl in controls:
            if k == ctrl:
                continue
            i = values.index(ctrl)
            rows[k]["gain"][ctrl] = [
                float(metric[i] - metric[j]),
                bounds(sampled[:, i] - sampled[:, j]),
            ]
    return {
        "n": int(den.sum()),
        "obs": None if vector else average(obs),
        "forecasts": rows,
    }


def report(
    forecasts: dict[str, np.ndarray],
    truth: np.ndarray,
    valid: np.ndarray,
    lead: np.ndarray,
    controls: list[str],
    fields: tuple[str, ...] = ALL,
    *,
    detailed: bool = True,
) -> dict:
    if (
        truth.ndim != 3
        or truth.shape[-1] != len(COLUMNS)
        or len(valid) != len(lead)
        or len(valid) != len(truth)
    ):
        raise ValueError("Wrong station forecast shapes")
    parts = {"all": np.ones(len(lead), bool), "early": lead <= 24, "late": lead >= 36}
    if detailed:
        parts.update(
            {
                f"F{h:02d}": lead == h
                for h in np.unique(lead)
                if np.sum(lead == h) >= 100
            }
        )
    out = {}
    for part, select in parts.items():
        if not select.any():
            continue
        group = records(valid[select])
        out[part] = section = {
            "hours": len(np.unique(valid[select])),
            "cases": int(select.sum()),
            "weeks": group[1].shape[1],
        }
        for f in fields:
            col = slice(2, 4) if f == "vector" else COLUMNS.index(f)
            y = truth[select, :, col]
            if not np.isfinite(y).any():
                continue
            x = {k: p[select, :, col] for k, p in forecasts.items()}
            section[f] = single(f, x, y, group, controls)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split", choices=("train", "dev"), required=True)
    a = p.parse_args()
    with np.load(a.root / "matrices" / f"{a.split}.npz") as z:
        valid, lead, pred = z["valid"], z["lead"], z["pred"]
    scores = report(
        {"reference": pred}, labels(a.root, a.split), valid, lead, ["reference"]
    )
    a.output.parent.mkdir(exist_ok=True, parents=True)
    a.output.write_text(json.dumps(scores, indent=1, allow_nan=False))
    LOG.info("Scored %s %d valid times", a.split, len(np.unique(valid)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
