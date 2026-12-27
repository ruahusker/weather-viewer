"""Verify the three previously issued moisture trials against future soundings."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import humidity_fit as model
from scripts.fart_moisture import humidity_lock as plan
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
PIN = "99b20880b84227e00ab7655ae62f7b298f616a2fe21b5bd2a181b2e7494127c9"
DECISION = (
    Path(__file__).resolve().parents[2] / "docs" / "fart-humidity-lock-20261227.json"
)


def paired(
    error: np.ndarray, mask: np.ndarray, days: np.ndarray, full: bool = True
) -> dict:
    if (
        not mask.any()
        or error.shape != (*mask.shape, 3)
        or len(days) != len(error)
        or not np.isfinite(error[mask]).all()
    ):
        raise ValueError("Missing or different observational support")
    selected = error[mask].astype(float)
    mae = np.abs(selected).mean(axis=0)
    delta = mae[:2] - mae[2]
    report = {
        "n": len(selected),
        "mae": mae.tolist(),
        "gain": delta.tolist(),
        "bias": selected.mean(axis=0).tolist(),
        "mse": (selected**2).mean(axis=0).tolist(),
    }
    if not full:
        return report
    _, groups = np.unique(days, return_inverse=True)
    sums = np.column_stack(
        [
            np.bincount(
                groups,
                weights=np.where(mask, abs(error[..., i].astype(float)), 0.0).sum(1),
            )
            for i in range(3)
        ]
    )
    counts = np.bincount(groups, weights=mask.sum(1))
    keep = counts > 0
    sums, counts = sums[keep], counts[keep]
    order = np.random.default_rng(12272026).integers(
        len(counts), size=(8000, len(counts))
    )
    boot = sums[order].sum(1) / counts[order].sum(1)[:, None]
    report.update(
        days=len(counts),
        better_days=(sums[:, :2] > sums[:, 2:]).sum(0).tolist(),
        interval975=np.quantile(
            boot[:, :2] - boot[:, 2:], [0.0125, 0.9875], axis=0
        ).T.tolist(),
    )
    return report


def reproduce(root: Path) -> tuple[model.Air, dict]:
    plan.distinct()
    fits = plan.verify(root, DECISION, PIN)
    a = plan.humidity_weather.load(root / "weather.npz")
    result = {}
    for lag in plan.LAGS:
        obs = plan.humidity_swaths.load(root, lag)
        row = plan.forecast(a, obs, fits)
        with np.load(root / "choice" / f"forecast-{lag}.npz", allow_pickle=False) as f:
            if set(row) != set(f.files) or any(
                not np.array_equal(row[k], f[k]) for k in row
            ):
                raise ValueError("Forecast changed")
        result[lag] = row
    return a, result


def summarize(a: model.Air, outputs: dict, truth: np.ndarray) -> dict:
    k = model.K
    start = a.t // 24
    lead = a.lead[:, 0, None]
    obs = truth[:, 0, a.ids]
    eligible = (
        model.op.measured(obs, a.positions[a.ids, 2], k)
        & model.above(a.projection[:, 0], a.ground[:, 0, :, 5], a.ground[:, 0, :, 0])[
            ..., k
        ]
    )
    target = model.op.humidity(obs, k) * 100.0
    dew = obs[..., k, 1]
    out = {
        "decision": PIN,
        "code": sha(Path(__file__)),
        "order": list(model.VIEWS),
        "sites": len(a.ids),
        "issues": len(a.t),
        "dates": len(np.unique(start)),
        "balloon_hours": len(np.unique(a.t + lead[:, 0])),
    }
    month = a.t.astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    for lag, r in outputs.items():
        err = r["rh"].astype(float) - target[..., None]
        dd = r["dew"].astype(float) - dew[..., None]
        available = r["upstream"][:, a.ids, 0] > 0.5
        report = {
            "all": paired(err, eligible, start),
            "dew": paired(dd, eligible, start),
            "direct": int((available & eligible).sum()),
            "corrected": int((eligible & (abs(r["delta"][:, a.ids, 1]) > 0)).sum()),
            "dew_change_abs_max": float(abs(r["dew"][..., 2] - r["dew"][..., 0]).max()),
        }
        sections = {
            "dry": target < 25,
            "moist": target >= 75,
            "middle": (target >= 25) & (target < 75),
            "winter": np.isin(month, [12, 1, 2])[:, None],
            "spring": np.isin(month, [3, 4, 5])[:, None],
            "summer": np.isin(month, [6, 7, 8])[:, None],
            "fall": np.isin(month, [9, 10, 11])[:, None],
            "upwind": available,
            "no_direct": ~available,
            "early": lead <= 4,
            "medium": (lead > 4) & (lead < 9),
            "later": lead >= 9,
        }
        for label, condition in sections.items():
            report[label] = paired(
                err,
                eligible & condition,
                start,
                full=label in ("dry", "moist", "middle"),
            )
        for h in range(2, 14):
            report[f"F{h:02d}"] = paired(err, eligible & (lead == h), start, False)
        out[str(lag)] = report
    primary = out["20"]
    out["checks"] = {
        "positive_lower_bounds": all(
            bounds[0] > 0 for bounds in primary["all"]["interval975"]
        ),
        "subgroups": all(primary[n]["gain"][0] > 0 for n in ("dry", "middle", "moist")),
        "dew": primary["dew"]["gain"][0] > 0,
        "mse": primary["all"]["mse"][0] > primary["all"]["mse"][2],
        "delayed": all(out[str(lag)]["all"]["gain"][0] > 0 for lag in (60, 120)),
    }
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--forecast-only", action="store_true")
    args = p.parse_args()
    a, outputs = reproduce(args.root)
    LOG.info("All three forecasts and sensor calendars reproduced")
    if not args.forecast_only:
        dest = args.root / "verification.json"
        result = summarize(a, outputs, model.op.outcomes(a))
        with dest.open("x") as f:
            json.dump(result, f, indent=1, sort_keys=True, allow_nan=False)
            f.write("\n")
        LOG.info("Verified %s %s", result["checks"], sha(dest))
