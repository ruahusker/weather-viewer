"""Join daily volunteer totals to the frozen 24-hour predictions and score paired dates."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import daily_check as check
from scripts.fart_astra import (
    daily_control,
    daily_extract,
    daily_plan,
    report,
    runner,
    station_compare,
)

LOG = logging.getLogger(__name__)
CUTOFFS = {"qpf": (0.01, 0.10), "snow10": (0.1, 1.0), "kuchera": (0.1, 1.0)}
STATS = (
    "n",
    "obs",
    "fc",
    "abs",
    "wet",
    "yes",
    "hits",
    "event_abs",
    "event_obs",
    "event_fc",
    "dry_fc",
    "square",
)


def count(y: np.ndarray, x: np.ndarray, d: float) -> np.ndarray:
    """One row for each forecast, never silently drop a failed forecast."""
    if (
        d <= 0
        or y.ndim != 1
        or x.ndim != 2
        or x.shape[1] != len(y)
        or np.isinf(y).any()
        or (y < 0).any()
        or not np.isfinite(x).all()
        or (x < 0).any()
    ):
        raise ValueError("Incomplete daily precipitation pair")
    use = np.isfinite(y)
    obs = y[use].astype("d")
    fc = x[:, use].astype("d")
    wet = obs >= d
    yes = fc >= d
    ref = np.broadcast_to(obs, fc.shape)
    diff = fc - ref
    rows = (
        np.ones_like(fc),
        ref,
        fc,
        np.abs(diff),
        np.broadcast_to(wet, fc.shape),
        yes,
        yes & wet,
        np.abs(diff) * wet,
        ref * wet,
        fc * wet,
        fc * (~wet),
        diff**2,
    )
    return np.stack([a.sum(axis=1, dtype="d") for a in rows], axis=1)


def metrics(x: np.ndarray) -> dict:
    n, y, p, absolute, wet, yes, h, wet_abs, wet_y, wet_p, dry_p, sq = np.moveaxis(
        x, -1, 0
    )
    if np.any(h > np.minimum(wet, yes)) or np.any(wet + yes - h > n):
        raise ValueError("Impossible detection counts")
    div = report.ratio
    return {
        "reports": n,
        "observed_events": wet,
        "issued_events": yes,
        "hits": h,
        "false": yes - h,
        "observed_mean": div(y, n),
        "forecast_mean": div(p, n),
        "mae": div(absolute, n),
        "rmse": np.sqrt(div(sq, n)),
        "bias": div(p - y, n),
        "wet_mae": div(wet_abs, wet),
        "wet_bias": div(wet_p - wet_y, wet),
        "obs_on_event": div(wet_y, wet),
        "fc_on_event": div(wet_p, wet),
        "dry_mean": div(dry_p, n - wet),
        "csi": div(h, wet + yes - h),
        "detection": div(h, wet),
        "far": div(yes - h, yes),
        "false_per_1000": div(1000 * (yes - h), n - wet),
    }


def pair(home: Path, task: dict, rows: np.ndarray, delivery: dict, key: str) -> tuple:
    t = int(key)
    obs = daily_plan.select(rows, t)
    where = daily_plan.coordinates(obs, t)
    lead, pixel = daily_plan.positions(home, task, t)
    if not np.array_equal(lead, where["lead"]) or not np.array_equal(
        pixel, where["pixel"]
    ):
        raise ValueError("Time or location mismatch")
    predictions = check.values(home, delivery["records"][key], task, key)
    out = {}
    for j, name in enumerate(daily_extract.FIELDS):
        # Restore the observation's original precision after float32 storage.
        water = name == "qpf"
        y = np.round(obs["water" if water else "snow"].astype("d"), 2 if water else 1)
        for d in CUTOFFS[name]:
            out[f"{name}_{d:g}"] = count(y, predictions[:, :, j], d)
    summary = {
        "reports": len(lead),
        "min_lead": int(lead.min()),
        "max_lead": int(lead.max()),
        "pixels": len(np.unique(pixel)),
        "stations": len(np.unique(obs["id"])),
        "unique_pixel_hours": len(
            np.unique(lead.astype("i8") * np.prod(runner.SHAPE) + pixel)
        ),
        "snow_reports": int(np.isfinite(obs["snow"]).sum()),
    }
    return out, summary


def result(j: Path, proof: str) -> str:
    delivery_path = j / "unified/qc/astra/batch/daily/delivery.json"
    receipts = f.check(delivery_path, proof)
    home, task, _ = daily_plan.load(j, receipts["plan"])
    keys = check.cases(task)
    if (
        receipts["audit"] != f.hash_file(Path(check.__file__))
        or receipts["code"] != daily_control.source()
        or receipts["stations"] != f.hash_file(Path(station_compare.__file__))
        or sorted(receipts["records"]) != keys
    ):
        raise ValueError("Wrong forecast archive or checking source")
    rows = daily_plan.observations()
    by_day = {}
    panels = {}
    for key in keys:
        a, desc = pair(home, task, rows, receipts, key)
        by_day[runner.stamp(int(key))] = {
            "sample": desc,
            "counts": {k: v.tolist() for k, v in a.items()},
        }
        for k, v in a.items():
            panels.setdefault(k, []).append(v)
    overall = {}
    for name, groups in panels.items():
        q = np.stack(groups)
        if not np.array_equal(
            q[:, 0, [0, 1, 4, 8]], q[:, 1, [0, 1, 4, 8]]
        ) or not np.array_equal(q[:, 0, [0, 1, 4, 8]], q[:, 2, [0, 1, 4, 8]]):
            raise ValueError("Mismatched observations")
        item = report.group(q, metrics)
        item["dates_with_event"] = int(np.sum(q[:, 0, 4] > 0))
        item["always_dry_mae"] = item["values"]["r29a"]["observed_mean"]
        overall[name] = item
    audit = [z["crosscheck"] for z in receipts["records"].values()]
    return f.record(
        home / "summary.json",
        {
            "delivery": proof,
            "table": task["table"],
            "units": "inch",
            "thresholds": CUTOFFS,
            "methods": ["r29a", *daily_extract.MODES],
            "stats": list(STATS),
            "draws": report.DRAWS,
            "seed": report.SEED,
            "clusters": "launch",
            "missing": {
                runner.stamp(int(k)): v["reason"]
                for k, v in task["issues"].items()
                if not v["n"]
            },
            "calendar": by_day,
            "overall": overall,
            "crosscheck": {
                "n": sum(a["n"] for a in audit),
                "max_mm": max(a["max_mm"] for a in audit),
                "max_station_sum_mm": max(a["max_station_sum_mm"] for a in audit),
            },
            "code": f.hash_file(Path(__file__)),
            "inference": f.hash_file(Path(report.__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("proof")
    LOG.info("Verified days %s", result(**vars(p.parse_args())))
