"""Replay independent initialization times and verify the actual map cells."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from .archive import STATES, catalog
from .coverage import HORIZON, NATIONAL
from .domain import mask, pixel, station_pixel
from .evaluation import (
    amount_scores,
    average,
    condition_errors,
    precipitation_window,
    published_six,
    reliability,
    weekly_uncertainty,
)
from .forecast import Forecaster, constrain
from .interpolation import Analysis
from .observations import LEVELS, instant
from .records import UPPER_STEPS, History, basis, target_ids
from .training import TrainingBudget, event6, parse_date

LOG = logging.getLogger(__name__)
DEFAULT_LEADS = np.array([1, 2, 3, 6, 9, 12, 18, 24, 30, 36, 42, 48])
if NATIONAL:
    DEFAULT_LEADS = np.r_[DEFAULT_LEADS, 54, 60]
if HORIZON == 84:
    DEFAULT_LEADS = np.r_[DEFAULT_LEADS, 63:85:3]


def station_pixels(sites: list[dict], ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact displayed cell for each site. Never substitute an out-of-state cell."""
    pts = [station_pixel(sites[j]["lat"], sites[j]["lon"]) for j in ids]
    if None in pts:
        raise ValueError("Station outside coverage")
    rows, cols = np.array(pts).T
    if not mask()[rows, cols].all():
        raise ValueError("A border station has no rendered pixel")
    return rows, cols


def mean(values: np.ndarray) -> float | None:
    return average(values)


def binary_scores(probability: np.ndarray, event: np.ndarray) -> dict:
    """Use a common set of finite event observations for all scores."""
    ok = np.isfinite(event) & np.isfinite(probability)
    f = probability[ok].astype(np.float64)
    target = event[ok].astype(np.float64)
    if not len(f):
        return {"n": 0}
    rate = target.mean()
    bs = np.mean((f - target) ** 2)
    # Reference constant equals the observed frequency in the scoring set.
    # It is a descriptive no-skill benchmark only, never a production input.
    ref = rate * (1.0 - rate)
    return {
        "n": int(ok.sum()),
        "observed": round(float(rate), 6),
        "predicted": mean(f),
        "brier": round(float(bs), 6),
        "reference": round(float(ref), 6),
        "brier_skill": round(float(1 - bs / ref), 5) if ref > 0 else None,
    }


def scores(
    pred: np.ndarray, obs: np.ndarray, present: np.ndarray, daily: np.ndarray, six: np.ndarray
) -> dict:
    """Forecast MAE and calibration, including matched-pair reference errors."""
    result = {}
    for name, i, j in (
        ("temp_f", 0, 0),
        ("dew_f", 1, 1),
        ("wind_mph", 4, 4),
        ("peak_mph", 5, 5),
        ("mslp_hpa", 6, 6),
        ("sky_pct", 7, 9),
        ("visibility_mi", 8, 10),
    ):
        y = obs[..., j]
        e = pred[..., i] - y
        ok = np.isfinite(e) & np.isfinite(present[..., j])
        matched = np.abs(e[ok])
        result[name] = {
            "n": int(np.isfinite(e).sum()),
            "mae": mean(np.abs(e)),
            "bias": mean(e),
            "pairs": int(ok.sum()),
            "paired_mae": mean(matched),
            "persistence": mean(np.abs((present[..., j] - y)[ok])),
        }
        if i == 0:
            result[name]["daily_cycle"] = mean(np.abs((daily - y)[ok]))
            result[name]["p10_p90_coverage"] = mean(
                (np.abs(e[ok]) <= 1.2815515655 * pred[..., 9][ok]).astype(float)
            )
    rr = obs[..., 8]
    wet = np.where(np.isfinite(rr), (rr >= 0.01).astype(float), np.nan)
    result["pop"] = binary_scores(pred[..., 10], wet)
    result["pop"]["reliability"] = reliability(pred[..., 10], wet)
    peak = obs[..., 5]
    result["wind30"] = binary_scores(pred[..., 16], np.where(np.isfinite(peak), peak >= 30, np.nan))
    result["pop6"] = binary_scores(pred[..., 17], six)
    result["snow"] = binary_scores(pred[..., 12], obs[..., 13])
    result["thunder"] = binary_scores(pred[..., 13], obs[..., 15])
    for key, i, j, cutoff in (("low_ceiling", 14, 11, 1), ("low_visibility", 15, 10, 3)):
        v = obs[..., j]
        result[key] = binary_scores(pred[..., i], np.where(np.isfinite(v), v < cutoff, np.nan))
    expected = pred[..., 10] * pred[..., 11]
    result["rain_in"] = amount_scores(expected, rr)
    return result


def sample_maps(
    model: Forecaster,
    series: History,
    times: np.ndarray,
    leads: np.ndarray,
    terrain_coef: np.ndarray,
    softness: float,
    upper: bool = False,
    save_air: bool = False,
) -> dict:
    """Replay the network, point sampling, and terrain adjustment in small batches."""
    inventory = catalog()
    local = target_ids(inventory["surface"], in_state=True)
    cells = station_pixels(inventory["surface"], local)
    map_grid = Analysis(model.ids, cells, upper=False, softness=softness)
    if upper:
        upper_ids = np.array([i for i, p in enumerate(inventory["balloons"]) if pixel(p["lat"], p["lon"])])
        ua = Analysis(model.ids, station_pixels(inventory["balloons"], upper_ids))
    forecasts, radios, raw, launches = [], [], [], []
    budget = TrainingBudget()
    size = 2 if NATIONAL and len(leads) > 20 else 8
    for offset in range(0, len(times), size):
        budget.yield_capacity()
        t = times[offset : offset + size]
        window = series.inputs(t)
        f, a = model.predict(window, leads)
        valid = (t[:, None] + leads[None]).ravel()
        at = map_grid.surface(f.reshape(-1, *f.shape[2:]), valid, terrain_coef)
        forecasts.append(constrain(at.reshape(len(t), len(leads), len(local), -1)))
        raw.append(f[:, :, : len(local), 0].copy())
        if upper:
            # Each supervised time is an actual 00Z or 12Z launch. The model
            # interpolates between exactly these values for intermediate hours.
            if save_air:
                launches.append(a)
            a = np.einsum("ij,bhjlc->bhilc", ua.aloft.toarray(), a)
            ua_valid = t[:, None] - window.age[:, None] + 12 * UPPER_STEPS
            verify = series.upper[ua_valid // 12 - series.start // 12][:, :, upper_ids]
            lead = ua_valid - t[:, None]
            measured = (lead >= 1) & (lead <= HORIZON)
            radios.append(np.abs(a - verify)[measured])
        if offset and offset % 256 == 0:
            LOG.info("Verified %d/%d initializations", offset, len(times))
    observed, _ = series.labels(times, leads, local)
    surface0 = series.surface[times[:, None] - series.start, local].astype(np.float32)
    curve = model.models[0].normals.numpy()[local, 0, :]
    delta = basis(times[:, None] + leads[None]) - basis(times[:, None])
    for_daily = surface0[:, None, :, 0] + delta @ curve.T
    output = {
        "times": times,
        "leads": leads,
        "pred": np.concatenate(forecasts),
        "obs": observed,
        "init": surface0,
        "daily": for_daily,
        "ids": local,
        "raw_t": np.concatenate(raw),
        "pop6": event6(series, times, np.broadcast_to(leads, for_daily.shape[:2]), local),
    }
    if radios:
        output["upper_mae"] = np.nanmean(np.concatenate(radios), axis=(0, 1))
    if launches:
        output["profile_forecast"] = np.concatenate(launches)
    return output


def summary(run: dict) -> dict:
    sites = catalog()["surface"]
    result = {}
    for j, h in enumerate(run["leads"]):
        f = run["pred"][:, j].copy()
        f[..., 17] = published_six(run, j)
        item = scores(f, run["obs"][:, j], run["init"], run["daily"][:, j], run["pop6"][:, j])
        actual = run["obs"][:, j, :, 0]
        diff = actual - f[..., 0]
        item["temp_f"]["interval95"] = weekly_uncertainty(
            run["times"], f[..., 0], run["init"][..., 0], run["daily"][:, j], actual
        )
        item["temp_f"]["extremes"] = condition_errors(f[..., 0], actual)
        if "temperature_events" in run:
            for k, (key, event) in enumerate((("prob_freeze", actual <= 32), ("prob_heat", actual >= 90))):
                probability = run["temperature_events"][:, j, :, k]
                y = np.where(np.isfinite(actual), event, np.nan)
                item[key] = binary_scores(probability, y)
                item[key]["reliability"] = reliability(probability, y)
        for width in (6, 12, 24, 48):
            totals = precipitation_window(run, j, width)
            if totals is not None:
                item[f"rain_{width}h_in"] = amount_scores(*totals)
        item["states"] = {
            s: mean(np.abs(diff[:, [sites[i]["state"] == s for i in run["ids"]]])) for s in STATES
        }
        item["station_mae"] = mean(np.abs(run["obs"][:, j, :, 0] - run["raw_t"][:, j]))
        result[str(h)] = item
    payload = {
        "first": instant(run["times"][0]).isoformat(),
        "last": instant(run["times"][-1]).isoformat(),
        "starts": len(run["times"]),
        "sites": len(run["ids"]),
        "by_hour": result,
    }
    complete = np.array_equal(run["leads"], np.arange(1, HORIZON + 1))
    payload["method"] = {
        "surface": "Core gridded predictions at in-state station cells, before image or live corrections and display rounding",
        "lead_coverage": "all hours" if complete else "selected leads",
        "six_hour": "bounded by hourly probabilities" if complete else "direct head before union limits",
        "timing": "Observation times and a two-hour sounding delay. Archived reports can arrive later in real time.",
        "intervals": "1,200 weekly block bootstrap resamples. Approximate 95% intervals conditional on this period.",
        "probability_reference": "Observed event frequency over each scoring sample",
        "heavy_bias": "Forecast minus observed amount on matched gauges measuring at least 0.50 inches",
        "extreme_thresholds_f": {"freeze_max": 32, "heat_min": 90},
    }
    if "upper_mae" in run:
        payload["balloon_mae"] = {str(k): v.round(3).tolist() for k, v in zip(LEVELS, run["upper_mae"])}
    return payload


def display(report: dict) -> None:
    for lead, item in report["by_hour"].items():
        t = item["temp_f"]
        LOG.info(
            "F%02d %d pairs: T %.2f obs-persist %.2f daily %.2f bias %+.2f 80%% %.1f%% "
            "dew %.2f wind %.2f PoP skill %.3f",
            int(lead),
            t["pairs"],
            t["paired_mae"],
            t["persistence"],
            t["daily_cycle"],
            t["bias"],
            t["p10_p90_coverage"] * 100,
            item["dew_f"]["mae"],
            item["wind_mph"]["mae"],
            item["pop"]["brier_skill"],
        )


if __name__ == "__main__":
    from .interpolation import SURFACE_PROJECTION
    from .release import digest
    from .training import site_signature

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="+", type=Path)
    ap.add_argument("--start", type=parse_date, default="2025-01-01")
    ap.add_argument("--end", type=parse_date, default="2026-01-01")
    ap.add_argument("--stride", type=int, default=13)
    ap.add_argument("--terrain", type=Path)
    ap.add_argument("--softness", type=float, default=0.40)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--all-hours", action="store_true")
    ap.add_argument(
        "--save-air", action="store_true", help="Keep development launch forecasts for blending"
    )
    args = ap.parse_args()
    model = Forecaster(args.model)
    if any(meta["split"] > args.start for meta in model.meta):
        raise ValueError("Verification period overlaps training labels")
    series = History.load(args.start, args.end - 1)
    times = np.arange(args.start + 48, args.end - (HORIZON + 24), args.stride)
    leads = np.arange(1, HORIZON + 1) if args.all_hours else DEFAULT_LEADS
    terrain = args.terrain or args.model[0].parent / "terrain.npy"
    coef = np.load(terrain, allow_pickle=False)
    sample = sample_maps(
        model, series, times, leads, coef, args.softness, upper=True, save_air=args.save_air
    )
    sample["source"] = json.dumps(
        {
            "inventory": site_signature(),
            "members": [digest(p) for p in args.model],
            "terrain": digest(terrain),
            "projection": SURFACE_PROJECTION,
            "softness": args.softness,
            "start": args.start,
            "end": args.end,
        }
    )
    np.savez(args.out.with_suffix(".npz"), **sample)
    report = summary(sample)
    args.out.with_suffix(".json").write_text(json.dumps(report, allow_nan=False, indent=2))
    display(report)
