"""Public scorecards built from the verification archive only, outside inference."""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


CHANGES = ("temp_2m", "dewpoint_2m", "wind_speed", "mslp")
# threshold, event direction for contingency counts
EVENTS = {
    "temp_2m": (32, "≤"), "wind_speed": (20, "≥"), "precip_6h": (.01, "≥"),
    "snow_depth": (1, "≥"), "rh": (90, "≥"), "spread": (3, "≤"),
}


def moisture(t: np.ndarray, td: np.ndarray, key: str) -> np.ndarray:
    """Compute independently for each forecast and verifying observation."""
    if key == "spread":
        return t - td
    c, d = (t - 32) / 1.8, (td - 32) / 1.8
    return np.clip(100 * np.exp(17.625 * (d / (243.04 + d) - c / (243.04 + c))), 0, 100)


def field(archive: dict, model: str, lead: int, key: str, times: list, earlier: dict) -> dict:
    """Six-hour tendencies must be from one initialization, never a newer cycle."""
    def get(metric: str, lag: int = 0) -> dict:
        return archive.get((model, lead - lag, metric), {})

    if key in ("spread", "rh"):
        t, td = get("temp_2m"), get("dewpoint_2m")
        return {v: moisture(t[v], td[v], key) for v in times if v in t and v in td}
    if key.startswith("change_"):
        metric = key[7:]
        cur, prev = get(metric), get(metric, 6)
        return {v: cur[v] - prev[earlier[v]] for v in times if v in cur and earlier[v] in prev}
    return get(key)


def score(forecast: np.ndarray, truth: np.ndarray, key: str) -> dict:
    """Both arrays are finite and on the same station-time mask."""
    err = forecast.astype(np.float64) - truth
    result = {
        "mae": round(float(np.mean(np.abs(err))), 5),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 5),
        "bias": round(float(err.mean()), 5),
    }
    if key in EVENTS:
        cutoff, sign = EVENTS[key]
        test = np.less_equal if sign == "≤" else np.greater_equal
        yes, actual = test(forecast, cutoff), test(truth, cutoff)
        result.update(hits=int((yes & actual).sum()), misses=int((~yes & actual).sum()),
                      false=int((yes & ~actual).sum()))
    return result


def trend(valid: list, mask: np.ndarray, y: np.ndarray, forecasts: tuple, hourly: bool) -> list:
    """Pool signed, absolute and squared errors by UTC day (hour for the 24h tab)."""
    keys = [t if hourly else t[:8] for t in valid]
    starts = [i for i, k in enumerate(keys) if not i or k != keys[i - 1]]
    counts = np.add.reduceat(mask.sum(axis=1), starts)
    groups = [[keys[i], int(n)] for i, n in zip(starts, counts)]
    for forecast in forecasts:
        err = np.where(mask, forecast.astype(np.float64) - y, 0)
        for metric, values in (("mae", np.abs(err)), ("rmse", err * err), ("bias", err)):
            means = np.add.reduceat(values.sum(axis=1), starts) / np.maximum(counts, 1)
            if metric == "rmse":
                means = np.sqrt(means)
            for group, mean in zip(groups, means):
                group.append(round(float(mean), 5))
    return [g for g in groups if g[1]]


def summarize(times: list, truth: dict, fart: dict, peer: dict | None, key: str,
              hourly: bool = False) -> dict | None:
    valid = [t for t in times if t in truth and t in fart and (peer is None or t in peer)]
    if not valid:
        return None
    y, a = (np.stack([source[t] for t in valid]) for source in (truth, fart))
    mask = np.isfinite(y) & np.isfinite(a)
    if peer is not None:
        b = np.stack([peer[t] for t in valid])
        mask &= np.isfinite(b)
    if not mask.any():
        return None
    rows = np.flatnonzero(mask.any(axis=1))
    result = dict(n=int(mask.sum()), hours=len(rows), start=valid[rows[0]], end=valid[rows[-1]],
                  fart=score(a[mask], y[mask], key))
    if peer is not None:
        result["peer"] = score(b[mask], y[mask], key)
    else:
        err = np.where(mask, a - y, 0)
        count = mask.sum(axis=0)
        bias, mae = err.sum(axis=0), np.abs(err).sum(axis=0)
        result["sites"] = [[int(i), int(count[i]), round(float(bias[i] / count[i]), 4),
                            round(float(mae[i] / count[i]), 4)] for i in np.flatnonzero(count)]
    result["trend"] = trend(valid, mask, y, (a, b) if peer is not None else (a,), hourly)
    return result


def publish(directory: Path, now: datetime, windows: tuple, stations: list,
            data: dict, obs: dict, summary: dict) -> None:
    """Build one static file per time range so browsers never query SQLite."""
    metrics = {**summary["metrics"], "rh": {"label": "Relative humidity", "unit": "%"},
               "spread": {"label": "Dewpoint spread", "unit": "°F"}}
    for k in CHANGES:
        metrics["change_" + k] = dict(metrics[k], label=metrics[k]["label"] + " · 6h change")
    for key, event in EVENTS.items():
        if key in metrics:
            metrics[key] = dict(metrics[key], event=event)
    observations = {}
    for v, fields in obs.items():
        for name, arr in fields.items():
            for lag in (0, -6):
                observations.setdefault(("obs", lag, name), {})[v] = arr
    fmt = "%Y%m%d%H"
    times = sorted(t for t in obs if t <= now.strftime(fmt))
    earlier = {t: (datetime.strptime(t, fmt) - timedelta(hours=6)).strftime(fmt) for t in times}
    for window, hours in windows:
        begin = (now - timedelta(hours=hours - 1)).strftime(fmt)
        selected = [t for t in times if t >= begin]
        scores = {}
        for metric in metrics:
            truth = field(observations, "obs", 0, metric, selected, earlier)
            scores[metric] = {}
            for lead in summary["leads"]:
                fart = field(data, "plains", lead, metric, selected, earlier)
                solo = summarize(selected, truth, fart, None, metric, hours == 24)
                if solo is None:
                    continue
                group = {"plains": solo}
                for model in summary["models"]:
                    if model != "plains":
                        peer = field(data, model, lead, metric, selected, earlier)
                        pair = summarize(selected, truth, fart, peer, metric, hours == 24)
                        if pair:
                            group[model] = pair
                scores[metric][lead] = group
        card = dict(updated=summary["updated_utc"], window=window, begin=begin,
                    stations=[[s["id"], round(s["lat"], 4), round(s["lon"], 4)] for s in stations],
                    models=summary["models"], metrics=metrics, leads=summary["leads"], scores=scores)
        path = directory / f"fart-{window}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(card, separators=(",", ":"), allow_nan=False))
        os.chmod(tmp, 0o644)
        tmp.replace(path)
