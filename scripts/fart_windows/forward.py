"""Evaluate only complete, future periods of the frozen December 28 20Z sample."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import direct_surface as station
from scripts.fart_astra import prospective
from scripts.fart_windows import (
    coherence,
    consistency_check,
    extract,
    fit,
    gauges,
    verify,
)

LOG = logging.getLogger(__name__)
START = datetime.strptime(prospective.ISSUE, "%Y%m%d%H").replace(tzinfo=UTC)
INCH = 25.4
FIRST = 4


def slots(hours: int, width: int) -> np.ndarray:
    if width not in (3, 6) or not 1 <= hours <= 24:
        raise ValueError("Outside the 20Z comparison")
    ids = np.arange(hours // width)
    return ids[ids * width >= FIRST - 1]


def event(values: np.ndarray) -> np.ndarray:
    """Any one reported hour reaching the threshold, not the aggregate depth."""
    if values.ndim != 3 or np.isinf(values).any() or (values < 0).any():
        raise ValueError("Expected hourly precipitation in mm")
    return np.where(
        np.isfinite(values).all(1), (np.round(values, 6) >= 0.01 * INCH).any(1), np.nan
    )


def totals(y: np.ndarray, odds: dict, deterministic: dict) -> dict:
    ok = np.isfinite(y)
    if any(
        v.shape != y.shape
        or not np.isfinite(v[ok]).all()
        or np.any((v[ok] < 0) | (v[ok] > 1))
        for v in (*odds.values(), *deterministic.values())
    ):
        raise ValueError("Incomparable wet probabilities")
    if not np.isin(y[ok], [0, 1]).all() or not ok.any():
        raise ValueError("Need measured events")
    yes = ok & (y == 1)
    continuous = {}
    for name, v in odds.items():
        continuous[name] = {
            "brier": float(np.mean(np.square(y[ok] - v[ok]))),
            "expected": float(v[ok].sum()),
            "mean": float(np.mean(v[ok])),
        }
    binary = {}
    for name, v in deterministic.items():
        if not np.isin(v[ok], [0, 1]).all():
            raise ValueError("Expected binary wet claims")
        hit = int((yes & (v == 1)).sum())
        false = int((ok & ~yes & (v == 1)).sum())
        n = int(yes.sum())
        binary[name] = {
            "hits": hit,
            "misses": n - hit,
            "false": false,
            "csi": verify.divide(hit, n + false),
            "detection": verify.divide(hit, n),
            "false_share": verify.divide(false, hit + false),
        }
    return {
        "n": int(ok.sum()),
        "events": int(yes.sum()),
        "observed": float(yes.sum() / ok.sum()),
        "probability": continuous,
        "amount_calls": binary,
    }


def compute(
    width: int,
    periods: np.ndarray,
    measure: dict,
    prob: np.ndarray,
    normal: np.ndarray,
    hourly: np.ndarray,
) -> dict:
    # Observation into hour h has index h-1 in the issued forecast.
    if (
        periods.ndim != 1
        or not len(periods)
        or (periods * width + 1 < FIRST).any()
        or np.any(np.diff(periods) != 1)
    ):
        raise ValueError("Exclude partial or previously started periods")
    ix = periods[:, None] * width + np.arange(width)
    launch = measure["hold"]["rain"][0]
    obs = event(measure["observed"]["rain"][ix])
    truth = np.where(np.isfinite(launch), obs, np.nan)
    values = {k: event(measure[k]["rain"][ix]) for k in ("r29a", "astra")}
    prior = event(measure["hold"]["rain"][ix])
    values["persistence"] = prior
    odds = {
        "forecast": prob[periods],
        "seasonal": normal[periods],
        "max_hourly": hourly[ix].max(1),
    }
    out = totals(truth, odds, values)
    bands = {}
    for j, slot in enumerate(periods):
        key = fit.key(int(slot) * width, (int(slot) + 1) * width)
        bands[key] = totals(
            truth[j],
            {k: v[j] for k, v in odds.items()},
            {k: v[j] for k, v in values.items()},
        )
    out["periods"] = bands
    return out


def run(root: Path, lab: Path, report: Path, pin: str, surface: str) -> str:
    w = extract.home(root)
    primary = f.check(report, pin)
    history = f.check(report.with_name("surface-" + report.name), surface)
    n = primary["hours"]
    when = f.check(w / "aligned/prediction.json", consistency_check.LOCK)
    archive = f.check(w / "current/sample.json", coherence.PREVIEW)
    if (
        primary["issue"] != prospective.ISSUE
        or primary["control"] != archive["control"]
        or primary["prospective_from"] != 1
        or archive["stamp"] != prospective.ISSUE
        or f.hash_file(w / "current/sample.npz") != archive["sample"]
        or archive["fit"] != verify.ISSUE
        or when["sample"] != coherence.PREVIEW
        or history["report"] != pin
        or history["hours"] != n
        or history["source"] != f.hash_file(Path(station.__file__))
        or not 6 <= n <= 24
    ):
        raise ValueError("Different launch or forecast")
    if not (
        START
        < datetime.fromisoformat(archive["time"])
        <= datetime.fromisoformat(when["built"])
        < START + timedelta(hours=FIRST - 1)
    ):
        raise ValueError("Forecast created after period began")
    data, ts, obs = station.extract(lab, report, pin, Path("data/plains/conus"))
    if (
        ts != archive["stamp"]
        or obs != history["inputs"]
        or station.comparison(data) != history["paired"]
    ):
        raise ValueError("Different direct comparison")
    with np.load(w / "current/sample.npz", allow_pickle=False) as s:
        np.testing.assert_allclose(
            s["precip"][:n] * INCH, data["r29a"]["rain"], atol=2.0e-6, rtol=0
        )
        np.testing.assert_array_equal(s["ids"], extract.sites(root)["station_ids"])
        climatology = fit.history(root, {"ids": s["ids"]})
        hourly = s["pop_1h"]
    forecast = consistency_check.predictions(w)
    result = {}
    for width, key in ((3, "sample"), (6, "sample6")):
        periods = slots(n, width)
        if len(periods):
            target = fit.closes(np.array([int(START.timestamp() / 3600)]), width)[0]
            norm = climatology[gauges.WIDTHS.index(width)][gauges.buckets(target)]
            result[str(width)] = compute(
                width, periods, data, forecast[key][0], norm, hourly
            )
    return f.record(
        w / "current" / ("periods-" + report.name),
        {
            "source": f.hash_file(Path(__file__)),
            "issued": consistency_check.LOCK,
            "score": pin,
            "surface": surface,
            "hours": n,
            "start": ts,
            "first": FIRST,
            "reports": [x["surface"] for x in primary["sources"]],
            "windows": result,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lab", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("pin")
    p.add_argument("surface")
    LOG.info("Forward precipitation %s", run(**vars(p.parse_args())))
