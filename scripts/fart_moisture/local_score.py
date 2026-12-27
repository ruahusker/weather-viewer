"""Out-of-sample transfer of CWOP calibration to airports and control sites."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.cwop import dewpoint
from scripts.fart_moisture import local_labels, local_test, local_weather, reference_air
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write
from scripts.fart_moisture.surface_scores import records
from scripts.fart_moisture.terrain_trials import LOCATIONS

LOG = logging.getLogger(__name__)


def independent(base: Path, sites: list, valid: np.ndarray) -> tuple[np.ndarray, dict]:
    """No reference data used in selecting or calibrating an adjustment."""
    data = np.full((len(valid), len(sites), 2), np.nan, "f")
    inventory = {}
    for k, site in enumerate(sites):
        file = base / "climate" / f"{site['wban']}.npz"
        if not file.exists():
            continue
        with np.load(file, allow_pickle=False) as a:
            if (
                int(a["version"]) != reference_air.VERSION
                or str(a["wban"]) != site["wban"]
                or site["file"].replace("CRNH0203-", "CRNS0101-05-") != str(a["source"])
            ):
                raise ValueError("Unexpected reference")
            times, values = a["valid"], a["values"]
            if values.shape != (len(times), 2) or np.any(np.diff(times) <= 0):
                raise ValueError("Mismatched sensor data")
            ix = np.searchsorted(times, valid).clip(0, len(times) - 1)
            ok = times[ix] == valid
            air, humidity = values[ix[ok]].T
            t = air * 1.8 + 32
            data[ok, k] = np.column_stack([t, dewpoint(t, humidity)])
            inventory[site["wban"]] = [str(a["sha"]), sha(file)]
    if np.isfinite(data[..., 1]).any(0).sum() < 90:
        raise ValueError("Too few reference stations")
    return data, inventory


def summarize(
    valid: np.ndarray, obs: np.ndarray, pred: np.ndarray, select: np.ndarray
) -> dict:
    """Aggregate all four issue times and every station into valid-hour blocks."""
    if (
        pred.shape[:3] != select.shape
        or pred.shape[-2:] != (len(local_test.ARMS), 2)
        or obs.shape != (len(valid), select.shape[2], 2)
    ):
        raise ValueError("Mismatched support")
    names = local_test.ARMS
    d = {}
    for channel, key in enumerate(["temperature", "dewpoint"]):
        y = obs[:, None, :, channel]
        count = select & np.isfinite(y)
        n = count.sum((1, 2))
        chosen = n > 0
        if chosen.sum() < 8:
            raise ValueError("Insufficient hours")
        x = pred[..., channel]
        if not np.isfinite(x).all():
            raise ValueError("Incomplete forecast")
        sums = np.zeros((len(valid), len(names), 4), float)
        for k in range(len(names)):
            e = np.where(count, x[..., k] - y, 0.0)
            for j, loss in enumerate([e, np.abs(e), np.square(e), np.abs(e) > 10]):
                sums[:, k, j] = loss.sum((1, 2), dtype=float)
        group, draw = records(valid[chosen], draws=6000)
        blocks = np.zeros((draw.shape[1], len(names), 4))
        days = np.zeros(draw.shape[1])
        np.add.at(blocks, group, sums[chosen])
        np.add.at(days, group, n[chosen])
        draw = np.vstack([np.ones(len(days)), draw])
        values = (draw @ blocks.reshape(len(days), -1)).reshape(
            len(draw), len(names), 4
        ) / (draw @ days)[:, None, None]
        values[:, :, 2] = np.sqrt(values[:, :, 2])
        totals = {
            "n": int(n.sum()),
            "hours": int(chosen.sum()),
            "weeks": len(days),
            "methods": {},
        }
        for m, name in enumerate(names):
            score = {}
            for i, metric in enumerate(["bias", "mae", "rmse", "large"]):
                gap = values[:, m, i] - values[:, 0, i]
                score[metric] = float(values[0, m, i])
                score[metric + "_delta"] = [
                    float(gap[0]),
                    *np.percentile(gap[1:], [2.5, 97.5]).tolist(),
                ]
            totals["methods"][name] = score
        d[key] = totals
    return d


def evaluate(root: Path, plan: Path, year: int) -> dict:
    settings = json.loads(plan.read_bytes())
    f = root / f"local-eval-{year}.npz"
    log = root / f"local-eval-{year}.json"
    if (
        year not in (2025, 2026)
        or plan.read_bytes() != log.read_bytes()
        or settings["positions"] != LOCATIONS
        or sha(root / "positions.json") != LOCATIONS
        or sha(f) != settings["forecasts"]
        or settings["code"] != sha(Path(local_test.__file__))
        or settings["weather"] != sha(Path(local_weather.__file__))
        or settings["year"] != year
        or settings["calibration"] != local_test.PIN
    ):
        raise ValueError("Unfrozen forecasts")
    sites = json.loads((root / "positions.json").read_bytes())
    with np.load(f, allow_pickle=False) as a:
        if (
            tuple(a["arms"]) != local_test.ARMS
            or int(a["year"]) != year
            or str(a["code"]) != settings["code"]
        ):
            raise ValueError("Incorrect evaluation arms")
        valid, hs, sel, dist, p, cases = [
            a[k] for k in ("valid", "leads", "unused", "dist", "data", "cases")
        ]
    if (
        int(sel.sum()) != settings["eligible"]
        or len(valid) != settings["dates"]
        or not np.all(np.diff(valid) > 0)
        or not np.array_equal(hs, np.stack([local_weather.leads(t) for t in valid]))
    ):
        raise ValueError("Unexpected time window")
    source = root / "cells" / str(year) / "labels.npz"
    with np.load(source, allow_pickle=False) as z:
        if (
            int(z["year"]) != year
            or bool(z["pilot"])
            or str(z["code"]) != sha(Path(local_labels.__file__))
            or not np.array_equal(z["valid"], valid)
            or not np.array_equal(z["forecast"], cases)
        ):
            raise ValueError("Wrong outcome pairing")
        a = z["airport"][..., :2]
        b = z["volunteer"]
    ref = len(a[0])
    end = ref + len(sites["reference"])
    sensors = {"airport": (slice(0, ref), a), "private": (slice(end, None), b)}
    report = {
        "year": year,
        "forecast_hash": sha(f),
        "station_data": sha(source),
        "plan": sha(plan),
    }
    if year == 2026:
        obs, inventory = independent(root, sites["reference"], valid)
        sensors["reference"] = (slice(ref, end), obs)
        report["climate"] = inventory
    eligible = np.broadcast_to(sel[:, None, None], p.shape[:3])
    for label, (section, ob) in sensors.items():
        keep = eligible[:, :, section]
        v = p[:, :, section]
        subsets = {
            "eligible": keep,
            "early": keep & (hs <= 13)[..., None],
            "late": keep & (hs >= 14)[..., None],
            "all": np.ones_like(keep),
        }
        if label != "airport":
            subsets.update(
                {
                    "near": keep & (dist[:, None, section] < 30),
                    "far": keep & (dist[:, None, section] >= 30),
                }
            )
        report[label] = {k: summarize(valid, ob, v, ix) for k, ix in subsets.items()}
        m = report[label]["eligible"]["dewpoint"]
        LOG.info(
            "Dew point %s %s %.4f %.4f %s",
            label,
            m["n"],
            m["methods"]["release"]["mae"],
            m["methods"]["candidate"]["mae"],
            m["methods"]["candidate"]["mae_delta"],
        )
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plan", type=Path)
    p.add_argument("year", type=int)
    a = p.parse_args()
    output = evaluate(a.root, a.plan, a.year)
    write(a.root / f"local-score-{a.year}.json", output)
