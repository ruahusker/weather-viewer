"""Independent 24-hour snowfall checks against explicitly reported COOP snow.

Use the frozen surface and upper-air networks, interpolation, spatial/lead
calibration and forecast soundings. Exclude live-only corrections, which are
not available historically. Never substitute missing snowfall reports with 0.
The 2026 observations here are solely for evaluating preselected methods.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from ..weather_indices import snow_ratio
from .columns import surface_anchor
from .coverage import EXTENDED, HORIZON, NATIONAL
from .daily_reports import reports
from .domain import WIDTH
from .forecast import constrain, interpolate_profiles
from .interpolation import Analysis
from .observations import instant
from .products import temperatures
from .records import History
from .release import Release, digest
from .training import parse_date
from .winter import snow_fraction, warmest_k

LOG = logging.getLogger(__name__)
LEADS = (24, 42, 60)
METHODS = ("snow_10to1_24hr", "kuchera_24hr")
PAIR = np.dtype(
    [
        ("end", "<i8"),
        ("station", "S11"),
        ("lead", "i1"),
        ("actual", "<f4"),
        *((key, "<f4") for key in METHODS),
    ]
)


def snowfall(
    model: Release,
    analysis: Analysis,
    fields: np.ndarray,
    profiles: np.ndarray,
    end: int,
    lead: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a 24-hour forecast, including its initial wet-bulb endpoint."""
    n = len(analysis.elev)
    leads = np.arange(lead - 24, lead + 1)
    times = end - lead + leads
    interp = analysis.surface(fields[leads], times, model.terrain)
    f = model.calibration.apply(constrain(interp), leads, times, analysis.layout)
    wet = temperatures(f, analysis.elev)["wet_bulb_2m"]
    fraction = snow_fraction((wet - 32) / 1.8)
    liquid = f[1:, :, 10] * f[1:, :, 11] * (fraction[1:] + fraction[:-1]) * 0.5

    levels = profiles[leads[1:]]
    upper = analysis.aloft @ levels.transpose(1, 0, 2, 3).reshape(levels.shape[1], -1)
    upper = upper.reshape(n, 24, 8, 5).transpose(1, 0, 2, 3).reshape(-1, 8, 5).copy()
    valid = np.repeat(times[1:], n)
    surface = surface_anchor(
        f[1:].reshape(n * 24, -1), np.tile(analysis.elev, 24), upper
    )
    if model.layers is not None:
        model.layers.reconcile(surface, upper, valid, np.repeat(leads[1:], n))
    ratios = np.empty(n * 24, np.float32)
    for i in range(0, len(surface), 8192):
        block = slice(i, i + 8192)
        column = model.vertical.profile(surface[block], upper[block], valid[block])
        ratios[block] = snow_ratio(warmest_k(surface[block], column))
    return liquid.sum(0) * 10, (liquid * ratios.reshape(24, n)).sum(0)


def replay(model: Release, first: int, last: int) -> np.ndarray:
    """Sample reporting clocks independently of snowfall with equal inclusion probability."""
    measurements = reports(first, last, cooperative=True)
    days, day = np.unique(measurements["valid"] // 24, return_inverse=True)
    rng = np.random.default_rng(4173 + first)
    residue = rng.integers(6, size=len(days))[day]
    obs = measurements[
        (measurements["valid"] % 6 == residue) & np.isfinite(measurements["snow"])
    ]
    if not len(obs):
        return np.empty(0, PAIR)
    cells, ids = np.unique(obs["y"].astype(int) * WIDTH + obs["x"], return_inverse=True)
    analysis = Analysis(
        model.forecaster.ids,
        np.divmod(cells, WIDTH),
        softness=model.manifest["softness"],
    )
    history = History.load(first - max(LEADS) - 48, last - 1)
    data = np.empty((len(LEADS), len(obs)), dtype=PAIR)
    data["end"], data["station"], data["actual"] = obs["valid"], obs["id"], obs["snow"]
    ends, indices = np.unique(obs["valid"], return_index=True)
    starts = np.unique(ends[:, None] - np.array(LEADS))
    cache = {}
    head = 0
    for j, end in enumerate(ends):
        cache = {t: arrays for t, arrays in cache.items() if t >= end - max(LEADS)}
        while head < len(starts) and starts[head] <= end - min(LEADS):
            issues = starts[head : head + 5]
            w = history.inputs(issues)
            surface, anchors = model.forecaster.predict(w)
            if model.air is not None:
                anchors = model.air.predict(w, anchors)
            profiles = interpolate_profiles(w, anchors)
            for i, issue in enumerate(issues):
                cache[issue] = surface[i], profiles[i]
            head += len(issues)
        sl = slice(indices[j], indices[j + 1] if j + 1 < len(indices) else None)
        rows, inverse = np.unique(ids[sl], return_inverse=True)
        sub = analysis.subset(rows)
        for k, lead in enumerate(LEADS):
            out = data[k, sl]
            out["lead"] = lead
            totals = snowfall(model, sub, *cache[end - lead], end, lead)
            for key, total in zip(METHODS, totals, strict=True):
                if not (np.isfinite(total) & (total >= 0)).all():
                    raise ValueError("Invalid snowfall")
                out[key] = total[inverse]
    LOG.info(
        "Through %s, %d initializations and %d explicit reports",
        instant(last - 1),
        len(starts),
        len(obs),
    )
    return data.ravel()


def summarize(pairs: np.ndarray) -> dict:
    """Report unconditional errors separately from snowy days and categorical misses."""
    out = {}
    for lead in LEADS:
        rows = pairs[pairs["lead"] == lead]
        y = rows["actual"].astype(float)
        if not np.any(y >= 1):
            raise ValueError("No measurable snow events for evaluation")
        x = {
            "count": len(y),
            "days": len(np.unique(rows["end"] // 24)),
            "stations": len(np.unique(rows["station"])),
            "mean_in": float(y.mean()),
        }
        for key in METHODS:
            pred = rows[key].astype(float)
            deviation = pred - y
            events = {}
            for amount in (0.1, 1, 3, 6):
                wet = y >= amount
                yes = pred >= amount
                hits = int((yes & wet).sum())
                events[str(amount)] = {
                    "observed": int(wet.sum()),
                    "forecast": int(yes.sum()),
                    "hits": hits,
                    "miss": int((wet & ~yes).sum()),
                    "false_alarm": int((yes & ~wet).sum()),
                    "csi": hits / int((wet | yes).sum()) if (wet | yes).any() else None,
                    "mae_in": float(abs(deviation[wet]).mean()) if wet.any() else None,
                    "mean_error_in": float(deviation[wet].mean())
                    if wet.any()
                    else None,
                }
            x[key] = {
                "mae_in": float(abs(deviation).mean()),
                "mean_error_in": float(deviation.mean()),
                "rmse_in": float(np.sqrt((deviation**2).mean())),
                "events": events,
            }
        out[str(lead)] = x
    return out


def main(release: Path, dest: Path, start: str, end: str) -> None:
    first, last = map(parse_date, (start, end))
    if (
        not NATIONAL
        or EXTENDED
        or HORIZON != 60
        or not parse_date("2026-01-04") <= first < last
    ):
        raise ValueError(
            "Use the original national verification grid and held-out dates"
        )
    model = Release.load(release)
    if model.calibration.cutoff >= first - max(LEADS) or model.vertical is None:
        raise ValueError("Forecast would overlap calibration or lacks soundings")
    info = {
        "version": model.manifest["version"],
        "manifest": digest(release / "manifest.json"),
        "start": start,
        "end_exclusive": end,
        "sources": "COOP explicit daily snowfall",
        "coverage": "one randomly selected hour modulo six per day, fixed seed",
        "corrections": "frozen calibration only, excluding online and auxiliary adjustments",
    }
    dest.mkdir(parents=True, exist_ok=True)
    descriptor = dest / "inputs.json"
    if descriptor.exists() and json.loads(descriptor.read_text()) != info:
        raise ValueError("Changed inputs in existing verification folder")
    descriptor.write_text(json.dumps(info, indent=2))
    result = []
    for i in range(first, last, 24 * 28):
        path = dest / f"{i}.npy"
        if not path.exists():
            segment = replay(model, i, min(i + 24 * 28, last))
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as f:
                np.save(f, segment, allow_pickle=False)
            tmp.replace(path)
        result.append(np.load(path, allow_pickle=False))
    info["scores"] = summarize(np.concatenate(result))
    (dest / "winter.test.json").write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--start", default="2026-01-04")
    parser.add_argument("--end", default="2026-12-20")
    main(**vars(parser.parse_args()))
