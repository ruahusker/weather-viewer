"""Secondary same-pixel weather check on the previously archived FART drivers.

Reconstruct the archived grid response, terrain and QPF modules at ASOS
locations. This is not the complete live analysis and publication chain.
Use only with a sealed replay. Never send the values back to a forecaster.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import records
from scripts.fart_agent import files as f
from scripts.fart_analysis import drivers
from scripts.fart_astra import archive as inputs
from scripts.fart_astra import runner as r
from scripts.fart_astra import (
    schedule,
    score,
    seal,
    verify,
)
from scripts.fart_moisture import points
from scripts.fart_moisture.surface_pairs import Observations

LOG = logging.getLogger(__name__)
DRIVERS = "40fcc35a3ced34e70deead7968140b6bfe6b6ba7be19adf51525028d08666e12"
ORDER = ("temp", "dew", "speed", "gust", "mslp", "rain", "six_hour", "qpf")
VARIABLES = (
    "n",
    "absolute",
    "error",
    "squared",
    "observed",
    "issued",
    "wet",
    "wet_forecast",
    "hits",
    "wet_abs",
    "dry_total",
)
INCH = 25.4


def guide(root: Path, t: int, meta: dict, grid: points.SiteGrid) -> tuple:
    if r.sha(drivers.archive(root, t)) != meta["driver"]:
        raise ValueError("Changed station forecast")
    if meta["extension"] and r.sha(root / "bridge" / f"{t}.npy") != meta["extension"]:
        raise ValueError("Changed profile extension")
    d = drivers.Driver.load(root, t)
    w0 = grid.begin(d.obs[None], t, drivers.HOURS, d.surface, d.raw, d.air)
    rows = []
    for h in range(1, 61):
        _, _, (x, liquid, _) = grid.prepare(
            w0, t, h, d.surface[h], d.raw[h], d.air[h], True
        )
        rows.append(
            np.stack(
                [
                    (x[:, 0] - 32) / 1.8,
                    (x[:, 1] - 32) / 1.8,
                    x[:, 4] * 0.44704,
                    x[:, 5] * 0.44704,
                    x[:, 6] + 1000,
                    np.clip(liquid, 0, 8) * INCH,
                ]
            )
        )
    return d.obs, np.stack(rows).astype("d")


def recovery(arrays: np.ndarray) -> np.ndarray:
    series = {k: arrays[1:61, i].astype("d") for i, k in enumerate(r.KEYS)}
    series["speed"] = np.hypot(series["u"], series["v"])
    if not np.allclose(
        np.cumsum(series["rain"], axis=0), series["qpf"], atol=0.0002, rtol=2e-6
    ):
        raise ValueError("Storm totals failed")
    return np.stack([series[k] for k in ORDER[:6]], axis=1)


def amounts(fields: np.ndarray) -> np.ndarray:
    if fields.ndim != 3 or fields.shape[1] != 6:
        raise ValueError("Require consecutive hourly weather")
    precip = fields[:, 5]
    acc = np.cumsum(precip, axis=0)
    six = np.full_like(acc, np.nan)
    six[5:] = np.lib.stride_tricks.sliding_window_view(precip, 6, axis=0).sum(axis=-1)
    return np.concatenate((fields, six[:, None], acc[:, None]), axis=1)


def counts(actual: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    if forecasts.shape != (3, *actual.shape) or actual.shape[1] != len(ORDER):
        raise ValueError("Aligned station matrices required")
    good = np.isfinite(actual)
    if not np.isfinite(forecasts[:, good]).all():
        raise ValueError("Missing station forecast")

    def total(a: np.ndarray) -> np.ndarray:
        return np.where(good[None], np.broadcast_to(a, forecasts.shape), 0).sum(-1)

    err = forecasts - actual
    wet = actual >= 0.01 * INCH
    yes = forecasts >= 0.01 * INCH
    return np.stack(
        (
            total(good),
            total(abs(err)),
            total(err),
            total(err * err),
            total(actual),
            total(forecasts),
            total(wet),
            total(yes),
            total(yes & wet),
            total(abs(err) * wet),
            total(forecasts * (~wet)),
        ),
        axis=-1,
    ).transpose(1, 0, 2, 3)


def run(j: Path, pin: str) -> str:
    root, receipt, plan = verify.locked(j, pin)
    control = r.read(j / "storm/reserve/stations-receipt.json", DRIVERS)
    if r.sha(Path("data/plains/conus/sites.json")) != schedule.CATALOG:
        raise ValueError("Different inventory")
    ids = np.array(plan["station_ids"])
    gauges = np.array(plan["gauges"])
    if (
        ids.shape != (r.SITES,)
        or len(set(ids)) != len(ids)
        or ids[0] < 0
        or np.any(np.diff(ids) <= 0)
    ):
        raise ValueError("Station order")
    i, k = np.unravel_index(plan["station_pixels"], r.SHAPE)
    grid = points.SiteGrid(points.Weights(), {"rows": i.tolist(), "cols": k.tolist()})
    observed = Observations(2026, ids)
    series = []
    visits = {}
    for t in inputs.CALENDAR:
        now, guide_values = guide(j, t, control["files"][str(t)], grid)
        at = t - observed.start
        if (
            at < 0
            or at + 60 >= len(observed.data)
            or not np.array_equal(observed.data[at], now, equal_nan=True)
        ):
            raise ValueError("Archived site order or issue changed")
        raw = observed.data[at + 1 : at + 61, ids].astype("d")
        live = observed.gauge[at + 1 : at + 61, ids] & gauges
        scans = [score.surface(a, m) for a, m in zip(raw, live, strict=True)]
        measurements = amounts(np.array([[s[q] for q in ORDER[:6]] for s in scans]))
        refs = [amounts(guide_values)]
        for mode in seal.MODES:
            path = root / "results" / mode / r.stamp(t) / "sample.npz"
            _, x = seal.ensure_arrays(path, receipt["records"][str(t)][mode]["sample"])
            refs.append(amounts(recovery(x)))
        values = counts(measurements, np.stack(refs))
        series.append(values)
        import hashlib

        visits[str(t)] = hashlib.sha256(raw.tobytes() + live.tobytes()).hexdigest()
        LOG.info("Verified %s (%d/30)", r.stamp(t), len(series))
    out = root / "station-counts.npz"
    data = f.arrays(
        out, {"values": np.stack(series), "dates": np.array(inputs.CALENDAR)}
    )
    return r.save(
        root / "station-counts.json",
        {
            "counts": data,
            "inputs": DRIVERS,
            "seal": pin,
            "ids": len(ids),
            "gauges": int(gauges.sum()),
            "rules": records.GAUGE_QC,
            "stations": visits,
            "variables": VARIABLES,
            "fields": ORDER,
            "sites": schedule.CATALOG,
            "code": r.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("pin")
    LOG.info("Matched sites %s", run(**vars(p.parse_args())))
