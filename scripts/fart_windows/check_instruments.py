"""Read only the sealed forecasts and the independent hourly USCRN gauges."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from pipeline.plains import verify_reference
from pipeline.plains.archive import ROOT, catalog
from scripts.fart_agent import files as f
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit, gauges, instruments, verify

LOG = logging.getLogger(__name__)
PIN = "5e9a5ce1fd2653cdb0ddc6028682f3ca69d70c5d8e97350361927288340dbe42"


def sphere(rows: list) -> np.ndarray:
    lat, lon = np.deg2rad(np.array([[r["lat"], r["lon"]] for r in rows], dtype="d")).T
    return np.stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1
    )


def nearest(roster: list, ids: np.ndarray, eligible: np.ndarray, book: list) -> tuple:
    valid = np.flatnonzero(eligible)
    if len(valid) == 0:
        raise ValueError("Missing proxy sites")
    index = cKDTree(sphere([book[ids[i]] for i in valid]))
    chord, where = index.query(sphere(roster))
    km = 2 * 6371.0088 * np.arcsin(np.clip(chord / 2, 0, 1))
    return valid[where], km


def wet(inches: np.ndarray) -> np.ndarray:
    """Keep instrument precision. A 0.2 mm reading is below 0.01 inch."""
    if (inches < 0).any() or np.isinf(inches).any():
        raise ValueError("Bad rain record")
    return np.where(np.isfinite(inches), inches >= 0.01, np.nan)


def measured(roster: list, initial: np.ndarray) -> tuple:
    table = np.full((len(initial), 61, len(roster)), np.nan)
    target = initial[:, None] + np.arange(61)[None]
    sources = {}
    for i, p in enumerate(roster):
        src = ROOT / "crn_archive" / p["name"]
        digest = f.hash_file(src)
        station, time, amount = verify_reference.readings(src)
        if (
            station["wban"] != p["wban"]
            or abs(p["lon"] - station["lon"]) > 0.05
            or abs(p["lat"] - station["lat"]) > 0.05
            or f.hash_file(src) != digest
            or (np.diff(time) <= 0).any()
        ):
            raise ValueError("Station or archive mismatch")
        location = np.searchsorted(time, target)
        index = np.minimum(location, len(time) - 1)
        table[:, :, i] = np.where(time[index] == target, amount[index, 1], np.nan)
        sources[p["name"]] = digest
    return wet(table), sources


def run(root: Path) -> str:
    folder = ex.home(root) / "independent"
    rec = f.check(folder / "forecast.json", PIN)
    fixed = f.check(ex.home(root) / "issued.json", verify.ISSUE)
    if (
        rec["source"] != f.hash_file(Path(instruments.__file__))
        or rec["fit"] != verify.ISSUE
        or rec["instruments"] != instruments.inventory()
        or rec["data"] != f.hash_file(folder / "forecast.npz")
        or fixed["code"] != f.hash_file(Path(fit.__file__))
    ):
        raise ValueError("Different forecast")
    roster = rec["instruments"]
    fc = gauges.forecasts(root, 2026)
    with np.load(folder / "forecast.npz", allow_pickle=False) as z:
        dates = z["issued"]
        if not np.array_equal(dates, fc["issues"]):
            raise ValueError("Different comparison dates")
        low, high = fit.endpoints(z["hourly"], 3)
        pred = z["chance"]
    for a, b in fit.PARTS:
        w = fixed["weights"]["3"][fit.key(a, b)]["weight"]
        part = np.s_[:, a // 3 : b // 3]
        np.testing.assert_allclose(
            pred[part], low[part] * (1 - w) + high[part] * w, rtol=0, atol=1e-14
        )
    loc, km = nearest(roster, fc["ids"], fc["gauges"], catalog()["surface"])
    history = fit.history(root, fc)[gauges.WIDTHS.index(3)]
    local = history[gauges.buckets(fit.closes(dates, 3))][:, :, loc]
    value, sources = measured(roster, dates)
    y = fit.evaluate_target(value[:, 1:], value[:, 0], 3)
    archive = {
        "forecast": pred,
        "max": low,
        "independent": high,
        "climate": local,
        "hold": np.broadcast_to(value[:, 0:1], y.shape),
    }
    boot = verify.draws(len(dates))
    report = {}
    order = {}
    for a, b in fit.BANDS:
        section = np.s_[:, a // 3 : b // 3]
        prob = {k: v[section] for k, v in archive.items()}
        tag = fit.key(a, b)
        report[tag] = verify.probability(y[section], prob, boot)
        order[tag] = verify.timing(y[section], prob, value[:, a:b:12], boot)
    return f.record(
        folder / "report.json",
        {
            "forecast": PIN,
            "sources": sources,
            "stations": len(roster),
            "active": int(np.isfinite(y).any((0, 1)).sum()),
            "date_count": len(dates),
            "windows": report,
            "ordering": order,
            "proxy_km": np.percentile(km, [0, 50, 90, 100]).tolist(),
            "proxy_ids": fc["ids"][loc].tolist(),
            "threshold_in": 0.01,
            "code": f.hash_file(Path(__file__)),
            "reader": f.hash_file(Path(verify_reference.__file__)),
            "metric": f.hash_file(Path(verify.__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Independent observations %s", run(**vars(p.parse_args())))
