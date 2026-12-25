"""Evaluate primary CWOP sensors at withheld ASOS locations and later times.

For F00 one quarter of the ASOS sites are withheld in rotation and excluded
from all quality checks and reference fields for that analysis. For F01–06
replay real gridded predictions using the issue-time reports. The test year
is only opened after the response has been frozen.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from . import cwop, cwop_data, pressure
from .archive import catalog
from .coverage import ROOT
from .observations import instant
from .records import History, coordinates, target_ids
from .verification import station_pixels

LOG = logging.getLogger(__name__)


def analysis(
    t: int,
    rows: np.ndarray,
    surface: np.ndarray,
    paired: tuple[np.ndarray, np.ndarray, np.ndarray],
    change: np.ndarray,
) -> np.ndarray:
    sites = catalog()["surface"]
    local = target_ids(sites, in_state=True)
    ids = np.array([i for i in local if sites[i]["asos"]], dtype=np.int32)
    # Keep the same folds at every date. Do not use any withheld value in QC.
    held = np.random.default_rng(3921).permutation(ids)
    coords = cwop.projected(coordinates(sites))
    blocks = []
    for test in np.array_split(held, 4):
        ref = cwop.Airports.build(surface, test)
        group = cwop.Neighborhood(rows, t, ref)
        base, gap = ref.estimate(coords[test])
        delta, taper = group.predict(coords[test])
        obs = surface[test, :2].astype(np.float32)
        obs[(gap > 150) | (gap < 3)] = np.nan
        barometers = pressure.Barometers(pressure.Reference.build(change, test), *paired)
        primary, difference, weight = barometers.predict(coords[test])
        baro = np.stack((primary, change[test], difference * weight), -1)
        surface_block = np.stack((base, obs, delta * taper[:, None]), -1)
        blocks.append(np.concatenate((surface_block, baro[:, None]), axis=1))
    return np.concatenate(blocks, axis=0)


def summarize(cases: np.ndarray, gain: np.ndarray) -> dict:
    base, observed, value = cases.transpose(2, 0, 1)
    corrected = base + gain * value
    corrected[:, 1] = np.minimum(corrected[:, 1], corrected[:, 0])
    result = {}
    for i, field in enumerate(("temp_f", "dew_f", "pressure_hpa")):
        good = np.isfinite(cases[:, i]).all(1)
        before = (base - observed)[good, i]
        after = (corrected - observed)[good, i]
        if not len(before):
            raise ValueError("No available verification targets")
        result[field] = {
            "reports": int(good.sum()),
            "influenced": int((np.abs(value[good, i]) > 0.01).sum()),
            "mae": float(np.abs(before).mean()),
            "adjusted_mae": float(np.abs(after).mean()),
            "rmse": float(np.mean(before**2) ** 0.5),
            "adjusted_rmse": float(np.mean(after**2) ** 0.5),
        }
    return result


def fit(cases: np.ndarray, limit: float) -> np.ndarray:
    base, observed, value = cases.transpose(2, 0, 1)
    # Robust through-origin response, shrunk towards zero for weak signals.
    residual = np.clip(observed - base, -7, 7)
    mask = np.isfinite(cases).all(-1)
    numer = np.where(mask, value * residual, 0).sum(0)
    denom = np.where(mask, value**2, 0).sum(0) + 125.0
    return (numer / denom).clip(0, limit).astype(np.float32)


def recent(first: int, last: int) -> None:
    blocks = []
    for t in range(first, last + 1):
        file = ROOT / "live/surface" / instant(t).strftime("%Y%m%d%H.npy")
        sample = cwop_data.packed(t)
        if not file.is_file() or not sample.is_file():
            continue
        rows = np.load(sample, allow_pickle=False)
        surface = np.load(file, allow_pickle=False)
        past = t - pressure.LAG
        p = ROOT / "live/surface" / instant(past).strftime("%Y%m%d%H.npy")
        if not p.exists() or not cwop_data.packed(past).exists():
            continue
        pair = pressure.paired(rows, np.load(cwop_data.packed(past), allow_pickle=False), t)
        change = pressure.asos(surface, np.load(p, allow_pickle=False))
        blocks.append(analysis(t, rows, surface, pair, change))
    n = len(blocks) // 2
    if n < 3:
        raise ValueError("Insufficient verification period")
    gain = fit(np.concatenate(blocks[:n]), 1.0)
    scores = summarize(np.concatenate(blocks[n:]), gain)
    LOG.info("Recent development only. %d cycles, gains %s, later scores %s", len(blocks), gain, scores)


def cases(
    year: int, members: list[Path], terrain: Path, calibration: Path
) -> tuple[list[np.ndarray], np.ndarray]:
    from .calibration import Calibration
    from .forecast import Forecaster, constrain
    from .interpolation import Analysis
    from .training import parse_date

    model = Forecaster(members)
    correction = Calibration.load(calibration)
    times = np.array(
        [
            t
            for t in cwop_data.archive_hours(year)
            if cwop_data.packed(t).exists() and cwop_data.packed(t - pressure.LAG).exists()
        ]
    )
    if len(times) < 80 or (
        year == 2026 and max(correction.cutoff, *(m["end"] for m in model.meta)) >= times[0]
    ):
        raise ValueError("Insufficient or overlapping CWOP verification hours")
    start = parse_date(f"{year}-01-01")
    data = History.load(start, int(times[-1]) + cwop.MAX_LEAD)
    sites = catalog()["surface"]
    ids = target_ids(sites, in_state=True)
    selected = np.array([sites[i]["asos"] for i in ids], bool)
    grid = Analysis(model.ids, station_pixels(sites, ids), upper=False)
    z = np.load(terrain, allow_pickle=False)
    points = cwop.projected(grid.layout.points[selected])
    leads = np.arange(1, cwop.MAX_LEAD + 1)
    initial, outlook = [], []
    for ix in range(0, len(times), 8):
        group = times[ix : ix + 8]
        valid = group[:, None] + leads
        window = data.inputs(group)
        raw, _ = model.predict(window, leads)
        base = grid.surface(raw.reshape(-1, *raw.shape[2:]), valid.ravel(), z)
        calibrated = correction.apply(
            constrain(base.reshape(len(group), len(leads), len(ids), -1)), leads, valid, grid.layout
        )
        for j, t in enumerate(group):
            rows = np.load(cwop_data.packed(t), allow_pickle=False)
            surface = window.surface[j, 0]
            prior = np.load(cwop_data.packed(t - pressure.LAG), allow_pickle=False)
            pair = pressure.paired(rows, prior, t)
            trend = pressure.asos(surface, data.surface[t - start - pressure.LAG])
            initial.append(analysis(t, rows, surface, pair, trend))
            ref = cwop.Airports.build(surface)
            delta, _ = cwop.Neighborhood(rows, t, ref).predict(points)
            # Use the measured altimeter trend anomaly as a predictor of
            # later sea-level pressure errors. Never equate the two quantities.
            _, anomaly, _ = pressure.Barometers(pressure.Reference.build(trend), *pair).predict(points)
            delta = np.column_stack((delta, anomaly))
            future = data.surface[valid[j] - start][:, ids[selected]][..., [0, 1, 6]]
            forecast = calibrated[j][:, selected][..., [0, 1, 6]]
            outlook.append(np.stack((forecast, future, np.broadcast_to(delta, future.shape)), -1))
        LOG.info("%d %d/%d issues", year, len(initial), len(times))
    return [np.stack(initial), *np.stack(outlook).transpose(1, 0, 2, 3, 4)], times


def evaluate(out: Path, year: int, members: list[Path], terrain: Path, calibration: Path) -> None:
    from .release import digest

    identities = [digest(p) for p in [*members, terrain, calibration]]
    testing = year == 2026
    if testing:
        model = cwop.Response.load(out)
        if model.info["inputs"] != identities:
            raise ValueError("CWOP was selected for different surface forecasts")
    data, times = cases(year, members, terrain, calibration)
    n = len(times) // 2
    gains, scores = [], []
    for h, block in enumerate(data):
        if testing:
            gain = model.gain[h]
            test = block
        else:
            gain = fit(np.concatenate(block[:n]), 0.45 if h else 1.0)
            test = block[n:]
            # Only retain changes that reduce both metrics in later months.
            # Require at least a 0.1 percent gain to avoid fitting noise.
            comparison = summarize(np.concatenate(test), gain)
            for i, field in enumerate(("temp_f", "dew_f", "pressure_hpa")):
                m = comparison[field]
                if m["adjusted_mae"] >= 0.999 * m["mae"] or m["adjusted_rmse"] >= m["rmse"]:
                    gain[i] = 0
        gains.append(gain.tolist())
        scores.append(summarize(np.concatenate(test), gain))
    result = {
        "version": cwop.VERSION,
        "gain": gains,
        "scores": scores,
        "inputs": identities,
        "year": year,
        "first": int(times[0]),
        "last": int(times[-1]),
        "heldout_asos_folds": 4,
        "verification_issues": len(times) if testing else len(times) - n,
        "test": testing,
    }
    target = out.with_suffix(".test.json") if testing else out
    target.write_text(json.dumps(result, allow_nan=False, indent=2))
    LOG.info("Response %s. F00 %s", gains, scores[0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recent", nargs=2, type=cwop_data.parse)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--members", type=Path, nargs="+")
    ap.add_argument("--terrain", type=Path)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--test", action="store_true")
    options = ap.parse_args()
    if options.recent:
        recent(*options.recent)
    else:
        evaluate(
            options.out,
            2026 if options.test else 2025,
            options.members,
            options.terrain,
            options.calibration,
        )
