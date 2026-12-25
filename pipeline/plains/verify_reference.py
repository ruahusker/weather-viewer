"""External check of the gridded forecast at independent NOAA USCRN instruments.

All reference data stay in the verifier. Use only T_CALC, the thermometer
reading for the final five minutes of the hour, and P_CALC, the observed
hourly gauge total. Times are hour-ending UTC. No training code imports this
module or reads these files. Credit Diamond et al. (2013), USCRN.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
from scipy.spatial import cKDTree

from .archive import AGENT, ROOT, catalog
from .calibration import Calibration
from .coverage import HORIZON, NATIONAL, STATES
from .domain import pixel
from .evaluation import average, weekly_uncertainty
from .forecast import Forecaster, constrain
from .interpolation import Analysis, xy
from .observations import hour, instant
from .records import History, coordinates
from .training import TrainingBudget, parse_date
from .verification import DEFAULT_LEADS, binary_scores, station_pixels

LOG = logging.getLogger(__name__)
CACHE = ROOT / "crn_archive"
BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/hourly02"
STATIONS = (
    "IA_Des_Moines_17_E",
    "KS_Manhattan_6_SSW",
    "KS_Oakley_19_SSW",
    "MO_Chillicothe_22_ENE",
    "MO_Joplin_24_N",
    "MO_Salem_10_W",
    "NE_Harrison_20_SSE",
    "NE_Lincoln_11_SW",
    "NE_Lincoln_8_ENE",
    "NE_Whitman_5_ENE",
)


def readings(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    """Read measured channels by NCEI column number, preserving missingness."""
    raw = path.read_bytes()
    # NCEI occasionally leaves an entire fixed-width record zero-filled.
    # Drop only such records. Explicit timestamps preserve the missing hour.
    if b"\0" in raw:
        width = raw.index(b"\n") + 1
        null = b"\0" * width
        if len(raw) % width or any(
            b"\0" in raw[i : i + width] and raw[i : i + width] != null for i in range(0, len(raw), width)
        ):
            raise ValueError(f"Partially damaged record in {path}")
        LOG.warning("Excluding %d empty instrument records in %s", raw.count(null), path.name)
        raw = raw.replace(null, b"")
    a = np.loadtxt(BytesIO(raw), usecols=[0, 1, 2, 6, 7, 8, 12], ndmin=2)
    first = datetime.strptime(f"{a[0, 1]:08.0f}{a[0, 2]:04.0f}", "%Y%m%d%H%M").replace(tzinfo=UTC)
    day, inv = np.unique(a[:, 1].astype(int), return_inverse=True)
    start = np.array([hour(datetime.strptime(str(d), "%Y%m%d").replace(tzinfo=UTC)) for d in day])
    stamps = start[inv] + a[:, 2].astype(int) // 100
    if (
        np.any(a[:, 2] % 100)
        or np.any(a[:, 2] > 2300)
        or stamps[0] != hour(first)
        or not np.all(np.diff(stamps) > 0)
        or np.ptp(a[:, 0])
        or np.max(np.ptp(a[:, 3:5], axis=0)) > 0.05
    ):
        raise ValueError(f"Inconsistent reference station or times in {path}")
    meta = {"wban": f"{a[0, 0]:05.0f}", "lon": float(a[0, 3]), "lat": float(a[0, 4])}
    temp, rain = a[:, 5], a[:, 6]
    out = np.stack(
        (
            np.where((temp >= -70) & (temp <= 65), temp * 1.8 + 32, np.nan),
            np.where((rain >= 0) & (rain <= 500), rain / 25.4, np.nan),
        ),
        axis=-1,
    )
    return meta, stamps, out.astype(np.float32)


def inventory(year: int) -> list[str]:
    """Fix the verification network from the public annual index, before scoring."""
    if not NATIONAL:
        return list(STATIONS)
    listing = CACHE / f"index-{year}.html"
    if not listing.exists():
        result = requests.get(f"{BASE}/{year}/", headers=AGENT, timeout=(10, 60))
        result.raise_for_status()
        if result.text.count(f"CRNH0203-{year}-") < 80:
            raise ValueError("Incomplete USCRN archive listing")
        listing.write_bytes(result.content)
    names = re.findall(rf'href="CRNH0203-{year}-([A-Z]{{2}}_[a-zA-Z0-9_.-]+)\.txt"', listing.read_text())
    selected = sorted({name for name in names if name[:2] in STATES})
    if len(selected) < 80:
        raise ValueError("Not enough independent stations")
    return selected


def reference(start: int, end: int) -> tuple[list[dict], np.ndarray]:
    year = instant(start).year
    if instant(end - 1).year != year:
        raise ValueError("Use a single verification year")
    CACHE.mkdir(exist_ok=True, parents=True)
    locations = []
    names = inventory(year)
    observed = np.full((end - start, len(names), 2), np.nan, np.float32)
    with requests.Session() as session:
        for i, name in enumerate(names):
            path = CACHE / f"CRNH0203-{year}-{name}.txt"
            for attempt in range(4):
                try:
                    if path.exists() and attempt == 0:
                        meta, stamps, values = readings(path)
                    else:
                        if NATIONAL:
                            time.sleep(1.5)
                        tmp = path.with_suffix(".part")
                        with session.get(f"{BASE}/{year}/{path.name}", headers=AGENT, timeout=(10, 70)) as r:
                            r.raise_for_status()
                            tmp.write_bytes(r.content)
                        meta, stamps, values = readings(tmp)
                        tmp.replace(path)
                    if NATIONAL or stamps[-1] >= end - 1:
                        break
                    raise ValueError("Reference archive ends before the requested dates")
                except (requests.RequestException, ValueError, OSError):
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
            select = (stamps >= start) & (stamps < end)
            if NATIONAL and (
                pixel(meta["lat"], meta["lon"]) is None
                or np.isfinite(values[select, 0]).sum() < (end - start) * 0.8
            ):
                LOG.info("Excluded %s for incomplete coverage or location", name)
                continue
            if not i % 10:
                LOG.info("Reference archives %d/%d", i + 1, len(names))
            observed[stamps[select] - start, len(locations)] = values[select]
            locations.append(dict(meta, station=name.replace("_", " ")))
    pts = np.array([[p["lon"], p["lat"]] for p in locations])
    nearest = cKDTree(xy(coordinates(catalog()["surface"]))).query(xy(pts))[0]
    for loc, km in zip(locations, nearest):
        loc["nearest_input_km"] = round(float(km), 1)
    if NATIONAL and (len(locations) < 80 or len({s["wban"] for s in locations}) != len(locations)):
        raise ValueError("Insufficient independent USCRN coverage or duplicate WBAN")
    return locations, observed[:, : len(locations)]


def verify(
    paths: list[Path],
    terrain_path: Path,
    calibration_path: Path,
    start: int,
    end: int,
    stride: int,
    pairs: Path | None = None,
) -> dict:
    """Initialize from airport and balloon histories, never from the control instruments."""
    calibration = Calibration.load(calibration_path)
    model = Forecaster(paths)
    if (
        calibration.cutoff >= start
        or max(m["split"] for m in model.meta) > start
        or stride <= 0
        or end - start < 144
    ):
        raise ValueError("Use an independent period after all training and calibration")
    sites, observed = reference(start, end)
    grid = Analysis(model.ids, station_pixels(sites, np.arange(len(sites))), upper=False)
    series = History.load(start, end - 1)
    times = np.arange(start + 48, end - (HORIZON + 24), stride)
    terrain = np.load(terrain_path, allow_pickle=False)
    leads = DEFAULT_LEADS
    forecasts = []
    budget = TrainingBudget()
    for i in range(0, len(times), 8):
        budget.yield_capacity()
        t = times[i : i + 8]
        f, _ = model.predict(series.inputs(t), leads)
        valid = (t[:, None] + leads).ravel()
        pixels = grid.surface(f.reshape(-1, *f.shape[2:]), valid, terrain)
        field = constrain(pixels.reshape(len(t), len(leads), len(sites), -1))
        forecasts.append(
            calibration.apply(field, leads, t[:, None] + leads, grid.layout)[..., [0, 9, 10, 11]]
        )
        if i and i % 256 == 0:
            LOG.info("Verified %d/%d USCRN starts", i, len(times))
    predicted = np.concatenate(forecasts)
    now = observed[times - start, :, 0]
    verified = observed[times[:, None] - start + leads] if pairs else None
    by_hour = {}
    for j, lead in enumerate(leads):
        temp, sigma, prob, amount = predicted[:, j].transpose(2, 0, 1)
        actual, rain = observed[times - start + lead].transpose(2, 0, 1)
        # Most recent measurement at the hour of day being verified.
        previous_day = observed[times - start - ((-lead) % 24), :, 0]
        ok = np.isfinite(now) & np.isfinite(previous_day) & np.isfinite(actual)
        if verified is not None:
            verified[:, j, :, 0][~ok] = np.nan
        error = temp - actual
        wet = np.where(np.isfinite(rain), rain >= 0.01, np.nan)
        by_hour[str(lead)] = {
            "temp_f": {
                "pairs": int(ok.sum()),
                "mae": average(np.abs(error[ok])),
                "bias": average(error[ok]),
                "persistence": average(np.abs(actual - now)[ok]),
                "last_same_hour": average(np.abs(actual - previous_day)[ok]),
                "interval95": weekly_uncertainty(times, temp, now, previous_day, actual),
                "p10_p90_coverage": average(np.abs(error[ok]) <= 1.2815515655 * sigma[ok]),
            },
            "pop": binary_scores(prob, wet),
            "rain_mae": average(np.abs(prob * amount - rain)),
            "station_mae": [average(np.abs(error[:, k])) for k in range(len(sites))],
        }
    if pairs and verified is not None:
        from .compare_versions import save_losses
        from .release import digest

        save_losses(
            {
                "times": times,
                "leads": leads,
                "ids": [site["station"] for site in sites],
                "pred": predicted,
                "obs": verified,
                "source": json.dumps(
                    {
                        "members": [digest(p) for p in paths],
                        "terrain": digest(terrain_path),
                        "calibration": digest(calibration_path),
                    }
                ),
            },
            pairs,
            uscrn=True,
        )
    return {
        "first": instant(times[0]).isoformat(),
        "last": instant(times[-1]).isoformat(),
        "starts": len(times),
        "stations": sites,
        "by_hour": by_hour,
        "method": "NOAA USCRN thermometer and gauge pairs. Calibrated core at the displayed "
        "cells. No USCRN data used for fitting or initialization. Diamond et al. (2013).",
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--terrain", required=True, type=Path)
    parser.add_argument("--calibration", required=True, type=Path)
    parser.add_argument("--start", required=True, type=parse_date)
    parser.add_argument("--end", required=True, type=parse_date)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pairs", type=Path, help="Save matched USCRN station losses")
    args = parser.parse_args()
    result = verify(
        args.models, args.terrain, args.calibration, args.start, args.end, args.stride, args.pairs
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False))
    for h, row in result["by_hour"].items():
        LOG.info(
            "F%s T %.2f, persistence %.2f, precip skill %.3f",
            h,
            row["temp_f"]["mae"],
            row["temp_f"]["persistence"],
            row["pop"]["brier_skill"],
        )
