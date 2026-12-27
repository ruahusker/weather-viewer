"""Join observed station values after forecast calculation, without station identifiers.

Airport temperature, dew point and wind are read only at the valid time.
Personal weather stations are screened against other stations at that time.
No sensor failing its own gate is substituted from another weather source.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import cwop
from pipeline.plains.archive import catalog
from pipeline.plains.records import PROCESSED
from scripts.fart_moisture import local_weather
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.rain_samples import timestamp
from scripts.fart_moisture.terrain_trials import LOCATIONS

LOG = logging.getLogger(__name__)


def personal(rows: np.ndarray, t: int, surface: np.ndarray, f: dict) -> np.ndarray:
    reference = cwop.Airports.build(surface)
    candidates = cwop.Neighborhood(rows, t, reference)
    _, _, take, selection = local_weather.station_positions(rows, t)
    if not np.array_equal(take, f["indices"]) or not np.array_equal(
        selection, f["chosen"]
    ):
        raise ValueError("Moved private stations")
    reports = rows[take]
    coords = cwop.projected(
        np.column_stack([reports[k] for k in ("lon", "lat", "height")])
    )
    np.testing.assert_allclose(
        coords, candidates.points[selection], rtol=0, atol=0.0001
    )
    use = candidates.valid[selection].copy()
    # The 3 km grid box should represent the station's elevation.
    height = np.abs(f["points"][-len(take) :, 2] - reports["height"])
    use[height > 100] = False
    use[reports["time"] < t * 3600 - 1200] = False
    t2m = reports["temp"]
    dew = cwop.dewpoint(t2m, reports["rh"])
    return np.where(use, np.column_stack((t2m, dew)), np.nan)


def join(root: Path, folder: Path, year: int, pilot: bool) -> None:
    if sha(root / "positions.json") != LOCATIONS:
        raise ValueError("Unrecognized positions")
    sites = json.loads((root / "positions.json").read_bytes())
    roster = local_weather.dates(folder, year)
    path = PROCESSED / f"surface-{year}.npy"
    hourly = np.load(path, mmap_mode="r", allow_pickle=False)
    if hourly.shape[1:] != (len(catalog()["surface"]), 16):
        raise ValueError("Unexpected station archive")
    code = sha(Path(local_weather.__file__))
    base = root / ("test-cells" if pilot else "cells") / str(year)
    dest = base / "labels.npz"
    if dest.exists():
        raise FileExistsError(dest)
    frames = []
    for valid, file in roster[:2] if pilot else roster:
        index = valid - timestamp(year)
        source = base / f"{valid}.npz"
        with np.load(source, allow_pickle=False) as f:
            if (
                int(f["valid"]) != valid
                or sha(file) != str(f["sites"])
                or str(f["code"]) != code
                or not np.array_equal(f["leads"], local_weather.leads(valid))
                or not 0 <= index < len(hourly)
            ):
                raise ValueError("Time or station mismatch")
            surface = hourly[index].astype("f")
            airport = surface[sites["site_ids"], :6]
            volunteer = personal(np.load(file, allow_pickle=False), valid, surface, f)
            if len(f["points"]) != len(sites["rows"]) + len(volunteer):
                raise ValueError("Incomplete targets")
            frames.append(
                {
                    "valid": valid,
                    "airport": airport,
                    "volunteer": volunteer,
                    "forecast": sha(source),
                }
            )
    if not frames:
        raise ValueError("No eligible positions")
    with dest.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream,
            year=year,
            pilot=pilot,
            code=sha(Path(__file__)),
            **{k: np.stack([r[k] for r in frames]) for k in frames[0]},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info(
        "Joined %s dates, %d airport and %d volunteer temperatures %s",
        len(frames),
        sum(np.isfinite(r["airport"][:, 0]).sum() for r in frames),
        sum(np.isfinite(r["volunteer"][:, 0]).sum() for r in frames),
        sha(dest),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cwop", type=Path)
    p.add_argument("year", type=int, choices=[2024, 2025, 2026])
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    join(a.root, a.cwop, a.year, a.pilot)
