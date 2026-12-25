"""Build matched per-cell examples for the observation-only echo model.

Radar pixels outside the usable beam or without a future scan are missing.
Inputs and labels are always sampled separately. Calendar dates, sites, lead
times and random pixel samples are chosen without regard to echo intensity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from .archive import catalog
from .coverage import EXTENDED, NATIONAL, ROOT
from .interpolation import matrix
from .local_bias import locations
from .motion import velocity
from .network import FIELDS
from .radar_history import HALF, OVERNIGHT, STEP, TILES
from .records import coordinates
from .storm_dates import schedule
from .storm_features import VERSION, RadarHistory, atmosphere, projection

HERE = ROOT / "storm_growth"
ARCHIVE = HERE / "v1"
CASES = HERE / f"cases-{VERSION}"
CONTEXT = ROOT / "training" / "blend" / "storm-context.npz"
LOG = logging.getLogger(__name__)
TRAIN_SIZE = 1536


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def align(
    coords: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index a local N0B tile in the same north-up 3 km geometry as the archive."""
    origin = np.deg2rad(coords[1])
    delta = np.deg2rad(lon.astype(float) - coords[0])
    ang = np.deg2rad(lat.astype(float))
    sin = (
        np.sin((ang - origin) * 0.5) ** 2
        + np.cos(origin) * np.cos(ang) * np.sin(delta * 0.5) ** 2
    )
    dist = 2 * 6371 * np.arcsin(np.sqrt(sin))
    bearing = np.arctan2(
        np.sin(delta) * np.cos(ang),
        np.cos(origin) * np.sin(ang) - np.sin(origin) * np.cos(ang) * np.cos(delta),
    )
    row = np.floor(HALF - dist * np.cos(bearing) / STEP).astype(int)
    col = np.floor(HALF + dist * np.sin(bearing) / STEP).astype(int)
    if min(row.min(), col.min()) < 0 or max(row.max(), col.max()) >= 2 * HALF:
        raise ValueError("Volume and base coordinates do not overlap")
    return row, col, dist


def base_target(
    name: str, valid: int, coords: np.ndarray, rows: np.ndarray, cols: np.ndarray,
    *, folders: tuple[Path, ...] = (TILES, OVERNIGHT),
) -> np.ndarray:
    for parent in folders:
        path = parent / name
        if not path.exists():
            continue
        with np.load(path) as f:
            t = f["times"]
            matched = np.flatnonzero(t[:, 0] == valid * 3600)
            if len(matched) != 1:
                continue
            i = matched[0]
            if not (valid * 3600 - 900 <= t[i, 1] <= t[i, 2] <= valid * 3600):
                raise ValueError("Invalid base target time")
            if not np.allclose(f["coords"], coords, atol=0.02):
                raise ValueError("Radar location changed")
            return f["dbz"][i, rows, cols].astype("f")
    return np.full(len(rows), np.nan, "f")


def example(
    path: Path, day: int, issue: int, lead: int, sites: np.ndarray, features: np.ndarray,
    *, tiles: Path | None = None,
) -> dict:
    """Separate the observed launch and outcome before computing predictors."""
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        if (
            int(datetime.fromisoformat(meta["issue"]).timestamp()) != issue * 3600
            or meta["lead"] != lead
            or datetime.fromisoformat(meta["initial"]["end"]).timestamp() > issue * 3600
            or datetime.fromisoformat(meta["outcome"]["start"]).timestamp()
            <= issue * 3600
        ):
            raise ValueError("Invalid launch or radar timing")
        name = f"{day}_{meta['site']}.npz"
        folders = (tiles,) if tiles is not None else (TILES, OVERNIGHT)
        if sha(folders[0] / name) != meta["base"]:
            raise ValueError("Base sweep changed")
        lon, lat = z["lon"], z["lat"]
        points = np.column_stack((lon, lat))
        with np.load(folders[0] / name) as f:
            coords = f["coords"]
            pair = meta["pair"]
            times = f["times"][pair]
            if (
                list(times[:, 0]) != [issue * 3600 - 1200, issue * 3600]
                or (times[:, 2] > times[:, 0]).any()
                or (times[:, 0] - times[:, 1] > 900).any()
            ):
                raise ValueError("Future or stale motion input")
            i, j, km = align(coords, lon, lat)
            raw = f["dbz"][pair].astype("f")[:, i, j]
        row, col = z["row"], z["col"]
        y, x = row - row.min(), col - col.min()
        shape = (int(y.max()) + 1, int(x.max()) + 1)
        cube = np.full((4, *shape), np.nan, np.float32)
        cube[:2, y, x] = raw
        cube[2:, y, x] = z["initial"].T
        # The test split keeps every geometrically eligible cell. The training
        # subset never consults future radar or even the launch intensities.
        take = np.flatnonzero((km >= 15.1) & (km <= 143.9))
        if day < 20250101 and len(take) > TRAIN_SIZE:
            take = np.sort(
                np.random.default_rng(day + 8491).choice(
                    take, TRAIN_SIZE, replace=False
                )
            )
        old, current, composite, layer = cube
        flow = velocity(old, current, width=45, smoothing=11.0)
        scene = RadarHistory(old, current, flow, composite, layer)
        moved = scene.advance(int(lead))
        a, b = y[take], x[take]
        weights = projection(sites, points[take])
        predictors = np.vstack(
            [v for _, v in scene.features(a, b, weights @ features, moved)]
        )
        if not np.isfinite(predictors).all():
            raise ValueError("Non-finite storm features")
        # Read the labels only after all forecasts have been constructed.
        target = base_target(name, issue + lead, coords, i[take], j[take], folders=folders)
        future = np.column_stack((z["target"][take], target))
        return {
            "features": predictors.astype("f2"),
            "initial": scene.initial[a, b].astype("f2"),
            "motion": moved[a, b].astype("f2"),
            "target": future.astype("f2"),
            "rows": row[take],
            "cols": col[take],
            "site": meta["site"],
        }


def prepare(
    start: int = 0, stop: int = 3000, *, spatial: str | None = None, rank: int = 0
) -> None:
    if not NATIONAL or EXTENDED:
        raise ValueError("Use the national training station geometry")
    archive, dest_dir, tiles = ARCHIVE, CASES, None
    positions = {}
    if spatial:
        from .storm_spatial import calendar as selection
        from .storm_spatial import directory, sites

        base = directory(spatial, rank)
        archive, dest_dir, tiles = base / "volume", base / f"cases-{VERSION}", base / "base"
        expected = [[str(d), launch, h, sites(d)[rank]] for d, launch, h in selection(spatial)]
        if json.loads((base / "calendar.json").read_bytes()) != expected:
            raise ValueError("Unexpected additional site selection")
        positions = {int(d.replace("-", "")): site for d, _, _, site in expected}
    dest_dir.mkdir(exist_ok=True, parents=True)
    ids, points = locations()
    with np.load(CONTEXT) as data:
        design = schedule()
        periods = json.loads(str(data["meta"]))
        if (
            tuple(data["fields"]) != FIELDS
            or not np.array_equal(data["ids"], ids)
            or not np.array_equal(data["design"], design)
            or not np.array_equal(data["balloons"], coordinates(catalog()["balloons"]))
        ):
            raise ValueError("Mismatched FART stations or input calendar")
        if [p["stage"] for p in periods] != ["train", "development", "test"]:
            raise ValueError("Unexpected data split")
        for p in periods:
            if p["stage"] != "development" and (
                p["selection"] or p["trained_until"] > p["start"]
            ):
                raise ValueError("Atmospheric weights do not precede radar cases")
        aloft = matrix(data["balloons"], points, k=13, softness=1.15)
        air = data["aloft"].astype("f")
        weather = data["weather"]
    calendar = sha(CONTEXT)
    seen = n = 0
    for k, (day, issue, lead) in enumerate(design[start:stop], start=start):
        if spatial and int(day) not in positions:
            continue
        source = archive / f"{day}.npz"
        dest = dest_dir / source.name
        if not source.exists():
            continue
        if dest.exists():
            with np.load(dest) as f:
                if str(f["context"]) != calendar or str(f["archive"]) != sha(source):
                    raise ValueError("Training provenance changed")
            continue
        profile = (aloft @ air[k].reshape(air.shape[1], -1)).reshape(-1, 8, 5)
        ctx = atmosphere(
            int(issue), int(lead), *weather[k].astype("f"), profile, points
        )
        samples = example(source, day, issue, lead, points, ctx, tiles=tiles)
        if spatial and samples["site"] != positions[int(day)]:
            raise ValueError("Radar site differs from the frozen selection")
        with dest.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(
                f,
                **samples,
                issue=issue,
                lead=lead,
                day=day,
                version=VERSION,
                context=calendar,
                archive=sha(source),
            )
        dest.with_suffix(".tmp").replace(dest)
        n += len(samples["rows"])
        seen += 1
        if seen % 50 == 0:
            LOG.info("Prepared %d issue times, %d pixels", seen, n)
    LOG.info("Complete, new dates %d and sample rows %d", seen, n)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=3000)
    parser.add_argument("--spatial", choices=("train", "development", "check"))
    from .storm_spatial import MEMBERS

    parser.add_argument("--rank", type=int, choices=range(MEMBERS), default=0)
    prepare(**vars(parser.parse_args()))
