"""Match launch-time FART and GOES predictors to later observed radar targets.

The first two datasets are for fitting (through 2024) and model selection
(2025). Keep the 2026 block sealed until the network and thresholds are fixed.
Several coastal sites are excluded from both fitting and selection as an
additional check on transfer to places without local radar inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import echo_environment as env
from . import echo_satellite as abi
from . import storm_cases as cases
from . import storm_features as storm
from . import storm_spatial
from .coverage import EXTENDED, ROOT
from .domain import mask
from .sensors import PAD
from .storm_dates import schedule

LOG = logging.getLogger(__name__)
STORE = ROOT / "storm_growth" / f"environment-v{env.VERSION}"
EAST = ("BOX", "OKX", "DOX", "MHX", "CLX", "MLB", "AMX")
COAST = (*EAST, "LGX", "BHX", "MUX", "NKX", "HGX", "LCH", "TBW")
COUNT = {"train": 2, "expanded": 5, "development": 4, "check": 6}


def section(day: int) -> str:
    return "train" if day < 20250101 else "development" if day < 20260101 else "check"


def sources(day: int, *, expanded: bool = False) -> list[Path]:
    split = section(day)
    if expanded and split != "train":
        raise ValueError("Extra radar cases are restricted to the training period")
    paths = [cases.CASES]
    for rank in range(COUNT["expanded" if expanded else split]):
        paths.append(storm_spatial.directory(split, rank) / f"cases-{storm.VERSION}")
    return [p / f"{day}.npz" for p in paths if (p / f"{day}.npz").exists()]


def station_inputs(x: np.ndarray) -> np.ndarray:
    """Select the 40 issue-time atmospheric fields, excluding both radar histories."""
    if x.ndim != 2 or x.shape[1] != storm.CHANNELS or storm.VERSION != 2:
        raise ValueError("Unknown storm predictor layout")
    first = 2 * storm.RADAR_CHANNELS
    weather = x[:, first : first + storm.WEATHER_CHANNELS]
    if not np.isfinite(weather).all():
        raise ValueError("Missing station weather")
    return weather


def read_clouds(file: Path, day: int, issue: int, lead: int) -> env.Clouds:
    with np.load(file) as obs:
        if (int(obs["day"]), int(obs["issue"]), int(obs["lead"])) != (day, issue, lead):
            raise ValueError("Inconsistent satellite observation date")
        stamps = obs["stamps"]
        abi.check_times(issue, stamps, obs["keys"])
        a = obs["data"]
    if a.shape != (4, *(n + 2 * PAD for n in mask().shape)) or a.dtype != np.int8:
        raise ValueError("Unknown satellite sampling grid")
    values = np.where(a == abi.MISSING, np.nan, a.astype("f"))
    return env.Clouds(values[2:], values[:2], (stamps[0] - stamps[2]) / 60)


def make(job: tuple[int, int, int, str]) -> tuple[int, int, int]:
    day = job[0]
    return prepare(job, STORE / section(day), abi.STORE, sources(day))


def expand(job: tuple[int, int, int, str]) -> tuple[int, int, int]:
    """Keep the enlarged training set separate from all earlier experiments."""
    return prepare(job, STORE / "expanded", abi.STORE, sources(job[0], expanded=True))


def prepare(
    job: tuple[int, int, int, str], folder: Path, satellite: Path, inputs: list[Path]
) -> tuple[int, int, int]:
    """Use identical feature extraction for the original and alternate issue times."""
    day, issue, lead, context = job
    split = section(day)
    out = folder / f"{day}.npz"
    if out.exists():
        return day, 0, 0
    image = satellite / out.name
    if not image.is_file():
        return day, 0, 0
    rows, cols, sites, atmosphere, files = [], [], [], [], []
    receipts = hashlib.sha256()
    for file in inputs:
        with np.load(file) as data:
            name = str(data["site"])
            if name in COAST and split != "check":
                continue
            if (
                name in sites
                or name not in storm_spatial.LOCATIONS
                or int(data["version"]) != storm.VERSION
                or str(data["context"]) != context
                or (int(data["day"]), int(data["issue"]), int(data["lead"])) != (day, issue, lead)
            ):
                raise ValueError(f"Incompatible source for {day} {name}")
            i, j = data["rows"], data["cols"]
            weather = station_inputs(data["features"])
            if (
                len(i) != len(weather)
                or len(i) != len(j)
                or i.min() < 0
                or j.min() < 0
                or not mask()[i, j].all()
            ):
                raise ValueError("Invalid native radar positions")
            rows.append(i)
            cols.append(j)
            atmosphere.append(weather)
            sites.append(name)
            files.append(file)
        receipts.update(cases.sha(file).encode())
    if not files:
        return day, 0, 0
    clouds = read_clouds(image, day, issue, lead)
    i, j = np.concatenate(rows), np.concatenate(cols)
    points = np.column_stack((j, i)).astype("f") + PAD
    x = env.features(np.vstack(atmosphere), lead, clouds.features(points, lead))
    del clouds
    # Read the future targets only after constructing all model inputs.
    target = []
    for file, block in zip(files, rows, strict=True):
        with np.load(file) as data:
            obs = data["target"]
            if (
                obs.shape != (len(block), 3)
                or np.isinf(obs).any()
                or np.nanmax(obs) > 100
                or np.nanmin(obs) < -100
            ):
                raise ValueError("Unrecognized future observations")
            target.append(obs)
    sizes = [len(a) for a in rows]
    tmp = out.with_suffix(".part")
    with tmp.open("wb") as stream:
        np.savez(
            stream,
            day=day,
            issue=issue,
            lead=lead,
            version=env.VERSION,
            sites=sites,
            sizes=sizes,
            y=np.vstack(target).astype("f2"),
            x=x.astype("f2"),
            rows=i,
            cols=j,
            context=context,
            cases=receipts.hexdigest(),
            satellite=cases.sha(image),
        )
    tmp.replace(out)
    return day, len(sites), len(x)


def build(split: str, workers: int, limit: int | None = None) -> None:
    if not EXTENDED or split not in COUNT or not 1 <= workers <= 5:
        raise ValueError("Use the extended grid and a named time block")
    folder = STORE / split
    folder.mkdir(parents=True, exist_ok=True)
    context = cases.sha(cases.CONTEXT)
    jobs = [
        (int(day), int(issue), int(lead), context)
        for day, issue, lead in schedule()
        if section(day) == ("train" if split == "expanded" else split)
        and (abi.STORE / f"{day}.npz").is_file()
        and not (folder / f"{day}.npz").exists()
    ][:limit]
    LOG.info("%s, %d available new dates, context %s", split, len(jobs), context)
    started = time.monotonic()
    count = pixels = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        worker = expand if split == "expanded" else make
        for k, (day, n, m) in enumerate(pool.map(worker, jobs), 1):
            count += n
            pixels += m
            if k <= workers or k % 25 == 0 or k == len(jobs):
                LOG.info(
                    "%s %d/%d, %s, %d sites, %d pixels, %.1fs",
                    split,
                    k,
                    len(jobs),
                    day,
                    count,
                    pixels,
                    time.monotonic() - started,
                )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=COUNT)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    build(args.split, args.workers, args.limit)
