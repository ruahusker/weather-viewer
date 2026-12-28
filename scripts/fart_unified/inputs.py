"""Build immutable launch inputs. No radar verification files or outcomes are opened."""

from __future__ import annotations

import argparse
import hashlib
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import echo_satellite as abi
from pipeline.plains.records import surface_history
from scripts.fart_analysis import drivers
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm.archive import read
from scripts.fart_unified import atmosphere, calendar, satellite
from scripts.fart_unified import features as f

LOG = logging.getLogger(__name__)
WEATHER = {
    "train": "96acf8f57c31ba0d5170a82792c7c1599a03ed90f6a287e4a011477609ab3cb6",
    "development": "5879cb44a97555d009ce4e1f6015063ff5a0bf556233006f3ac463476239b84a",
    "extra": "07a1439bd970d40a2337cec4b79a18d6093901ce3542bdab18aae4e8e2b1c6d6",
    "fit": "1ed12ce7e5b4d445b2b5404ae4640523c1c94ce4fc24ec29155677bcc8213daa",
}
STATIONS = "845f21a3862b79f57388b97f8dd66610d0d3bffc39adbafaccea7f9a10e45e67"
CONTINUE = "f86edf72a74d5ac7cbde3226f45487a835a04f1ed3e4aa83acd4bf18ff9e9de7"
CHANNELS = (*f.WX, *f.SURF, *f.ABI)


@lru_cache(maxsize=10)
def record(directory: Path, pin: str) -> dict:
    obj = read(directory / "receipt.json", pin)
    if digest(directory / "method.json") != obj["method"]:
        raise ValueError("Invalid upstream method")
    return obj


def direct(root: Path, group: str, t: int, source: dict) -> np.ndarray:
    if group in satellite.PLANS:
        x = surface_history(t - 6, t)[[6, 5, 3, 0]].astype("f")
        path = drivers.archive(root, t)
        if digest(path) != source["driver"]:
            raise ValueError("Wrong replay issue")
        with np.load(path, allow_pickle=False) as z:
            if int(z["t"]) != t or not np.array_equal(z["obs"], x[0], equal_nan=True):
                raise ValueError("Different launch reports in the two methods")
        return x
    folder = root / "unified/stations"
    ref = record(folder, STATIONS)["files"][str(t)]
    if ref != source["driver"]:
        raise ValueError("Wrong launch trajectory")
    if (
        source["extension"]
        and source["extension"]
        != record(root / "unified/tail", CONTINUE)["files"][str(t)]
    ):
        raise ValueError("Wrong upper-air continuation")
    path = folder / f"{t}.npz"
    if digest(path) != ref:
        raise ValueError("Modified station file")
    with np.load(path, allow_pickle=False) as z:
        if int(z["t"]) != t or not np.array_equal(
            z["observed"], t - np.array([0, 1, 3, 6])
        ):
            raise ValueError("Stale inputs")
        return z["obs"]


def scene(path: Path, t: int) -> f.Satellite:
    if not path.is_file():
        return f.Satellite(None)
    with np.load(path, allow_pickle=False) as z:
        v = satellite.check(z, t)
        delta = float(z["stamps"][0] - z["stamps"][2])
    return f.Satellite(v, delta)


def process(job: tuple) -> tuple:
    root, group, t, day, pairs, method = job
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output = root / "unified" / group / "inputs" / f"{t}.npz"
    folder = output.parent.parent / "atmosphere"
    reference = record(folder, WEATHER[group])
    mark = reference["files"][str(t)]
    stations = direct(root, group, t, mark["source"])
    sky = (
        (root / "unified/abi" / f"{t}.npz")
        if group in satellite.PLANS
        else abi.STORE / f"{day}.npz"
    )
    cloud = digest(sky) if sky.is_file() else ""
    surface = hashlib.sha256(stations.tobytes()).hexdigest()
    site, lead = map(np.asarray, zip(*pairs, strict=True))
    layout = (len(pairs), f.SIDE, f.SIDE, len(CHANNELS))
    if not output.is_file():
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Disk pressure")
        file = folder / f"{t}.npz"
        if digest(file) != mark["sha"]:
            raise ValueError("Corrupt atmosphere")
        with np.load(file, allow_pickle=False) as z:
            if (
                str(z["method"]) != reference["method"]
                or int(z["issue"]) != t
                or not np.array_equal(z["site"], site)
                or not np.array_equal(z["lead"], lead)
            ):
                raise ValueError("Mixed forecast data")
            states = z["states"]
        obs = f.station_signals(stations)
        image = scene(sky, t)
        ground = {s: f.surface(obs, s) for s in sorted(set(site.tolist()))}
        data = np.empty(layout, "f2")
        for i, (name, h) in enumerate(pairs):
            wx, wind = f.forecast(states[i], name, t, h)
            data[i] = np.concatenate(
                (wx, ground[name], image.make(name, wind, h)), axis=-1
            )
        if not np.isfinite(data).all():
            raise ValueError("Missing input flag")
        with output.with_suffix(".part").open("wb") as fileobj:
            np.savez(
                fileobj,
                site=site,
                lead=lead,
                issue=t,
                method=method,
                station=surface,
                abi=cloud,
                features=data,
            )
        output.with_suffix(".part").replace(output)
    with np.load(output, allow_pickle=False) as z:
        if (
            str(z["station"]) != surface
            or str(z["abi"]) != cloud
            or int(z["issue"]) != t
            or str(z["method"]) != method
            or not np.array_equal(site, z["site"])
            or not np.array_equal(lead, z["lead"])
            or z["features"].shape != layout
        ):
            raise ValueError("Mismatched features")
    return t, len(pairs), cloud, digest(output)


def build(root: Path, group: str, workers: int) -> None:
    dest = root / "unified" / group / "inputs"
    dest.mkdir(exist_ok=True, parents=True)
    schedule = atmosphere.roster(root, group)
    days = calendar.roster()
    method = freeze(
        dest / "method.json",
        {
            "code": digest(Path(__file__)),
            "sources": {
                m.__name__: digest(Path(m.__file__))
                for m in (f, atmosphere, abi, calendar, satellite)
            },
            "channels": list(CHANNELS),
            "group": group,
            "forecast": WEATHER[group],
            "station": STATIONS,
            "continuation": CONTINUE,
        },
    )
    total = 0
    before = time.monotonic()
    files = {}
    count = 0
    jobs = [
        (root, group, t, days.get(t), pairs, method) for t, pairs in schedule.items()
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (t, n, sky, mark) in enumerate(pool.map(process, jobs), 1):
            total += n
            count += bool(sky)
            files[str(t)] = mark
            if i == 1 or i % 100 == 0 or i == len(jobs):
                LOG.info(
                    "%s %d/%d, %d ABI, %d maps, %.1fs",
                    group,
                    i,
                    len(jobs),
                    count,
                    total,
                    time.monotonic() - before,
                )
    LOG.info(
        "%s inputs %s",
        group,
        freeze(
            dest / "receipt.json",
            {"method": method, "files": files, "total": total, "with_satellite": count},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", nargs="+", choices=tuple(WEATHER))
    p.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = p.parse_args()
    for name in args.group:
        build(args.root, name, args.workers)
