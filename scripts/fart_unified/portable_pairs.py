"""Issue and bind paired CPU forecasts in a private directory without labels.

Both arms have to use the same sites, leads, pre-issue reports and launch
images. Saving the unrounded control is essential when migrating hosts. An
old forecast may differ by a fraction of a dBZ exactly at the event threshold.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import choices, satellite
from scripts.fart_unified import portable_model as model
from scripts.fart_unified import portable_weather as weather

LOG = logging.getLogger(__name__)


def design(group: str) -> dict:
    if group not in satellite.PLANS:
        raise ValueError("Select a development calendar")
    return {
        "group": group,
        "plan": satellite.PLANS[group],
        "writer": digest(Path(__file__)),
        "forecast": model.design(),
        "runtime": "cpu-1",
    }


def sensor_set(root: Path, info: dict, path: Path) -> dict:
    """Freeze all case inputs before generating the first paired forecast."""
    result = {}
    for t in sorted(cases.launches(info)):
        identity, _, _, _ = weather.observed(
            root, t, info, path / "abi", path / "launch"
        )
        if not identity["abi"] or not any(identity["radar"].values()):
            raise ValueError(f"Missing satellite or whole launch radar {t}")
        result[str(t)] = identity
    return result


def validate(info: dict, t: int, row: choices.Pair, dry: np.ndarray) -> None:
    s, h, _ = archive.order(info, t)
    if (
        row.t != t
        or len(h) == 0
        or not np.array_equal(row.s, s.repeat(3))
        or not np.array_equal(row.h, h.repeat(3) + np.tile(np.arange(3), len(h)))
        or not np.array_equal(row.mask, row.mask[::3].repeat(3, axis=0))
        or dry.shape != row.b.shape
        or dry.dtype != bool
        or np.any(row.b[dry] >= 5)
    ):
        raise ValueError("Wrong case order, support or base condition")
    row.validate(row.m)


def read_pair(path: Path, pin: str, info: dict, t: int, method: str) -> tuple:
    if path.is_symlink() or digest(path) != pin:
        raise ValueError("Unrecognized forecast")
    with np.load(path, allow_pickle=False) as z:
        if int(z["issue"]) != t or str(z["method"]) != method:
            raise ValueError("Different launch or recipe")
        s, h = z["site"], z["lead"]
        row = choices.Pair(
            t,
            s,
            h,
            z["base"],
            z["maps"],
            z["mask"].repeat(3, axis=0),
            np.empty((len(h), 0), "f"),
        )
        dry = z["dry"]
    validate(info, t, row, dry)
    return row, dry


def save(
    folder: Path, method: str, info: dict, row: choices.Pair, dry: np.ndarray
) -> str:
    validate(info, row.t, row, dry)
    path = folder / f"{row.t}.npz"
    with path.with_suffix(".part").open("wb") as stream:
        np.savez_compressed(
            stream,
            issue=row.t,
            method=method,
            site=row.s,
            lead=row.h,
            mask=row.mask[::3],
            base=row.b,
            maps=row.m,
            dry=dry,
        )
    trial = path.with_suffix(".part")
    pin = digest(trial)
    other, check = read_pair(trial, pin, info, row.t, method)
    if not all(
        np.array_equal(a, b)
        for a, b in (
            (check, dry),
            (other.mask, row.mask),
            (other.b, row.b),
            (other.m, row.m),
        )
    ):
        raise ValueError("Loss of precision saving a pair")
    if path.exists() and digest(path) != pin:
        raise ValueError("Attempt to replace existing forecast")
    trial.replace(path)
    freeze(path.with_suffix(".json"), {"issue": row.t, "method": method, "sha": pin})
    return pin


def completed(folder: Path, method: str, info: dict, t: int) -> str:
    path = folder / f"{t}.json"
    if not path.exists():
        return ""
    d = archive.read(path)
    if d["method"] != method or d["issue"] != t:
        raise ValueError("Different earlier forecasts")
    read_pair(path.with_suffix(".npz"), d["sha"], info, t, method)
    return d["sha"]


def run(root: Path, group: str) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    spec = design(group)
    info = cases.load(root, group, spec["plan"])
    path = root / "unified"
    folder = path / "portable-pairs-v3" / group
    folder.mkdir(exist_ok=True, parents=True)
    sources = sensor_set(root, info, path)
    sig = freeze(folder / "method.json", {**spec, "sources": sources})
    bank = model.Model(root)
    files = {}
    for j, (key, expected) in enumerate(sources.items(), 1):
        t = int(key)
        done = completed(folder, sig, info, t)
        if done:
            files[key] = done
            continue
        if shutil.disk_usage(folder).free < 24 * 2**30:
            raise RuntimeError("Insufficient headroom")
        start = time.monotonic()
        case = bank.inputs(root, info, t, path, check=j == 1)
        if case.inputs != expected:
            raise ValueError("Launch data changed")
        base = time.monotonic()
        case.row.m = bank.forecast(case)
        issued = time.monotonic()
        files[key] = save(folder, sig, info, case.row, case.dry)
        LOG.info(
            "%s %d/%d, %d, %d frames, base %.1fs, forecast %.1fs, total %.1fs",
            group,
            j,
            len(sources),
            t,
            len(case.row.h),
            base - start,
            issued - base,
            time.monotonic() - start,
        )
        del case
    return freeze(folder / "receipt.json", {"method": sig, "files": files})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=satellite.PLANS)
    a = p.parse_args()
    LOG.info("CPU pairs %s", run(a.root, a.group))
