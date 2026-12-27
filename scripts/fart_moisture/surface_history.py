"""Export the initial, six-hour-prior and target station fields from frozen FART.

All three fields refer to one initialization. This step extracts only pressure,
temperature, dew point and winds from the archived neural forecasts. Verifying
reports and the moving local corrections from today's publisher are separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.archive import catalog
from pipeline.plains.records import target_ids
from scripts.fart_moisture import archive, samples
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
COLUMNS = ("temperature", "dew_point", "u", "v", "speed", "peak", "pressure")
N = {2020: 255, 2021: 344, 2022: 342, 2023: 345, 2024: 344, 2025: 1695, 2026: 1715}


def stations() -> tuple[np.ndarray, str]:
    source = catalog()["surface"]
    ids = target_ids(source)
    locations = np.array([[source[i][k] for k in ("lon", "lat", "z")] for i in ids])
    if len(ids) != 1205 or len(set(ids)) != 1205 or not np.isfinite(locations).all():
        raise ValueError("Missing station metadata")
    digest = hashlib.sha256(
        json.dumps(
            [
                (source[i]["id"], *row)
                for i, row in zip(ids, locations.tolist(), strict=True)
            ]
        ).encode()
    ).hexdigest()
    return ids, digest


def select(fields: np.ndarray, times: np.ndarray, h: int, n: int) -> np.ndarray:
    if (
        fields.shape != (13, n, 18)
        or not np.array_equal(times, archive.leads(h))
        or h < 13
        or h > 60
    ):
        raise ValueError("Invalid raw core forecast")
    x = fields[[0, -7, -1], :, : len(COLUMNS)]
    if (
        not np.isfinite(x).all()
        or np.max(np.abs(x[..., 6])) > 110
        or np.any(x[..., 4:6] < 0)
    ):
        raise ValueError("Unexpected station forecast units")
    return x.astype("f")


def roster(root: Path, year: int) -> list[dict]:
    if year not in N or sha(root / "main.json") != samples.PLAN_HASH["main"]:
        raise ValueError("Incorrect year or calendar")
    jobs = archive.cases(root, "main", year)
    if len(jobs) != N[year] or len({j["key"] for j in jobs}) != N[year]:
        raise ValueError("Missing or repeated station times")
    return jobs


def extract(root: Path, directory: Path, year: int) -> None:
    dest = directory / f"core-{year}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    directory.mkdir(parents=True, exist_ok=True)
    ids, signature = stations()
    jobs = roster(root, year)
    frames = np.empty((len(jobs), 3, len(ids), len(COLUMNS)), "f")
    files = {}
    for i, j in enumerate(jobs):
        path = root / "stations" / (j["key"] + ".npz")
        files[path.name] = sha(path)
        with np.load(path, allow_pickle=False) as a:
            if (
                int(a["issue"]) != j["issue"]
                or int(a["design"]) != archive.DESIGN
                or j["issue"] + j["lead"] != j["valid"]
            ):
                raise ValueError("Changed forecast timing")
            frames[i] = select(a["surface"], a["times"], j["lead"], len(ids))
    with dest.with_suffix(".part").open("wb") as out:
        np.savez(
            out,
            forecast=frames,
            source=json.dumps(files, sort_keys=True),
            calendar=samples.PLAN_HASH["main"],
            ids=ids,
            signature=signature,
            code=sha(Path(__file__)),
            columns=COLUMNS,
            **{k: [j[k] for j in jobs] for k in ("issue", "valid", "lead")},
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("%s saved %d core forecasts %s", year, len(jobs), sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("years", nargs="+", type=int)
    a = p.parse_args()
    for y in a.years:
        extract(a.root, a.out, y)
