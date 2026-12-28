"""Complete the preceding forecast hours for the 2025 timing comparison."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.coverage import HORIZON
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture.forecasts import PINS, Frozen
from scripts.fart_unified import atmosphere, inputs, native, origin, stations, trio

LOG = logging.getLogger(__name__)
PLAN = "cc787a3de7748d44370db43051bf9d43cadd24911471ffd37387941f1c2f1a73"


def missing(d: atmosphere.Driver, rows: list[tuple]) -> np.ndarray:
    want = set()
    for site, h in rows:
        if not 13 <= h <= 58:
            raise ValueError("Wrong first frame")
        want.update(range(h - 3, h + 3))
        want.add(h - 6)
        d.index(h + 2)
    values = np.setdiff1d(sorted(want), d.times)
    if len(values) and (values.min() < 7 or values.max() >= d.times[-1]):
        raise ValueError("Extrapolation")
    return values


def get(root: Path, t: int, pin: str) -> atmosphere.Driver:
    d = origin.get(root, t, native.LOOKBACK)
    folder = root / "unified" / "triplets" / "drivers"
    rec = inputs.record(folder, pin)
    if str(t) not in rec["files"]:
        return d
    path = folder / f"{t}.npz"
    if rec["files"][str(t)] != digest(path):
        raise ValueError("Changed station inputs")
    with np.load(path, allow_pickle=False) as z:
        return origin.assemble(d, z)


def run(root: Path) -> None:
    torch.set_num_threads(1)
    if not torch.backends.mps.is_available() or HORIZON != 60:
        raise RuntimeError("Requires M5 at 60h")
    pairs = trio.read(root, PLAN)
    folder = root / "unified" / "triplets" / "drivers"
    folder.mkdir(exist_ok=True)
    table = {}
    for t, rows in pairs.items():
        d = origin.get(root, t, native.LOOKBACK)
        v = missing(d, rows)
        if len(v):
            table[t] = np.r_[0, v]
    method = freeze(
        folder / "method.json",
        {
            "code": digest(Path(__file__)),
            "core": {p.name: v for p, v in PINS.items()},
            "original": native.LOOKBACK,
            "plan": PLAN,
            "schedule": {str(t): v.tolist() for t, v in table.items()},
        },
    )
    LOG.info("Extra lookbacks needed for %d launches", len(table))
    stations.forward(np.array(sorted(table)), folder, table, Frozen("mps"), 8)
    files = {}
    for t, v in table.items():
        path = folder / f"{t}.npz"
        d = origin.get(root, t, native.LOOKBACK)
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["times"], v) or len(
                missing(origin.assemble(d, z), pairs[t])
            ):
                raise ValueError("Incomplete series")
        files[str(t)] = digest(path)
    LOG.info(
        "Drivers %s",
        freeze(folder / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
