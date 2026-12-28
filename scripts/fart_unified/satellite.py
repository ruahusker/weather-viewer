"""Recover paired launch-time ABI IR and water-vapor images for development only."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import echo_satellite as abi
from scripts.fart_storm import cases

LOG = logging.getLogger(__name__)
PLANS = {
    "extra": "37cccd0aa9040e532a9dee7f3864bd8fec10d3e0f2bb8f6ac47b5f68dffd4280",
    "fit": "571529bfbbb4899fe9cfc303d056b303b63f72ff802884ec194b4f9d1b710bb3",
}


def launches(root: Path) -> dict[int, list[str]]:
    selected: dict[int, set[str]] = {}
    for name, pin in PLANS.items():
        for record in cases.load(root, name, pin)["cases"]:
            selected.setdefault(record["issue"], set()).update(record["sites"])
    if len(selected) != 36:
        raise ValueError("Unexpected development launches")
    return {t: sorted(v) for t, v in sorted(selected.items())}


def check(z: np.lib.npyio.NpzFile, t: int) -> np.ndarray:
    if int(z["issue"]) != t:
        raise ValueError("Different satellite issue")
    abi.check_times(t, z["stamps"], z["keys"])
    values = z["data"]
    if values.shape != (4, 1269, 1997) or values.dtype != np.int8:
        raise ValueError("Unexpected ABI geometry")
    return values


def collect(root: Path) -> None:
    dest = root / "unified/abi"
    issues = launches(root)
    abi.collect(dest, [(t, t, 0) for t in issues], 3)
    count = 0
    for t in issues:
        path = dest / f"{t}.npz"
        if path.is_file():
            with np.load(path, allow_pickle=False) as f:
                check(f, t)
                count += 1
    LOG.info(
        "Satellite verified at %d/%d launches with %d local radar sites",
        count,
        len(issues),
        sum(map(len, issues.values())),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    collect(parser.parse_args().root)
