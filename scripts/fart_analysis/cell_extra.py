"""Rebuild archived forecast columns for two additional 2026 cohorts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from scripts.fart_analysis import cell_data
from scripts.fart_analysis.calendar import digest
from scripts.fart_analysis.ingredients import read

EXTRA = {
    "v1": "40f55e4bde1c87950c3e378af4b7c30f5eb2df02922b80893a18923242b54b67",
    "check": "77a5c52b6143a6a91a9c0763331cec0024bf0dc54da8b11fd3f6b4b53575a118",
}


def rebuild(root: Path, workers: int) -> None:
    directory = root / "cell-test"
    for part, pin in EXTRA.items():
        folder = directory / "early" / part
        if (
            digest(folder / "sharpen-2574/receipt.json") != pin
            or (folder / "observed-2574").exists()
        ):
            raise ValueError("Expected only sealed forecasts")
    existing = cell_data.FORECASTS
    try:
        cell_data.FORECASTS = EXTRA
        cell_data.run(directory, workers)
    finally:
        cell_data.FORECASTS = existing
    columns = directory / "early/columns"
    if read(columns / "method.json")["inputs"] != EXTRA:
        raise ValueError("Wrong forecast groups")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=7, choices=range(1, 9))
    a = p.parse_args()
    rebuild(a.root, a.workers)
