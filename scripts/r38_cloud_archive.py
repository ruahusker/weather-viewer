"""Crop direct GOES measurements and measured cloud drift for offline M1 training."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
# A halo west of the published Pacific grid for advection.
WEST = np.s_[32:160, 24:168]


def pack(source: Path, dest: Path, year: int) -> Path:
    dest.mkdir(exist_ok=True, parents=True)
    path = dest / f"cloud-{year}.npz"

    def read(name: str, bands: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        with np.load(source / name / f"{name}_{year}_12h.npz", allow_pickle=False) as f:
            if tuple(f["bands"]) != bands:
                raise ValueError(f"Unexpected {name} channels {f['bands']}")
            a = f["data"]
            if a.shape[-2:] != (240, 384) or a.dtype != np.uint8:
                raise ValueError("Expected full 21 km sensor archive")
            return f["hours"], a[(slice(None), slice(None), *WEST)].copy()

    hours, ir = read("goes_v2", ("08", "09", "10", "12", "13", "15"))
    times, flow = read("goes_flow_v1", ("08", "09", "10", "13"))
    if not np.array_equal(hours, times) or not np.all(np.diff(hours) == 12):
        raise ValueError("Expected matching 12-hourly sensors")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, hours=hours, ir=ir, flow=flow)
    temp.replace(path)
    LOG.info("%d %d scenes %d bytes", year, len(hours), path.stat().st_size)
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--source", type=Path, default=Path("data/plains/conus"))
    p.add_argument("--years", nargs="+", type=int, default=list(range(2020, 2026)))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    for year in args.years:
        pack(args.source, args.dest, year)
