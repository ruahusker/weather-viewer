"""Cut small observation-only sensor packets for buoy pressure and wind.

Measurements retain their archive cutoff. An issue can use an earlier
available pass. A missing pass always has a distinct mask. Earlier years
without satellite pairs provide station histories alone.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_cyclone as cyc

LOG = logging.getLogger(__name__)
SOURCES = (
    ("goes_flow_v1", "flow", 12),
    ("goes_v2", "ir", 12),
    ("atms_v2", "microwave", 6),
)


def compress(year: int, archives: Path, root: Path) -> None:
    if not 2021 <= year <= 2025:
        raise ValueError("Development only")
    folder = root / "marine-track"
    folder.mkdir(exist_ok=True, parents=True)
    record = {}
    for name, kind, freq in SOURCES:
        src = archives / name / f"{name}_{year}_{freq}h.npz"
        if not src.exists() and year < 2023 and kind == "microwave":
            continue
        with np.load(src) as a:
            t = a["hours"]
            if np.any(np.diff(t) != freq) or np.any(t % freq):
                raise ValueError("Unexpected sensor clock")
            data = a["data"]
            if len(data) != len(t) or data.dtype != np.uint8:
                raise ValueError("Invalid sensor values")
            # Match the original station encodings at live inference.
            record[kind] = np.concatenate(
                [cyc.sensor_features(k, kind) for k in np.array_split(data, 12)]
            ).astype("f2")
            record[kind + "_times"] = t
            LOG.info("Year %s %s size %s", year, kind, record[kind].shape)
            del data
    out = folder / f"sensors-{year}.npz"
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **record)
    tmp.replace(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--archives", type=Path, default=Path("data/plains/conus"))
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    for year in range(2021, 2026):
        compress(year, opt.archives, opt.root)
