"""Identify the spatial grid used to fit the frozen sparse-site temperature correction.

Run once with WX_PLAINS_EXTENDED=0 and once with 1, on the same training
archive. Read the original 2024 stations only. This writes no new coefficients.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import train_terrain_physics_v2b as experiment
from pipeline.plains.coverage import EXTENDED
from pipeline.plains.records import PROCESSED
from scripts.fart_moisture.forecasts import BASE, check, sha

LOG = logging.getLogger(__name__)


def replay(folder: Path, selection: Path) -> dict:
    model = BASE.parent / "fart-terrain-v2b"
    check(model)
    info = json.loads((model / "verification.json").read_bytes())
    if sha(selection) != info["selection_sha256"]:
        raise ValueError("Training provenance does not match the installed model")
    meta = json.loads(selection.read_bytes())
    stations = sorted(folder.glob("2024*.npy"))
    if len(stations) < 120:
        raise ValueError("Insufficient 2024 station history")
    data = np.load(PROCESSED / "surface-2024.npy", mmap_mode="r", allow_pickle=False)
    start = experiment.parse_date("2024-01-01")
    x, t, _, _ = experiment._collect_cwop_with_dist(
        stations,
        np.load(BASE / "terrain.npy", allow_pickle=False),
        experiment._build_static_rasters(),
        data,
        start,
        max_files=120,
    )
    if len(t) != meta["train_cwop_rows"]:
        raise ValueError("Different station samples")
    fit = meta["temp_alpha"] * experiment._ridge_fit(x, t, meta["temp_lambda"])
    with np.load(model / "terrain_physics_v2b.npz", allow_pickle=False) as z:
        frozen = z["coef_t"]
    out = {
        "extended": EXTENDED,
        "sites_hours": len(t),
        "training_files": len(stations),
        "error": float(np.max(np.abs(fit - frozen))),
        "identical": bool(np.array_equal(fit, frozen)),
    }
    LOG.info("%s", out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("result", type=Path)
    opt = p.parse_args()
    opt.result.write_text(
        json.dumps(replay(opt.folder, opt.selection), indent=2) + "\n"
    )
