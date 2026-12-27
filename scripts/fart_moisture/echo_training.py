"""Forecast and paired radar tensors for learning the shape of late echo forecasts.

Targets cover 2025 only. The original weather, sharp echo and spatial predictors
are frozen. Never feed any previous or verifying radar into these inputs.
The 105 by 105 window covers the entire 15.1 to 143.9 km verification annulus.
Quantize fine-scale features to reduce storage, keeping the thresholds exact.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import episode_pairs, storm_labels, storm_synthesis
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.sequence_run import write

LOG = logging.getLogger(__name__)
SPAN = 105
COARSE = 25
COUNT = 6576
NATIVE = np.s_[12:117, 12:117]
FINE = ("texture", "band", "forcing", "sharp", "previous")
COLUMNS = (
    "p20",
    "p5",
    "p35",
    "q20",
    "q5",
    "q35",
    "anchor20",
    "near20",
    "near35",
    "pop",
    "amount",
    "thunder",
    "lead",
    "temp",
    "spread",
    "rh700",
    "omega",
    "shear",
    "deficit",
    "saturation",
    "lower",
    "middle",
    "tendency",
    "parcel",
    "import",
    "condense",
    "convergence",
    "depth",
    "vapor",
    "slope",
    "speed",
    "gradient",
    "along",
    "mixing",
    "local",
    "region",
    "contrast",
    "terrain",
)
SIZES = {
    "coarse": ((COARSE, COARSE, len(COLUMNS)), "<f2"),
    "mask": ((COARSE, COARSE), "u1"),
    "pixels": ((SPAN, SPAN, len(FINE)), "i1"),
    "labels": ((SPAN, SPAN), "i1"),
}


def fields(row: dict, previous: storm_synthesis.Response) -> dict:
    x = storm_labels.extract(row)
    x = x[..., [storm_labels.COLUMNS.index(k) for k in COLUMNS]]
    b = storm_synthesis.State.from_patch(row)
    old = previous.predict(b)
    s = b.structure
    return {
        "coarse": x.astype("f2"),
        "mask": row["coarse"],
        "pixels": quantize(s, old)[NATIVE],
    }


def quantize(s: object, old: np.ndarray) -> np.ndarray:
    cloud = 0.64 * s.small + 0.27 * s.medium + 0.09 * s.broad
    values = np.stack(
        [
            np.rint(32.0 * cloud),
            np.rint(32.0 * s.band),
            np.rint(56.0 * s.forcing),
            np.floor(np.maximum(s.sharp, 0.0) * 2.0),
            np.floor(np.maximum(old, 0.0) * 2.0),
        ],
        axis=-1,
    )
    if not np.isfinite(values).all():
        raise ValueError("Missing cellular field")
    return np.clip(values, -127.0, 127.0).astype("i1")


def labels(obs: np.ndarray) -> np.ndarray:
    valid = np.isfinite(obs)
    if (
        obs.shape != (128, 128)
        or np.sum(valid) != np.sum(valid[NATIVE])
        or not valid.any()
    ):
        raise ValueError("Outside training window or no station reports")
    base = obs[NATIVE]
    return np.where(
        valid[NATIVE], np.searchsorted([5.0, 20.0, 35.0, 45.0], base, side="right"), -1
    ).astype("i1")


def collect(folder: Path, dest: Path, limit: int = 0) -> None:
    if dest.exists() or limit < 0 or limit > COUNT:
        raise ValueError("Expected a fresh training directory and valid size")
    dest.mkdir(parents=True)
    if shutil.disk_usage(dest).free < 40 * 2**30:
        raise OSError("Insufficient reserve")
    total = limit or COUNT
    arrays = {
        k: np.lib.format.open_memmap(
            dest / f"{k}.npy", mode="w+", dtype=dtype, shape=(total, 2, *shape)
        )
        for k, (shape, dtype) in SIZES.items()
    }
    old = storm_synthesis.designs()["selected"]
    ids = []
    t = time.monotonic()
    for n, (rows, obs) in enumerate(episode_pairs.development(folder, limit=limit)):
        ids.append([str(rows[1]["name"]), int(rows[1]["valid"]), int(rows[1]["lead"])])
        for j, (row, target) in enumerate(zip(rows, obs, strict=True)):
            x = fields(row, old)
            y = labels(target)
            if not np.isfinite(x["coarse"]).all() or np.any(
                (y >= 0) & ~row["support"][NATIVE]
            ):
                raise ValueError("Unpaired fields")
            for k, data in x.items():
                arrays[k][n, j] = data
            arrays["labels"][n, j] = y
        if n % 250 == 0 or n + 1 == total:
            LOG.info("%d/%d %.1f s", n + 1, total, time.monotonic() - t)
    if len(ids) != total:
        raise ValueError("Incomplete training set")
    for a in arrays.values():
        a.flush()
    receipt = {
        "inputs": episode_pairs.FORECAST,
        "measurements": episode_pairs.OBSERVED,
        "code": sha(Path(__file__)),
        "order": ids,
        "fine": FINE,
        "columns": COLUMNS,
        "files": {k: sha(dest / f"{k}.npy") for k in arrays},
    }
    write(dest / "manifest.json", receipt)
    LOG.info("Saved %s", sha(dest / "manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    collect(args.root, args.dest, args.limit)
