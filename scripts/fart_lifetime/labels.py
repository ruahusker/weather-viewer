"""Prepare 2025 paired radar targets for learning echo growth and loss.

Bin each previous echo by severity, at the same point and carried into the
target cell by winds from the issue under test. Both are labels. Never hand
observations to the forecaster. Keep complete 3 km pixels inside 15 km blocks.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import (
    echo_tables,
    episode_pairs,
    sequence_run,
    storm_labels,
    storm_motion,
)
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
COUNT = 6576
CENTERS = np.s_[2:-2, 2:-2]
WINDOW = np.s_[12:117, 12:117]
LAYER = "700"
STEER = 0.83
BINS = ("clear", "weak", "moderate_or_higher")
SPECS = {
    "raw": ("<f2", (21, 21, len(storm_labels.COLUMNS))),
    "support": ("?", (21, 21)),
    "counts": ("<f4", (21, 21, 2, 3, 3)),
    "valid": ("<i8", ()),
    "lead": ("<i2", ()),
    "site": ("<U4", ()),
}


def categories(frame: np.ndarray) -> np.ndarray:
    code = (frame >= 5).astype(np.int8) + (frame >= 20)
    return np.eye(3, dtype="f")[code] * np.isfinite(frame)[..., None]


def measures(y: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """Return counts indexed by y, x, coordinate system, old bin, current bin."""
    if (
        y.shape != (2, 128, 128)
        or cells.shape != (128, 128, 2)
        or not np.isfinite(cells).all()
    ):
        raise ValueError("Invalid paired sample")
    old = categories(y[0])
    current = categories(y[1])[WINDOW]
    carried = storm_motion.sample(old, cells)
    # A mixture at a valid echo edge shares its weight across categories.
    # Missing or out-of-range neighbors do not become evidence of clearing.
    carried[carried.sum(axis=-1) < 0.99999] = 0
    both = np.stack((old[WINDOW], carried[WINDOW]), axis=2)
    native = both[..., None] * current[:, :, None, None, :]
    return native.reshape(21, 5, 21, 5, 2, 3, 3).sum(axis=(1, 3))


def batch(row: dict, target: np.ndarray) -> dict:
    features = echo_tables.diagnostic(row)[CENTERS].astype("f2")
    wind = storm_motion.Wind.from_patch(row).layer(LAYER, STEER)
    labels = measures(target, wind)
    support = row["coarse"][CENTERS]
    labels[~support] = 0
    if (
        not np.isfinite(features).all()
        or np.any(labels < 0)
        or np.max(labels.sum(axis=(-1, -2))) > 25.0001
    ):
        raise ValueError("Invalid blocks")
    return {
        "raw": features,
        "support": support,
        "counts": labels,
        "valid": row["valid"],
        "lead": row["lead"],
        "site": row["name"],
    }


def recipe() -> dict:
    modules = [
        Path(__file__),
        *[
            Path(m.__file__)
            for m in (episode_pairs, echo_tables, storm_motion, storm_labels)
        ],
    ]
    return {
        "development": episode_pairs.RECEIPT,
        "observed": episode_pairs.OBSERVED,
        "code": {p.name: sha(p) for p in modules},
        "bins": list(BINS),
        "columns": list(storm_labels.COLUMNS),
        "count": COUNT,
        "layer": LAYER,
        "scale": STEER,
    }


def prepare(root: Path, output: Path) -> None:
    output.mkdir(exist_ok=True, parents=True)
    if (output / "receipt.json").exists():
        raise FileExistsError("Sealed training sample")
    origin = recipe()
    start = time.monotonic()
    arrays = {
        k: np.lib.format.open_memmap(
            output / (k + ".npy"), mode="w+", dtype=kind, shape=(COUNT, *shape)
        )
        for k, (kind, shape) in SPECS.items()
    }
    totals = np.zeros((2, 3, 3), dtype="f8")
    for i, (rows, y) in enumerate(episode_pairs.development(root)):
        values = batch(rows[-1], y)
        for k, f in arrays.items():
            f[i] = values[k]
        totals += values["counts"].sum((0, 1), dtype="f8")
        if i % 400 == 0 or i + 1 == COUNT:
            LOG.info(
                "%d/%d block grids in %.1fs", i + 1, COUNT, time.monotonic() - start
            )
    if i + 1 != COUNT or origin != recipe() or np.min(totals) <= 0:
        raise ValueError("Incomplete paired sample or source changed")
    for f in arrays.values():
        f.flush()
    files = {k: sha(output / (k + ".npy")) for k in arrays}
    sequence_run.write(
        output / "receipt.json",
        {"recipe": origin, "totals": totals.tolist(), "files": files},
    )
    LOG.info("Sealed %s", sha(output / "receipt.json"))


def read(root: Path, seal: str) -> dict[str, np.ndarray]:
    import json

    p = root / "receipt.json"
    if sha(p) != seal:
        raise ValueError("Unknown training sample")
    info = json.loads(p.read_bytes())
    if info["recipe"] != recipe() or set(info["files"]) != set(SPECS):
        raise ValueError("Code or sample changed")
    result = {}
    for k, (kind, shape) in SPECS.items():
        path = root / (k + ".npy")
        if sha(path) != info["files"][k]:
            raise ValueError("Invalid training file")
        f = np.load(path, mmap_mode="r", allow_pickle=False)
        if f.dtype != np.dtype(kind) or f.shape != (COUNT, *shape):
            raise ValueError("Training shape mismatch")
        result[k] = f
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.root, args.output)
