"""Check temporal behavior of national simulations with no observed outcomes.

Compare both maps using the exact steering displacement of r29's texture.
Exclude missing upstream data. Use the intersection of the two old echo
sets for the wake diagnostic so the denominator cannot change with method.
This is a consistency check, not evidence that the estimated wind is right.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains.grids import unpack
from pipeline.plains.refl_gen import CLEAR_DBZ
from scripts.fart_lifetime import national_inputs, weather
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.issued import Columns
from scripts.fart_moisture.national import raster

LOG = logging.getLogger(__name__)
LEVELS = (5, 20, 35)
STATS = ("union", "shared", "still", "wake", "left_in_wake", "front", "new_on_front")


def displaced(x: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    """Use nearest cells for discrete events and the domain itself."""
    return cv2.remap(
        x.astype("u1"), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
    ).astype(bool)


def count(
    previous: np.ndarray,
    now: np.ndarray,
    mask: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
) -> np.ndarray:
    if (
        previous.shape != (2, *mask.shape)
        or now.shape != previous.shape
        or mask.dtype != bool
    ):
        raise ValueError("Expected two aligned echo fields")
    ok = mask & displaced(mask, mx, my)
    out = []
    for threshold in LEVELS:
        prior, wet = previous >= threshold, now >= threshold
        moving = np.stack([displaced(a, mx, my) for a in prior])
        wake = ok & prior.all(axis=0) & ~moving.any(axis=0)
        front = ok & ~prior.any(axis=0) & moving.all(axis=0)
        # Report both common reference counts twice to simplify aggregation.
        out.append(
            [
                [
                    int(v.sum())
                    for v in (
                        ok & (on | adv),
                        ok & on & adv,
                        ok & on & old,
                        wake,
                        wake & on,
                        front,
                        front & on,
                    )
                ]
                for on, old, adv in zip(wet, prior, moving, strict=True)
            ]
        )
    return np.asarray(out, "i8")


def run(root: Path, name: str, digest: str) -> None:
    folder = root / name
    receipt = folder / "receipt.json"
    if sha(receipt) != digest:
        raise ValueError("Changed national maps")
    spec = json.loads(receipt.read_bytes())
    national_inputs.validate(root)
    checks = {
        "source": digest,
        "levels": LEVELS,
        "fields": STATS,
        "code": sha(Path(__file__)),
        "frames": {},
    }
    src = Columns(root / "issued", national_inputs.STAMP)
    mask = grid.mask()
    y, x = np.indices(mask.shape, dtype="f")
    before = np.stack([raster(src.reader._row("reflectivity", 12), CLEAR_DBZ)] * 2)
    for h in range(13, 61):
        file = folder / f"f{h:02d}.npz"
        if sha(file) != spec["scores"][str(h)]["file"]:
            raise ValueError("Different national map")
        with np.load(file, allow_pickle=False) as f:
            raw = unpack("reflectivity", f["maps"])
            if not np.array_equal(raw[0], src.reader._row("reflectivity", h)):
                raise ValueError("Changed control")
            present = np.stack([raster(a, CLEAR_DBZ) for a in raw])
        _, upper = src.profile(h)
        mx = x - np.clip(raster(upper[:, 2, 2], 10.0) * (1.852 / 3.0), -12.0, 12.0)
        my = y - np.clip(-raster(upper[:, 2, 3]) * (1.852 / 3.0), -12.0, 12.0)
        values = count(before, present, mask, mx, my)
        if not np.array_equal(values[2, 0], values[2, 1]) or (
            h <= 15 and not np.array_equal(values[:, 0], values[:, 1])
        ):
            raise ValueError("Protected echoes changed")
        checks["frames"][str(h)] = values.tolist()
        before = present
        if h % 12 == 0:
            LOG.info("Checked continuity through F%02d", h)
    dest = folder / "continuity.json"
    weather.keyfile(dest, checks)
    LOG.info("Motion summary %s", sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("name")
    cli.add_argument("digest")
    a = cli.parse_args()
    run(a.root, a.name, a.digest)
