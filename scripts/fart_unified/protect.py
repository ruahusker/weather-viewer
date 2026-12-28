"""Ask if a smooth local trust in the existing FART storm is sufficient."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    allocation,
    budget,
    compare,
    tendency,
    train,
    transfer,
    verification,
)

LOG = logging.getLogger(__name__)
HALF = 0.08
METHODS = {"storm": (20.0, True), "add": (20.0, False), "local": (10.0, True)}


def mix(base: np.ndarray, other: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Accept a fraction of a proposed change. Never extrapolate past either map."""
    if (
        base.shape != other.shape
        or base.shape != weight.shape
        or base.dtype != np.float32
        or other.dtype != np.float32
        or not np.isfinite(base).all()
        or not np.isfinite(other).all()
        or not np.all((weight >= 0) & (weight <= 1))
        or not np.array_equal(base >= 35, other >= 35)
        or not np.array_equal(base[base >= 35], other[base >= 35])
    ):
        raise ValueError("Invalid choices")
    out = base.copy()
    full = weight == 1
    out[full] = other[full]
    ix = (weight > 0) & ~full & (base != other)
    a = base[ix]
    b = other[ix]
    u = weight[ix].astype("d")
    z = (1 - u) * allocation.power(a) + u * allocation.power(b)
    x = 10 * np.log10(np.maximum(1.0, z))
    lower = np.minimum(a, b)
    upper = np.maximum(a, b)
    out[ix] = np.clip(np.where(z >= 10**0.5, x, lower), lower, upper)
    return out


def apply(
    base: np.ndarray, other: np.ndarray, mask: np.ndarray, keys: list[str]
) -> dict:
    if np.any((base != other) & ~mask):
        raise ValueError("Off-domain edits")
    result = {}
    for sigma in sorted({METHODS[k][0] for k in keys}):
        allow = HALF / (HALF + budget.coverage(base, mask, sigma))
        x = mix(base, other, allow)
        for key in keys:
            radius, both = METHODS[key]
            if radius == sigma:
                result[key] = x if both else np.where(other < base, other, x)
    return result


def policy(group: str, key: str) -> dict:
    return {
        "group": group,
        "method": key,
        "control": compare.CONTROLS[group],
        "settings": list(METHODS[key]),
        "half": HALF,
        "source": digest(Path(__file__)),
        "coverage": digest(Path(budget.__file__)),
        "parent_name": transfer.PARENT,
    }


def run(root: Path, group: str, pin: str, keys: list[str]) -> None:
    cv2.setNumThreads(1)
    parent = transfer.Fixed(root, group, pin)
    dests = {}
    files = {k: {} for k in keys}
    for k in keys:
        folder = parent.folder.parent / f"protect-{k}"
        folder.mkdir(exist_ok=True)
        dests[k] = (
            folder,
            freeze(folder / "method.json", {**policy(group, k), "parent": pin}),
        )
    for t in parent.issues:
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Storage reserve")
        s, h, b, m, mask = parent.get(t)
        fields = apply(b, m, mask, keys)
        for k, (folder, sig) in dests.items():
            files[k][str(t)] = tendency.store_file(
                folder / f"{t}.npz", t, sig, s, h, mask, b, fields[k]
            )
    for k, (folder, sig) in dests.items():
        LOG.info(
            "%s %s %s",
            group,
            k,
            freeze(folder / "receipt.json", {"method": sig, "files": files[k]}),
        )


def score(
    root: Path, group: str, pins: list[str], keys: list[str], workers: int
) -> None:
    items = {}
    for k, pin in zip(keys, pins, strict=True):
        folder = train.folder(root, transfer.PARENT) / group / f"protect-{k}"
        items[k] = verification.lock(root, group, folder, pin, policy(group, k))
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument(
        "--methods", choices=tuple(METHODS), nargs="+", default=list(METHODS)
    )
    args = ap.add_mutually_exclusive_group(required=True)
    args.add_argument("--parent")
    args.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.parent:
        run(a.root, a.group, a.parent, a.methods)
    else:
        score(a.root, a.group, a.verify, a.methods, a.workers)
