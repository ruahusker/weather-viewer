"""Adjust the position of light and moderate echoes using spatial likelihoods.

Correct and rotated fields see the same weather, parent, forecast hour, and
rain generator. The matched fixed parent is always independently pinned.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, product, render
from scripts.fart_unified import (
    allocation,
    blend,
    compare,
    draft,
    share,
    share_forecast,
    tendency,
    train,
    verification,
)

LOG = logging.getLogger(__name__)
METHODS = {
    "local": ("sky", False, True),
    "rotated": ("sky", True, True),
    "weather": ("weather", False, True),
    "direct": ("sky", False, False),
}
PARENT = "pairs-matched"
RADIUS = 15.0
DBZ = 10.0 / np.log(10.0)


def anomaly(signal: np.ndarray, weight: np.ndarray, local: bool) -> np.ndarray:
    """A constant log multiplier cancels in the normalized correction."""
    if signal.shape != weight.shape or signal.ndim != 2 or not np.all(weight >= 0):
        raise ValueError("Unaligned likelihood")
    if not local:
        return signal

    def smooth(x: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(x, (0, 0), RADIUS, borderType=cv2.BORDER_CONSTANT)

    normal = smooth(weight)
    mass = smooth(weight * np.exp(signal))
    shift = np.log(np.maximum(1.0e-8, mass) / np.maximum(1.0e-8, normal))
    return np.where(normal > 1.0e-6, signal - shift, 0.0)


def apply(
    m: np.ndarray, log_density: np.ndarray, h: np.ndarray, mask: np.ndarray, method: str
) -> np.ndarray:
    source, turn, local = METHODS[method]
    if (
        m.shape != (len(h), 128, 128)
        or log_density.shape != (len(h), len(share.SOURCES), 32, 32, 3)
        or mask.shape != m.shape
        or mask.dtype != bool
        or not np.isfinite(m).all()
        or not np.all(np.abs(log_density) <= 2.5)
    ):
        raise ValueError("Incorrect location input")
    fields = log_density[:, share.SOURCES.index(source), :, :, share.PRIMARY]
    if turn:
        fields = fields[:, ::-1, ::-1]
    result = m.copy()
    for i, (x, z, w, v) in enumerate(zip(m, fields, blend.ramp(h), mask, strict=True)):
        active = v & (x > 5) & (x < 35)
        if not w or not active.any():
            continue
        temper = render.smooth((x - 5) / 10.0) * render.smooth((35 - x) / 8.0)
        # Exclude protected bins from the tilt normalization, including their power.
        weight = np.where(
            active, np.exp(np.minimum(x, 35.0) / DBZ) * temper, 0.0
        ).astype("f")
        delta = anomaly(compare.enlarge(z), weight, local)
        dbz = w * temper * 4.0 * np.tanh(delta * (DBZ / 4.0))
        result[i, active] = np.clip((x + dbz)[active], 5.0, 34.99999)
    if not np.array_equal(result >= 5, m >= 5) or not np.array_equal(
        result >= 35, m >= 35
    ):
        raise ValueError("Changed light or severe echo footprint")
    return result


class Fixed:
    def __init__(self, root: Path, group: str, pin: str, parent: str = PARENT) -> None:
        self.folder = allocation.directory(root, parent, group, draft.PRIMARY, "fixed")
        self.rec = archive.read(self.folder / "receipt.json", pin)
        spec = archive.read(self.folder / "method.json", self.rec["method"])
        if any(
            spec[k] != v
            for k, v in allocation.policy(group, draft.PRIMARY, "fixed").items()
        ):
            raise ValueError("Unexpected map parent")
        self.probability = spec["probabilities"]
        self.ref = compare.Reference(root, group)
        if self.ref.meta["files"].keys() != self.rec["files"].keys():
            raise ValueError("Parent cases")
        self.issues = sorted(map(int, self.rec["files"]))

    def get(self, t: int) -> tuple:
        s, h, b, _ = self.ref.load(t)
        path = self.folder / f"{t}.npz"
        if digest(path) != self.rec["files"][str(t)]:
            raise ValueError("Map changed")
        with np.load(path, allow_pickle=False) as f:
            if (
                int(f["issue"]) != t
                or str(f["method"]) != self.rec["method"]
                or not np.array_equal(f["site"], s)
                or not np.array_equal(f["lead"], h)
            ):
                raise ValueError("Map order")
            m, mask = f["maps"], f["mask"]
        product.protect(
            m.reshape(-1, 3, 128, 128), b.reshape(-1, 3, 128, 128), mask, h[::3]
        )
        return s, h, b, m, np.repeat(mask, 3, axis=0)


def policy(group: str, key: str) -> dict:
    return {
        "group": group,
        "method": key,
        "parameters": list(METHODS[key]),
        "control": compare.CONTROLS[group],
        "program": digest(Path(__file__)),
        "parent_name": PARENT,
        "radius": RADIUS,
    }


def run(
    root: Path, trial: str, group: str, pin: str, parent: str, methods: list[str]
) -> None:
    cv2.setNumThreads(1)
    if (
        group not in compare.CONTROLS
        or not methods
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("Development only")
    table = share_forecast.Sealed(root, trial, group, pin)
    old = Fixed(root, group, parent)
    if table.issues != old.issues:
        raise ValueError("Incomplete launch list")
    dests = {}
    files = {k: {} for k in methods}
    for k in methods:
        dest = table.folder / f"transfer-{k}"
        dest.mkdir(exist_ok=True)
        sig = freeze(
            dest / "method.json",
            {**policy(group, k), "parent": parent, "forecast": pin},
        )
        dests[k] = dest, sig
    for i, t in enumerate(table.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        s, h, b, m, mask = old.get(t)
        _, _, z = table.load(t, (s, h))
        for k, (dest, sig) in dests.items():
            value = apply(m, z, h, mask, k)
            files[k][str(t)] = tendency.store_file(
                dest / f"{t}.npz", t, sig, s, h, mask, b, value
            )
        if i == 1 or i % 6 == 0:
            LOG.info("%s %d/%d launches", group, i, len(table.issues))
    for k, (dest, sig) in dests.items():
        LOG.info(
            "%s %s %s",
            group,
            k,
            freeze(dest / "receipt.json", {"method": sig, "files": files[k]}),
        )


def score(
    root: Path,
    trial: str,
    group: str,
    methods: list[str],
    pins: list[str],
    workers: int,
) -> None:
    items = {}
    for k, pin in zip(methods, pins, strict=True):
        folder = train.folder(root, trial) / group / f"transfer-{k}"
        items[k] = verification.lock(root, group, folder, pin, policy(group, k))
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument(
        "--methods", nargs="+", choices=tuple(METHODS), default=list(METHODS)
    )
    opts = ap.add_mutually_exclusive_group(required=True)
    opts.add_argument("--pin")
    opts.add_argument("--verify", nargs="+")
    ap.add_argument("--parent")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.pin:
        if not a.parent:
            ap.error("Expected the parent receipt")
        run(a.root, a.trial, a.group, a.pin, a.parent, a.methods)
    else:
        score(a.root, a.trial, a.group, a.methods, a.verify, a.workers)
