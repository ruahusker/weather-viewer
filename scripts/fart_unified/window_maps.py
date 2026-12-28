"""Write protected 3 km maps and audit overlapping-region changes before verification."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    choices,
    compare,
    overlap_maps,
    protect,
    region_maps,
    region_preds,
    tendency,
    train,
    verification,
)

LOG = logging.getLogger(__name__)
BASES = ("full-location", "full-light")
SOURCE = {
    "extra": [
        "b61228fe7c1eb981758e42b1dee3251dd1c9e8e4abebe132343cbf4d1cc1e8f7",
        "277f45b79bf4f41f95002ffc48ded2b9c08af2aec98c7b76859fe340bafa0ad7",
    ],
    "fit": [
        "ca3236f19d58de83f826c69e504d0325cc37c1baf8b17d4545676395b25b3bef",
        "5934c1e85cc6df5be9078f26f95f99388025c7b0848de50463327c5a36c5634e",
    ],
    "triplets": [
        "92ae2fdfe6737b9ccf652c62707ea102d49dd4c3778a8f99053a2cac0302c284",
        "f8d0c4481adbd5772ab1ab4e224160b1ce3c9e5e27c217bf063a386605505c98",
    ],
}
CONTROL = "centered"
WEIGHT = 1 / 3


def folder(root: Path, group: str, key: str) -> Path:
    if group not in SOURCE or not key or not key.replace("-", "").isalnum():
        raise ValueError("Unrecognized experiment")
    trial = "pairs-matched" if group == "triplets" else "regional"
    return train.folder(root, trial) / group / key


def policy(group: str, key: str) -> dict:
    return {
        "name": key,
        "parent": region_preds.policy(group)["parent"],
        "control": compare.CONTROLS.get(group),
        "group": group,
        "writer": digest(Path(__file__)),
        "inputs": SOURCE[group],
        "upstream": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                region_preds,
                overlap_maps,
                protect,
                tendency,
                choices,
                region_maps,
            )
        },
    }


class Writer:
    def __init__(self, root: Path, group: str, key: str, inputs: dict, issues: list):
        self.folder = folder(root, group, key)
        self.folder.mkdir(exist_ok=True)
        self.method = freeze(
            self.folder / "method.json", {**policy(group, key), "recipe": inputs}
        )
        self.files = {}
        self.issues = list(issues)
        self.edge = np.zeros((2, 4), dtype="i8")
        self.counts = np.zeros((2, 4), dtype="i8")

    def save(self, x: choices.Pair, m: np.ndarray) -> None:
        if x.t != self.issues[len(self.files)] or str(x.t) in self.files:
            raise ValueError("Unexpected issue")
        if shutil.disk_usage(self.folder).free < 24 * 2**30:
            raise RuntimeError("Research reserve")
        x.validate(m)
        self.files[str(x.t)] = tendency.store_file(
            self.folder / f"{x.t}.npz", x.t, self.method, x.s, x.h, x.mask, x.b, m
        )
        self.edge += region_maps.edge_stats(m, x.h, x.mask)
        for j, use in enumerate((x.h <= 35, x.h > 35)):
            a = x.mask[use]
            b = x.b[use] >= 20
            c = m[use] >= 20
            self.counts[j] += [
                a.sum(),
                (a & b).sum(),
                (a & c).sum(),
                (a & (b != c)).sum(),
            ]

    def finish(self) -> str:
        if not self.issues or list(map(int, self.files)) != self.issues:
            raise ValueError("Incomplete issue set")
        receipt = freeze(
            self.folder / "receipt.json",
            {
                "method": self.method,
                "files": self.files,
                "boundaries": self.edge.tolist(),
                "area": self.counts.tolist(),
            },
        )
        LOG.info("%s %s", self.folder.name, receipt)
        return receipt


class Reader:
    """Check the full-radar placement and light amount alternatives against the same launch."""

    def __init__(self, root: Path, group: str):
        self.parents = []
        for key, pin in zip(BASES, SOURCE[group], strict=True):
            home = overlap_maps.folder(root, group, key)
            meta = archive.read(home / "receipt.json", pin)
            spec = archive.read(home / "method.json", meta["method"])
            if any(spec[k] != v for k, v in overlap_maps.method(group, key).items()):
                raise ValueError("Mismatched forecast convention")
            self.parents.append((home, meta))

    def get(self, x: choices.Pair) -> tuple:
        maps = []
        for home, meta in self.parents:
            path = home / f"{x.t}.npz"
            if digest(path) != meta["files"][str(x.t)]:
                raise ValueError("Unrecognized previous study")
            with np.load(path, allow_pickle=False) as z:
                if (
                    int(z["issue"]) != x.t
                    or str(z["method"]) != meta["method"]
                    or not np.array_equal(z["site"], x.s)
                    or not np.array_equal(z["lead"], x.h)
                    or not np.array_equal(z["mask"], x.mask[::3])
                ):
                    raise ValueError("Different windows")
                m = z["maps"]
            x.validate(m)
            maps.append(m)
        return tuple(maps)


def centered(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Use the preselected weak coverage correction in linear echo power."""
    field = protect.mix(a, b, np.full_like(a, WEIGHT))
    if not np.array_equal(a >= 5, field >= 5) or not np.array_equal(a >= 5, b >= 5):
        raise ValueError("Weak echo footprint changed from the full-radar parent")
    return field


def baseline(root: Path, group: str) -> None:
    cv2.setNumThreads(1)
    p = region_preds.parents(root, group)
    archive = Reader(root, group)
    w = Writer(root, group, CONTROL, {"amount_weight": WEIGHT}, p.issues)
    for t in p.issues:
        row, _ = p.get(t)
        w.save(row, centered(*archive.get(row)))
    w.finish()


def verify(
    root: Path, group: str, keys: list[str], pins: list[str], workers: int
) -> None:
    if len(keys) != len(set(keys)):
        raise ValueError("Repeated forecast")
    items = {
        k: verification.lock(root, group, folder(root, group, k), p, policy(group, k))
        for k, p in zip(keys, pins, strict=True)
    }
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=SOURCE)
    ap.add_argument("--workers", type=int, default=3)
    cmd = ap.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--center", action="store_true")
    cmd.add_argument("--verify", nargs="+")
    args = ap.parse_args()
    if args.center:
        baseline(args.root, args.group)
    else:
        names, pins = zip(*(k.split("=") for k in args.verify), strict=True)
        verify(args.root, args.group, names, pins, args.workers)
