"""Sealed daily forecast comparisons. No verification data in this module."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import arrays, forecast, native, native_draw, protect

LOG = logging.getLogger(__name__)


@dataclass
class Pair:
    t: int
    s: np.ndarray
    h: np.ndarray
    b: np.ndarray
    m: np.ndarray
    mask: np.ndarray
    p: np.ndarray

    def validate(self, maps: np.ndarray) -> None:
        if (
            maps.shape != self.b.shape
            or self.b.shape != (len(self.h), 128, 128)
            or self.b.dtype != np.float32
            or maps.dtype != np.float32
            or self.mask.dtype != bool
            or self.mask.shape != self.b.shape
            or not np.isfinite(maps).all()
            or not np.isfinite(self.b).all()
            or not np.array_equal(maps >= 35, self.b >= 35)
        ):
            raise ValueError("Invalid daily maps")
        fixed = (self.b >= 35) | ~self.mask | (self.h[:, None, None] <= 15)
        if not np.array_equal(maps[fixed], self.b[fixed]):
            raise ValueError("Protected region changed")


class Daily:
    def __init__(self, root: Path, group: str, pin: str) -> None:
        self.pairs = native.roster(root, group)
        self.folder = root / "unified" / group / "decisions"
        self.rec = archive.read(self.folder / "receipt.json", pin)
        spec = archive.read(self.folder / "method.json", self.rec["method"])
        if (
            spec["group"] != group
            or spec["reference"] != cases.REF
            or spec["code"] != digest(Path(native_draw.__file__))
            or set(self.pairs) != set(map(int, self.rec["files"]))
            or sum(map(len, self.pairs.values())) != self.rec["counts"][0]
        ):
            raise ValueError("Unmatched reference calendar")
        self.issues = sorted(self.pairs)
        self.pin = pin

    def get(self, t: int) -> Pair:
        path = self.folder / f"{t}.npz"
        if digest(path) != self.rec["files"][str(t)]:
            raise ValueError("Changed daily choices")
        with np.load(path, allow_pickle=False) as z:
            x = Pair(t, z["site"], z["lead"], z["base"], z["fixed"], z["mask"], z["p"])
            if (
                int(z["issue"]) != t
                or str(z["method"]) != self.rec["method"]
                or list(zip(x.s, x.h, strict=True)) != self.pairs[t]
                or x.p.shape != (len(x.h), 32, 32, len(forecast.NAMES))
            ):
                raise ValueError("Changed site or valid hour")
            x.validate(x.m)
            forecast.check(x.p)
            return x


def aligned(d: arrays.Launch, x: Pair) -> np.ndarray:
    use = arrays.same_year(d.t, d.leads) & (d.leads >= 13)
    if (
        d.t != x.t
        or not np.array_equal(d.leads[use], x.h)
        or not np.array_equal(d.sites[use], x.s)
    ):
        raise ValueError("Wrong issued fields")
    return d.data[use]


def save(folder: Path, method: str, x: Pair, fields: dict) -> str:
    path = folder / f"{x.t}.npz"
    if (
        set(fields) & {"site", "lead", "issue", "method", "base", "fixed", "mask"}
        or not fields
    ):
        raise ValueError("Reserved map identifier")
    for m in fields.values():
        x.validate(m)
    if not path.exists():
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f, issue=x.t, site=x.s, lead=x.h, method=method, **fields
            )
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["method"]) != method
            or int(z["issue"]) != x.t
            or not np.array_equal(z["site"], x.s)
            or not np.array_equal(z["lead"], x.h)
            or any(not np.array_equal(z[k], v) for k, v in fields.items())
        ):
            raise ValueError("Changed daily maps")
    return digest(path)


def controls(root: Path, pin: str) -> None:
    cv2.setNumThreads(1)
    parent = Daily(root, "development", pin)
    folder = parent.folder.parent / "guard"
    folder.mkdir(exist_ok=True)
    keys = list(protect.METHODS)
    method = freeze(
        folder / "method.json",
        {
            "group": "development",
            "parent": pin,
            "arms": keys,
            "code": digest(Path(__file__)),
            "policy": digest(Path(protect.__file__)),
        },
    )
    files = {}
    for j, t in enumerate(parent.issues, 1):
        x = parent.get(t)
        fields = protect.apply(x.b, x.m, x.mask, keys)
        files[str(t)] = save(folder, method, x, fields)
        if j % 100 == 0:
            LOG.info("Daily controls %d", j)
    LOG.info(
        "Ready %s", freeze(folder / "receipt.json", {"method": method, "files": files})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("pin")
    a = ap.parse_args()
    controls(a.root, a.pin)
