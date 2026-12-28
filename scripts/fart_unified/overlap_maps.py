"""Independent issuance and pairing of overlapping-area sensitivity experiments."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_unified import (
    alternatives,
    compare,
    overlap,
    region_maps,
    region_preds,
    risk_maps,
    tendency,
    train,
    verification,
)

LOG = logging.getLogger(__name__)
METHODS = {
    **{k: ("matched", k) for k in overlap.RULES},
    **{"full-" + k: ("full", k) for k in ("light", "quarter", "location", "gentle")},
}
PREFIX = "moving-"


def folder(root: Path, group: str, key: str) -> Path:
    if key not in METHODS or group not in alternatives.FULL:
        raise ValueError("Unknown method")
    name = "pairs-matched" if group == "triplets" else "regional"
    return train.folder(root, name) / group / (PREFIX + key)


def method(group: str, key: str) -> dict:
    return {
        "name": PREFIX + key,
        "group": group,
        "parent": region_preds.policy(group)["parent"],
        "full": alternatives.FULL[group],
        "control": compare.CONTROLS.get(group),
        "choice": list(METHODS[key]),
        "source": "scale",
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (overlap, alternatives, region_maps, region_preds, risk_maps)
        },
    }


def issue(root: Path, group: str, keys: list[str], pin: str) -> None:
    cv2.setNumThreads(1)
    parent = region_maps.Reader(root, group, pin)
    other = alternatives.Full(root, group)
    destinations = {}
    for key in keys:
        path = folder(root, group, key)
        path.mkdir(exist_ok=True)
        destinations[key] = (
            path,
            freeze(path / "method.json", {**method(group, key), "probabilities": pin}),
        )
    files = {k: {} for k in keys}
    edges = {k: np.zeros((2, 4), "i8") for k in [*keys, "full", "matched"]}
    for i, t in enumerate(parent.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research reserve")
        x, p, q = parent.get(t)
        maps = {"full": other.get(x), "matched": x.m}
        for k, v in maps.items():
            edges[k] += region_maps.edge_stats(v, x.h, x.mask)
        idx = region_preds.NAMES.index("scale")
        local = risk_maps.enlarge(p[:, idx], x.mask)
        for k, (dest, sig) in destinations.items():
            src, rule = METHODS[k]
            z = overlap.adjust(maps[src], x.mask, x.h, local, q[:, idx], rule)
            x.validate(z)
            edges[k] += region_maps.edge_stats(z, x.h, x.mask)
            files[k][str(t)] = tendency.store_file(
                dest / f"{t}.npz", t, sig, x.s, x.h, x.mask, x.b, z
            )
        if i in (1, 5, len(parent.issues)) or i % 100 == 0:
            LOG.info("Updated %d/%d", i, len(parent.issues))
    for k, (dest, sig) in destinations.items():
        pin = freeze(
            dest / "receipt.json",
            {
                "method": sig,
                "files": files[k],
                "boundaries": edges[k].tolist(),
                "fixed": edges[METHODS[k][0]].tolist(),
            },
        )
        LOG.info("%s %s %s", group, k, pin)


def verify(
    root: Path, group: str, keys: list[str], pins: list[str], workers: int
) -> None:
    items = {
        k: verification.lock(root, group, folder(root, group, k), pin, method(group, k))
        for k, pin in zip(keys, pins, strict=True)
    }
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=alternatives.FULL)
    ap.add_argument("--keys", nargs="+", choices=METHODS, required=True)
    cmd = ap.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--issue")
    cmd.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if not a.keys or len(set(a.keys)) != len(a.keys):
        raise ValueError("Choose different maps")
    if a.issue:
        issue(a.root, a.group, a.keys, a.issue)
    else:
        verify(a.root, a.group, a.keys, a.verify, a.workers)
