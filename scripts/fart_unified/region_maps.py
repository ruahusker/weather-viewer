"""Issue equal-count, count-only and joint location forecasts using pinned inputs."""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import compare, risk_maps, tendency, train, verification
from scripts.fart_unified import region_preds as pred
from scripts.fart_unified import regional as r

LOG = logging.getLogger(__name__)
RULES = {
    "identity": ("baseline", "joint"),
    "equal": ("scale", "equal"),
    "amount": ("scale", "amount"),
    "scale": ("scale", "joint"),
    "broad": ("scale", "broad"),
    "wide": ("wide", "joint"),
    "terrain": ("terrain", "joint"),
    "turned": ("turned", "joint"),
    "both": ("both", "joint"),
    "rotated": ("rotated", "joint"),
}
PREFIX = "quota-"


def folder(root: Path, g: str, k: str) -> Path:
    if g not in pred.GROUPS or k not in RULES:
        raise ValueError("Unknown arm")
    if g == "triplets":
        return train.folder(root, "pairs-matched") / g / (PREFIX + k)
    if g == "development":
        return root / "unified" / g / (PREFIX + k)
    return train.folder(root, "regional") / g / (PREFIX + k)


def policy(g: str, k: str) -> dict:
    return {
        "group": g,
        "name": PREFIX + k,
        "arms": [PREFIX + k],
        "parent": pred.policy(g)["parent"],
        "control": compare.CONTROLS.get(g),
        "code": digest(Path(__file__)),
        "allocator": digest(Path(r.__file__)),
        "inputs": digest(Path(pred.__file__)),
        "rules": list(RULES[k]),
        "settings": list(r.ALLOWED[RULES[k][1]]),
        "size": r.WIDTH,
        "extra": r.EXTRA,
    }


class Reader:
    def __init__(self, root: Path, group: str, pin: str) -> None:
        self.folder = pred.home(root, group)
        self.rec = archive.read(self.folder / "receipt.json", pin)
        self.parent = pred.parents(root, group)
        self.issues = self.parent.issues
        self.sig = self.rec["method"]
        if archive.read(self.folder / "method.json", self.sig) != pred.policy(
            group
        ) or set(map(int, self.rec["files"])) != set(self.issues):
            raise ValueError("Incomplete regional forecast")

    def get(self, t: int) -> tuple:
        row, _ = self.parent.get(t)
        p, q = pred.read(self.folder, row, self.sig, self.rec["files"][str(t)])
        return row, p, q


def edge_stats(x: np.ndarray, h: np.ndarray, mask: np.ndarray) -> np.ndarray:
    e = r.edge_counts(x, mask)
    return np.stack([e[h <= 35].sum(0), e[h > 35].sum(0)])


def run(root: Path, g: str, pin: str, keys: list[str]) -> None:
    cv2.setNumThreads(1)
    reader = Reader(root, g, pin)
    work = {}
    records = {k: {} for k in keys}
    edge = {k: np.zeros((2, 4), "i8") for k in [*keys, "fixed"]}
    for k in keys:
        d = folder(root, g, k)
        d.mkdir(parents=True, exist_ok=True)
        sig = freeze(d / "method.json", {**policy(g, k), "probabilities": pin})
        work[k] = d, sig
    start = time.monotonic()
    for j, t in enumerate(reader.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        row, p, q = reader.get(t)
        edge["fixed"] += edge_stats(row.m, row.h, row.mask)
        for source in dict.fromkeys(RULES[k][0] for k in keys):
            i = pred.NAMES.index(source)
            local = risk_maps.enlarge(p[:, i], row.mask)
            for k in keys:
                if RULES[k][0] != source:
                    continue
                d, sig = work[k]
                out = r.allocate(row.m, row.mask, row.h, local, q[:, i], RULES[k][1])
                row.validate(out)
                edge[k] += edge_stats(out, row.h, row.mask)
                if g == "development":
                    sha = pred.choices.save(d, sig, row, {PREFIX + k: out})
                else:
                    sha = tendency.store_file(
                        d / f"{t}.npz", t, sig, row.s, row.h, row.mask, row.b, out
                    )
                records[k][str(t)] = sha
        if j in (1, 5, len(reader.issues)) or j % 50 == 0:
            LOG.info(
                "Mapped %s %d/%d %.1fs",
                g,
                j,
                len(reader.issues),
                time.monotonic() - start,
            )
    for k, (d, sig) in work.items():
        v = freeze(
            d / "receipt.json",
            {
                "method": sig,
                "files": records[k],
                "boundaries": edge[k].tolist(),
                "fixed": edge["fixed"].tolist(),
            },
        )
        LOG.info("%s %s %s", g, k, v)


def verify(root: Path, g: str, keys: list[str], pins: list[str], workers: int) -> None:
    if g not in compare.CONTROLS:
        raise ValueError("Use the timing or daily comparison")
    items = {
        k: verification.lock(root, g, folder(root, g, k), p, policy(g, k))
        for k, p in zip(keys, pins, strict=True)
    }
    verification.verify(root, g, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=pred.GROUPS)
    ap.add_argument("--keys", nargs="+", choices=RULES, required=True)
    cmd = ap.add_mutually_exclusive_group(required=True)
    cmd.add_argument("--issue")
    cmd.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if not a.keys or len(set(a.keys)) != len(a.keys):
        raise ValueError("Choose distinct comparators")
    if a.issue:
        run(a.root, a.group, a.issue, a.keys)
    else:
        verify(a.root, a.group, a.keys, a.verify, a.workers)
