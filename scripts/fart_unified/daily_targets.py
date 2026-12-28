"""Recheck 2025 late radar sensitivity over all measured daily sequences.

The inventory contains observed station-hours only. A recurring station-hour
must reproduce the exact measured pixels. Retain every exposure in the
scores, fetch each qualifying raw observation once and store only flags.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout
from scripts.fart_moisture.following_inputs import center
from scripts.fart_storm import archive
from scripts.fart_unified import (
    dry_diagnosis,
    polar_daily,
    polar_fields,
    storm_daily_frames,
)

LOG = logging.getLogger(__name__)
SIZE = 3505


def source(root: Path) -> Path:
    return root / "unified/qc/daily-windows"


def dest(root: Path) -> Path:
    return root / "unified/qc/daily-masks"


def design() -> dict:
    return {
        "radar": polar_daily.RADAR,
        "original": polar_daily.ORIGINAL,
        "calendar": dry_diagnosis.PINS["triplets"],
        "selection": "Every measured hour in windows ending F36-60 with any echo at 20 dBZ. Once per site/time.",
        "reader": digest(Path(storm_daily_frames.__file__)),
        "program": digest(Path(__file__)),
        "method": polar_fields.method("fit"),
    }


def key(site: str, tick: int) -> str:
    if (
        storm_holdout.stamp(tick).year != 2025
        or len(site) != 3
        or not site.isalnum()
        or site != site.upper()
    ):
        raise ValueError("Only 2025 development station-hours")
    return f"{site}-{tick}"


def verify(file: Path, name: str, method: str) -> tuple:
    if file.is_symlink():
        raise ValueError("Unexpected inventory link")
    with np.load(file, allow_pickle=False) as z:
        site = str(z["site"])
        tick = int(z["tick"])
        y = z["y"]
        if (
            str(z["method"]) != method
            or key(site, tick) != name
            or y.shape != (128, 128)
            or y.dtype != np.float32
            or np.isinf(y).any()
            or not (y >= 20).any()
            or not np.array_equal(center(site), z["center"])
        ):
            raise ValueError("Changed or empty development scene")
        return site, tick, y


def export(root: Path) -> str:
    folder = source(root)
    folder.mkdir(parents=True, exist_ok=True)
    signature = freeze(folder / "method.json", design())
    measured = {}
    files = {}
    count = 0
    wet = 0
    for row in storm_daily_frames.frames(
        root,
        dry_diagnosis.CONTROL,
        dry_diagnosis.PINS["triplets"],
        polar_daily.ORIGINAL,
    ):
        # A transition ending at F36 can start at F34. Screen both endpoints.
        if row.endpoint - row.issue < 36:
            continue
        tick = row.issue + row.lead
        name = key(row.site, tick)
        count += 1
        signal = bool((row.y >= 20).any())
        if measured.setdefault(name, signal) != signal:
            raise ValueError("Conflicting daily observations")
        if not signal:
            continue
        wet += 1
        f = folder / (name + ".npz")
        if not f.exists():
            with f.with_suffix(".part").open("wb") as fp:
                np.savez_compressed(
                    fp,
                    site=row.site,
                    tick=tick,
                    method=signature,
                    center=center(row.site),
                    y=row.y,
                )
            f.with_suffix(".part").replace(f)
        _, _, a = verify(f, name, signature)
        if not np.array_equal(a, row.y, equal_nan=True):
            raise ValueError(f"Unmatched duplicate {name}")
        files[name] = digest(f)
    if (count, wet, len(measured), len(files)) != (5069, 4226, 4192, SIZE):
        raise ValueError("Changed daily radar coverage")
    return freeze(
        folder / "receipt.json",
        {
            "method": signature,
            "frames": count,
            "qualified": wet,
            "distinct": len(measured),
            "files": files,
        },
    )


def tasks(src: Path, out: Path, rec: dict, sig: str):
    for name, sha in sorted(rec["files"].items()):
        f = src / (name + ".npz")
        if f.is_symlink() or f.parent != src or digest(f) != sha:
            raise ValueError("Changed scene")
        s, t, y = verify(f, name, rec["method"])
        yield out, sig, s, t, center(s), y


def run(root: Path, inputs: str, workers: int) -> str:
    src = source(root)
    rec = archive.read(src / "receipt.json", inputs)
    if (
        len(rec["files"]) != SIZE
        or archive.read(src / "method.json", rec["method"]) != design()
        or workers not in (1, 2, 3)
        or shutil.disk_usage(root).free < 24 * 2**30 + 24 * 2**20
    ):
        raise ValueError("Check daily inventory, worker count and free space")
    out = dest(root)
    out.mkdir(parents=True, exist_ok=True)
    sig = freeze(
        out / "method.json",
        {
            "source": inputs,
            "settings": rec["method"],
            "masks": digest(Path(polar_fields.__file__)),
        },
    )
    files = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers, initializer=winds.initialize) as pool:
        for k, sha in pool.map(polar_fields.process, tasks(src, out, rec, sig)):
            files[k] = sha
            if len(files) in (1, SIZE) or not len(files) % 100:
                LOG.info(
                    "Verified %d/%d wet station-hours in %.1fs",
                    len(files),
                    SIZE,
                    time.monotonic() - start,
                )
    if set(files) != set(rec["files"]):
        raise ValueError("Incomplete verification")
    return freeze(out / "receipt.json", {"method": sig, "files": files})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--inputs")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=2)
    args = p.parse_args()
    receipt = (
        run(args.root, args.inputs, args.workers) if args.inputs else export(args.root)
    )
    LOG.info("Daily volumes %s", receipt)
