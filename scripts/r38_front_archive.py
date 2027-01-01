"""Precompute small disjoint sensor predictor/label packs for M1 training."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_front as pf
from pipeline.plains import pacific_transport as tr
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def analysis(root: Path, stamp: str, net: cloud.CloudEvolution) -> dict:
    """Only historical scans and the forecast initialized from them are visible."""
    issue = issue_hour(stamp)
    empty = tr.LaunchRadar(
        np.empty((2, 0, 160, 160), np.int8),
        np.empty((2, 0), int),
        np.empty((0, 2), int),
    )
    with (
        np.load(root / "archive/goes" / f"{stamp}.npz") as ir,
        np.load(root / "archive/history" / f"{stamp}.npz") as past,
        np.load(root / "atmos" / f"{stamp}.npz") as z,
    ):
        scene = bands.Scene(issue, z, ir, empty, net)
        front = pf.Forcing.build(scene, past, ir)
    x = np.stack([front.features(h) for h in pf.LEADS])
    paths = front.paths[(list(pf.LEADS), slice(None), slice(None), *pf.IND)]
    return {
        "issue": issue,
        "version": pf.VERSION,
        "x": x,
        "paths": np.rint(paths * 8).astype(np.int16),
        "src": front.source,
        "leads": pf.LEADS,
    }


def future(root: Path, stamp: str) -> np.ndarray:
    """Read labels separately, after all predictors have been computed."""
    if int(stamp[:4]) > 2025:
        raise ValueError("Future year")
    with np.load(root / "targets/infrared" / f"{stamp}.npz") as f:
        h = issue_hour(stamp)
        if int(f["issue"]) != h or not np.array_equal(f["leads"], pf.LEADS):
            raise ValueError("Misaligned case")
        t = f["ends"]
        cutoff = (h + f["leads"][:, None]) * 3600
        if np.any(
            (t > 0) & ((t < cutoff - 720) | (t > cutoff) | (f["produced"] > cutoff))
        ):
            raise ValueError("Out-of-window target")
        return pf.down(f["data"], 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    opt = parser.parse_args()
    root = opt.root
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    net = cloud.load(root / "work/cloud.pt")
    dest = root / "training/front"
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    count = 0
    for path in sorted((root / "targets/infrared").glob("202[1-5]??????.npz")):
        stamp = path.stem
        file = dest / path.name
        if file.exists() or not (root / "archive/history" / path.name).is_file():
            continue
        context = analysis(root, stamp, net)
        target = future(root, stamp)
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **context, y=target)
        tmp.replace(file)
        count += 1
        if count == 1 or count % 20 == 0:
            LOG.info("%s %d %.1fs", stamp, count, time.monotonic() - start)
        if opt.limit and count >= opt.limit:
            break
    LOG.info("Total %d %.1fs", count, time.monotonic() - start)


if __name__ == "__main__":
    main()
