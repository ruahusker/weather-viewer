"""Cache past-only Pacific tendency features for the independent clearing trial."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import pacific_clearing as cl
from pipeline.plains import pacific_front as pf
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def generate(root: Path, stamp: str) -> None:
    issue = issue_hour(stamp)
    out = root / "training/tendency" / f"{stamp}.npz"
    if out.is_file():
        return
    with (
        np.load(root / "training/front" / out.name) as data,
        np.load(root / "archive/goes" / out.name) as goes,
        np.load(root / "archive/history" / out.name) as past,
    ):
        if (
            int(data["issue"]) != issue
            or str(data["version"]) != pf.VERSION
            or not np.array_equal(data["leads"], pf.LEADS)
        ):
            raise ValueError("Wrong history release")
        packet = cl.tendencies(issue, goes, past)
        fields = np.stack(
            [cl.advect(packet, z[0]) for z in data["paths"].astype("f") / 8]
        )
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, issue=issue, leads=pf.LEADS, x=fields, version=cl.VERSION)
    tmp.replace(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    t = time.monotonic()
    n = 0
    for root in [opt.root, opt.root / "storms"]:
        (root / "training/tendency").mkdir(exist_ok=True, parents=True)
        for f in sorted((root / "training/front").glob("202[1-5]??????.npz")):
            generate(root, f.stem)
            n += 1
            if n == 1 or n % 50 == 0:
                LOG.info("Tendencies %s %d %.1fs", f.stem, n, time.monotonic() - t)
    LOG.info("Complete %d %.1fs", n, time.monotonic() - t)


if __name__ == "__main__":
    main()
