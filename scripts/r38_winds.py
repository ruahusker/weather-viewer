"""Send only forecast winds from the observation-initialized archive.

No verifying observations are opened. This program can be piped to
scripts/r38_transfer.py --winds so there is no second archive on the M5.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_boundary as coast
from pipeline.plains import pacific_front as pf
from pipeline.plains import pacific_rainflow as rain
from pipeline.plains import pacific_spin as spin
from scripts.r38_transfer import send
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def packed(root: Path, stem: str, *, layers: bool = False) -> bytes:
    t = issue_hour(stem)
    f = f"{stem}.npz"
    with (
        np.load(root / "atmos" / f) as base,
        np.load(root / "marine" / f) as marine,
        np.load(root / "archive/goes" / f) as goes,
    ):
        if (
            not 2021 <= int(stem[:4]) <= 2025
            or int(base["issue"]) != t
            or int(marine["issue"]) != t
            or str(marine["version"]) != coast.VERSION
        ):
            raise ValueError("Wrong issued boundary")
        z = base["state"]
        z[..., marine["mask"]] = marine["state"]
        if layers:
            f = io.BytesIO()
            np.savez_compressed(
                f, issue=t, version=rain.VERSION, profile=rain.pack(z.astype("f"))
            )
            return f.getvalue()
        calc = spin.Wave(z.astype("f"), goes, t)
        wind = calc.integrate()[0]
        age = (t * 3600 - goes["clocks"][0, 0]) / 3600
    # Retain units of 12 km per hour even when sampling every other point.
    dense = np.rint(pf.reduce(wind, 2) * 128)
    if not np.isfinite(dense).all() or np.abs(dense).max() >= 32767:
        raise ValueError("Invalid flow")
    f = io.BytesIO()
    np.savez_compressed(
        f, issue=t, version=spin.VERSION, age=age, wind=dense.astype("i2")
    )
    return f.getvalue()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--layers", action="store_true")
    opt = p.parse_args()
    if not 0 <= opt.shard[0] < opt.shard[1]:
        p.error("Invalid shard")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    hashes = [
        hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        for module in ((spin, coast, rain) if opt.layers else (spin, coast))
    ]
    send(
        sys.stdout.buffer,
        "models.json",
        json.dumps(
            {"hashes": hashes, "version": rain.VERSION if opt.layers else spin.VERSION}
        ).encode(),
    )
    roots = (opt.root, opt.root / "storms")
    items = [
        (root, f.stem)
        for root in roots
        for f in (root / "training/layers").glob("202[1-5]??????.npz")
    ]
    if len({k for _, k in items}) != len(items):
        raise ValueError("Overlapping archive roots")
    starts = sorted(items, key=lambda t: t[1], reverse=True)[
        opt.shard[0] :: opt.shard[1]
    ]
    t = time.monotonic()
    n = 0
    for root, stamp in starts:
        send(sys.stdout.buffer, stamp + ".npz", packed(root, stamp, layers=opt.layers))
        n += 1
        if n == 1 or n % 20 == 0:
            LOG.info("%s %d %.1fs", stamp, n, time.monotonic() - t)
        if opt.limit and n >= opt.limit:
            break
    send(sys.stdout.buffer, "end", str(n).encode())


if __name__ == "__main__":
    main()
