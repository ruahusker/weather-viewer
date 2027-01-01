"""Change the evolving Pacific column while holding the released V4 decoder fixed.

This program creates forecasts only. Re-use the archived surface features
and the same radar, weights, noise and shoreline blend as the matched control.
Only time-stepping of the marine increments changes. No training occurs here.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains.pacific_boundary import Boundary
from scripts.r38_atmos_archive import Cases, Engine
from scripts.r38_controls import ReferenceDecoder
from scripts.r38_marine_archive import restore
from scripts.r38_reference import args
from scripts.r38_windows import at_launch, issue_hour

LOG = logging.getLogger(__name__)


def write(path: Path, **data) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def prepare(root: Path, year: int, device: str, name: str, boundary: bool) -> None:
    cases = Cases(root, year, group=name)
    if not cases.stamps:
        return
    model = Engine(root, device)
    correction = Boundary(model.core.grid, args("marine-v1")) if boundary else None
    start = time.monotonic()
    for i, stamp in enumerate(cases.stamps):
        file = root / name / f"{stamp}.npz"
        if not (root / "marine" / file.name).exists():
            continue
        inputs = cases.init(i, model)
        j = inputs[0] - cases.b_first
        raw = cases.b[j - buoys.SPAN : j, :20].copy()
        field = model.run(
            *inputs,
            marine=(correction, raw) if boundary else None,
            for_fixed_decoder=True,
        )
        with (
            np.load(root / "atmos" / file.name) as a,
            np.load(root / "marine" / file.name) as patch,
        ):
            old = restore(a, patch) if boundary else a
            np.testing.assert_allclose(
                field["driver"], old["driver"][2], rtol=1e-3, atol=0.001
            )
        write(file, **field)
        if i == 0 or i % 10 == 9:
            LOG.info(
                "column %s %d/%d %.1fs",
                stamp,
                i + 1,
                len(cases.stamps),
                time.monotonic() - start,
            )


def replay(root: Path, year: int, device: str, name: str) -> None:
    dest = root / "fixed" / name
    dest.mkdir(exist_ok=True, parents=True)
    decoder = ReferenceDecoder(device)
    n = 0
    start = time.monotonic()
    for path in sorted((root / name).glob(f"{year}??????.npz")):
        stamp = path.stem
        ctrl = root / "controls" / path.name
        if not ctrl.is_file():
            continue
        file = dest / path.name
        t0 = at_launch(root, stamp).times[1]
        if file.is_file():
            with np.load(file) as f:
                if np.array_equal(f["t0"], t0):
                    continue
        with np.load(path) as inputs:
            result = decoder.render(root, stamp, replacement=inputs)
        with np.load(ctrl) as f:
            if not np.array_equal(f["t0"], t0) or int(f["issue"]) != issue_hour(stamp):
                raise ValueError(f"Rerun controls for {stamp}")
            # The r36c V4 arm should reproduce to the stored 0.01 dBZ precision.
            np.testing.assert_array_equal(f["dbz"][:, 0], result["dbz"][:, 0])
        write(file, issue=result["issue"], dbz=result["dbz"][:, 1], t0=t0)
        n += 1
        if n == 1 or n % 10 == 0:
            LOG.info("fixed %s %d %.1fs", stamp, n, time.monotonic() - start)
    LOG.info("Complete %d in %.1fs", n, time.monotonic() - start)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, default=2025, choices=(2025, 2026))
    p.add_argument("--device", default="mps")
    p.add_argument("--marine", action="store_true")
    p.add_argument("--cycles", type=int, choices=(1, 2, 3))
    p.add_argument("--stage", choices=("couple", "decode", "both"), default="both")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    name = "stepped" if not opt.marine else "moored"
    if opt.cycles:
        if opt.stage != "decode":
            raise ValueError("Prepare with r38_cycle before decoding")
        name += f"-cycle{opt.cycles}"
    (opt.root / name).mkdir(exist_ok=True)
    if opt.stage != "decode":
        prepare(opt.root, opt.year, opt.device, name, opt.marine)
    if opt.stage != "couple":
        replay(opt.root, opt.year, opt.device, name)


if __name__ == "__main__":
    main()
