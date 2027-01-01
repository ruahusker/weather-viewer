"""Offline comparison preparation on the secondary 2025 calendar.

Only 06/18 UTC arrivals. Read ABI radiances and motion with recorded acquisition
and production clocks, direct ATMS and the issue radar mosaic. Keep only the
coupled r38 predictors and already decoded controls to minimize disk use.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains import pacific_boundary as coast
from scripts.r38_atmos_archive import Cases, Engine
from scripts.r38_controls import ReferenceDecoder
from scripts.r38_marine_archive import compress
from scripts.r38_reference import Control, args
from scripts.r38_windows import CENTERS, issue_hour

LOG = logging.getLogger(__name__)


def apply(frames: dict, issue: int, sensors: dict, index: int) -> None:
    """Reject any late or incomplete thermal input, including the previous scan."""
    if issue != int(frames["issue"]) or issue % 24 not in (6, 18):
        raise ValueError("Wrong off-hour clock")
    limits = (issue - np.array([1, 0, 1, 0]))[:, None] * 3600
    times = frames["clocks"]
    if times.shape != (4, 6, 2):
        raise ValueError("Wrong GOES observation packet")
    end, published = times.transpose(2, 0, 1)
    if not np.all((limits - 720 <= end) & (end <= published) & (published <= limits)):
        raise ValueError("Out-of-time radiance")
    for k in ("ir", "motion"):
        if (
            frames[k].shape != (sensors[k][index]).shape
            or frames[k].dtype != np.uint8
            or not frames[k].any()
        ):
            raise ValueError(f"Missing {k} fields")
        sensors[k][index] = frames[k]


def save(file: Path, data: dict) -> None:
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(file)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument(
        "--partial",
        action="store_true",
        help="Allow a missing site while preserving its missing-data mask",
    )
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root = opt.root / "offhours"
    for key in ("controls", "marine", "atmos"):
        (root / key).mkdir(exist_ok=True)
    before = time.monotonic()
    n = 0
    with patch(
        "requests.sessions.Session.request", side_effect=AssertionError("Offline only")
    ):
        cases = Cases(root, 2025, group="controls")
        if not cases.stamps:
            LOG.info("Already complete")
            return
        model = Engine(opt.root, opt.device)
        boundary = coast.Boundary(model.core.grid, args("marine-v1"))
        controls = Control()
        v4 = ReferenceDecoder(opt.device)
        for i, stamp in enumerate(cases.stamps):
            if not stamp.startswith("2025") or not stamp.endswith(("06", "18")):
                raise ValueError("Outside secondary 2025 experiment")
            name = f"{stamp}.npz"
            if not all(
                (root / k / name).exists()
                for k in ("offtime", "archive/goes", "archive/history")
            ):
                continue
            received = sum(
                (root / "ncr" / stamp / f"{site}.npz").exists() for site in CENTERS
            )
            if not received or (received < len(CENTERS) and not opt.partial):
                continue
            with np.load(root / "offtime" / name) as ir:
                apply(ir, issue_hour(stamp), cases.sensors, i)
            data = cases.init(i, model)
            shared = model.run(*data)
            j = data[0] - cases.b_first
            raw = cases.b[j - buoys.SPAN : j, :20].copy()
            improved = model.run(*data, marine=(boundary, raw))
            old = controls.render(cases, i)
            decoded = v4.render(root, stamp, packets=(shared, old))
            compact = {
                k: shared[k]
                for k in ("issue", "ir", "motion", "mw", "state", "version", "moored")
            }
            compact["driver"] = shared["driver"][2]
            file = root / "atmos" / name
            save(file, compact)
            save(root / "marine" / name, compress(file, **improved))
            save(root / "controls" / name, decoded)
            n += 1
            LOG.info(
                "%s %d moored %d total %.1fs",
                stamp,
                n,
                shared["moored"],
                time.monotonic() - before,
            )
            del old, improved, shared, decoded, compact
            if opt.limit and n >= opt.limit:
                break
        LOG.info("Complete %d in %.1fs", n, time.monotonic() - before)


if __name__ == "__main__":
    main()
