"""Issued marine columns for the additional 2021–24 training clocks.

Keep the final coupled state and its own driver only. Do not read later
radar or generate comparator maps. The original 2025 time-shift study is
a separate stress test. Reuse its thermal acquisition checks only.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains import pacific_boundary as coast
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_column as column
from scripts.r38_atmos_archive import Cases, Engine
from scripts.r38_offline import apply, save
from scripts.r38_reference import args
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        choices=range(2021, 2025),
        default=[2024, 2023, 2022, 2021],
    )
    opt = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    root = opt.root / "train06"
    dest = root / "resolved"
    dest.mkdir(exist_ok=True)
    n = 0
    start = time.monotonic()
    with patch(
        "requests.sessions.Session.request", side_effect=AssertionError("Offline only")
    ):
        engine = Engine(opt.root, opt.device)
        boundary = coast.Boundary(engine.core.grid, args("marine-v1"))
        for year in opt.years:
            cases = Cases(root, year, group="resolved")
            for i, stamp in enumerate(cases.stamps):
                if not stamp.startswith(str(year)) or not stamp.endswith(("06", "18")):
                    raise ValueError("Incorrect training time")
                if shutil.disk_usage(dest).free < 9 * 2**30:
                    raise RuntimeError("Preserve training space")
                name = f"{stamp}.npz"
                if not all(
                    (root / key / name).is_file()
                    for key in ("offtime", "archive/goes", "archive/history")
                ):
                    continue
                with np.load(root / "offtime" / name) as thermal:
                    apply(thermal, issue_hour(stamp), cases.sensors, i)
                try:
                    data = cases.init(i, engine)
                    j = data[0] - cases.b_first
                    reports = cases.b[j - buoys.SPAN : j, :20].copy()
                    state = engine.run(*data, marine=(boundary, reports))
                except ValueError as error:
                    if str(error) not in (
                        "Missing station analysis",
                        "Too few marine observations",
                    ):
                        raise
                    LOG.warning("%s %s", stamp, error)
                    continue
                for label, x in zip(("ir", "motion", "mw"), data[4:7], strict=True):
                    state[label] = x[(..., *cloud.WEST)]
                state.update(boundary=coast.VERSION, version=column.VERSION)
                save(dest / name, state)
                n += 1
                if n == 1 or n % 10 == 0:
                    LOG.info("Resolved %s %d %.1fs", stamp, n, time.monotonic() - start)
                if opt.limit and n >= opt.limit:
                    return
            del cases
    LOG.info("Complete %d in %.1fs", n, time.monotonic() - start)


if __name__ == "__main__":
    main()
