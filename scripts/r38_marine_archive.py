"""Ablation replays with the FART marine pressure and wind boundary included."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import buoys
from pipeline.plains import pacific_boundary as coast
from scripts.r38_atmos_archive import Cases, Engine
from scripts.r38_reference import args

LOG = logging.getLogger(__name__)


def current(data: dict) -> np.ndarray:
    """View into the coupled branch in the full or training-only layout."""
    driver = data["driver"]
    return driver if driver.ndim == 4 else driver[2]


def compress(file: Path, state: np.ndarray, driver: np.ndarray, issue: int) -> dict:
    """Store full values only where at least one field changes."""
    if not np.isfinite(state).all() or not np.isfinite(driver).all():
        raise ValueError("Non-finite correction")
    with np.load(file) as old:
        if issue != int(old["issue"]):
            raise ValueError("Time mismatch")
        mask = (state != old["state"]).any((0, 1)) | (driver != current(old)).any(
            (0, 1)
        )
    return {
        "issue": issue,
        "mask": mask,
        "state": state[..., mask],
        "driver": driver[..., mask],
        "version": coast.VERSION,
    }


def restore(archive, change) -> dict:
    if (
        int(archive["issue"]) != int(change["issue"])
        or str(change["version"]) != coast.VERSION
    ):
        raise ValueError("Wrong boundary correction")
    result = {k: archive[k] for k in ("issue", "driver", "state", "ir", "motion", "mw")}
    mask = change["mask"]
    result["state"][..., mask] = change["state"]
    current(result)[..., mask] = change["driver"]
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--years", nargs="+", type=int, required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    dest = opt.root / "marine"
    dest.mkdir(exist_ok=True)
    start = time.monotonic()
    model = Engine(opt.root, opt.device)
    boundary = coast.Boundary(model.core.grid, args("marine-v1"))
    total = 0
    for year in opt.years:
        cases = Cases(opt.root, year, group="marine")
        for i, stamp in enumerate(cases.stamps):
            baseline = opt.root / "atmos" / f"{stamp}.npz"
            if (
                not baseline.is_file()
                or not (opt.root / "archive/goes" / baseline.name).is_file()
            ):
                continue
            inputs = cases.init(i, model)
            j = inputs[0] - cases.b_first
            raw = cases.b[j - buoys.SPAN : j, :20].copy()
            data = model.run(*inputs, marine=(boundary, raw))
            patch = compress(baseline, **data)
            file = dest / baseline.name
            temp = file.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **patch)
            temp.replace(file)
            if total == 0:
                with np.load(baseline) as base, np.load(file) as change:
                    decoded = restore(base, change)
                np.testing.assert_array_equal(data["driver"], current(decoded))
                np.testing.assert_array_equal(data["state"], decoded["state"])
            total += 1
            if total == 1 or total % 10 == 0:
                LOG.info(
                    "%s %d %d bytes %.1fs",
                    stamp,
                    total,
                    file.stat().st_size,
                    time.monotonic() - start,
                )
            if opt.limit and total >= opt.limit:
                return
        del cases
    LOG.info("Complete %d %.1fs", total, time.monotonic() - start)


if __name__ == "__main__":
    main()
