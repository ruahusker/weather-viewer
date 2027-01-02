"""Replay the production regional code in isolation on a known archived issue.

Rebuild the atmosphere from the issued state, the FART warm start,
mooring and ship observations. Compare against an independently stored
trial only after computing all leads. Do not access public publisher state.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_analysis as pa
from pipeline.plains import pacific_column as column
from pipeline.plains import pacific_cyclone as cyclone
from pipeline.plains import pacific_feed as feed
from pipeline.plains import pacific_refl as pac
from pipeline.plains import pacific_regional as live
from pipeline.plains import plains_v8
from scripts.r37_pacific_replay import RELEASES, load_array
from scripts.r38_examples import initial
from scripts.r38_january import STAMP
from scripts.r38_reference import args
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def archived(root: Path) -> feed.Samples:
    def source(k: str) -> dict:
        with np.load(root / "archive" / k / (STAMP + ".npz")) as f:
            return dict(f)

    return feed.Samples(
        source("goes"), source("history"), initial(root, STAMP), (), 0.0
    )


@torch.inference_mode()
def rebuild(
    root: Path,
    original: Path,
    bundle: live.Bundle,
    obs: feed.Samples,
    *,
    validate: bool,
) -> live.Series:
    issue = issue_hour(STAMP)
    obs.check(issue)
    core, _ = plains_v8.load_neural_atmos_v3_core(
        RELEASES / "fart-core24-v1/neural_atmos_v3.pt", device="cpu"
    )
    core.eval()
    weight = pa.ocean_weights(core.grid)
    reports = np.load(original / "reports30.npy")
    ir = load_array(original, "goes_v2", issue)
    motion = load_array(original, "goes_flow_v1", issue)
    with np.load(original / "raw8.npz") as f:
        mw, raw = f["atms"], f["b"]
    with np.load(original / "candidate8.npz") as f:
        assert int(f["hour"]) == issue
        state, used = pa.cycle(f["state"], weight, issue, root / "case-cycle")
        context = torch.from_numpy(f["ctx"][None])
    if not used:
        raise ValueError("Missing verified warm start")
    with np.load(original / "base8.npz") as f:
        control = pa.advance(core, issue, f["state"], f["ctx"])[:, pa.SURFACE].copy()
    start = pa.flow_nudge(state, motion, weight)
    first, _ = pa.surface_update(start, reports, core.grid, weight, issue * 3600)
    x, anchor = cyclone.realtime_inputs(issue, reports, motion, ir, mw)
    pred, deep = cyclone.infer(original / "cyclone-low.pt", x, anchor)
    out, _ = core(
        torch.from_numpy(first[None]),
        context,
        torch.tensor([issue]),
        column.LEADS,
        short_1h_until=18,
        return_aux=True,
    )
    constrained = cyclone.constrain_forecast(
        core.grid, out[0].numpy(), weight, pred[0], deep[0]
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        # The exact same branch used in the publisher, with pre-fetched data.
        from unittest.mock import patch

        with patch.object(feed, "observe", return_value=obs):
            job = live.Trial(
                pool, issue, bundle.path, live.sha(bundle.path / "release.json")
            )
            job.samples.result()
    job.prepare(
        core, context, out, constrained, control, weight, ir, motion, mw, reports, deep
    )
    water = pac.ocean_grid()
    iy, ix = np.nonzero(water > 0)
    if validate:
        z = job.initial.integrate(args("marine-v1"), raw)
        suffix = "-marine" + (
            "-" + bundle.spec["graph"] if bundle.spec["graph"] else ""
        )
        with np.load(root / "atmos" / (STAMP + suffix + ".npz")) as ref:
            for k in ("mw", "ir", "motion", "state", "driver"):
                check = ref[k][2] if k == "driver" else ref[k]
                np.testing.assert_array_equal(z[k], check)
        LOG.info("Verified regional atmosphere, initialized steering and sensors")
    return job.compute(args("marine-v1"), raw, iy, ix)


def check(
    root: Path, name: str, series: live.Series, *, adjusted: Path | None = None
) -> dict:
    """Compare the same member, or verify its precursor before saving an extension."""
    folder = root / "case" / name
    with np.load(folder / "domain.npz") as z:
        rows, cols = z["rows"], z["cols"]
        if adjusted is not None:
            if series.offsets is None or adjusted.resolve() == folder.resolve():
                raise ValueError("Need a separate location and survival forecast")
            adjusted.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(adjusted / "domain.npz", **dict(z))
    water = pac.ocean_grid()
    mask = water[rows, cols] > 0
    ids = np.flatnonzero(mask)
    index = np.full(water.shape, -1, int)
    index[water > 0] = np.arange(series.values.shape[1])
    pick = index[rows[ids], cols[ids]]
    assert (pick >= 0).all()
    w = water[rows[ids], cols[ids]]
    offsets = None if series.offsets is None else series.offsets[:, pick]
    part = live.Series(
        series.issue,
        series.values[:, pick],
        series.settings,
        offsets if adjusted is None else None,
    )
    values = []
    for h in range(19):
        with np.load(folder / f"f{h:02}.npz") as f:
            base, old, expected = f["dbz"].astype("f")
            if adjusted is not None:
                pressure = f["pressure"]
        v = old.copy()
        if h:
            v[ids] = base[ids]
        out = part.merge(series.issue, h, v, ids, w)
        np.testing.assert_array_equal(out[~mask], old[~mask])
        if not h:
            np.testing.assert_array_equal(out, old)
        np.testing.assert_array_equal(np.isfinite(out), np.isfinite(expected))
        measured = mask & np.isfinite(expected)
        mae = (
            float(np.abs(out[measured] - expected[measured]).mean())
            if measured.any()
            else None
        )
        classes = np.array(
            [((out >= k) != (expected >= k)).sum() for k in (5, 20, 35, 45)]
        )
        values.append(
            {
                "hour": h,
                "changes": classes.tolist(),
                "mae": mae,
                "cells": int(measured.sum()),
            }
        )
        if classes.max() > 0.002 * measured.sum() or (
            h and (mae is None or mae > 0.06)
        ):
            raise ValueError(f"Cross-host mismatch {values[-1]}")
        if adjusted is not None:
            # Hold the exact archived precursor and all other variables fixed.
            # The independent publication comparison above bounds roundoff.
            from pipeline.plains.pacific_survival import correct

            new = expected.copy()
            if h:
                new[ids] = np.round(correct(new[ids], offsets[h - 1]), 2)
            np.savez_compressed(
                adjusted / f"f{h:02}.npz",
                hour=h,
                issue=series.issue,
                pressure=pressure,
                dbz=np.stack([base, old, new]),
            )
    LOG.info(
        "Verified %d frames. Category disagreements %s",
        len(values),
        np.sum([v["changes"] for v in values], 0),
    )
    return {"cases": values}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument(
        "--write-adjusted",
        type=Path,
        help="Replay the archived Harbor case with survival",
    )
    p.add_argument("--validate", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    t = time.monotonic()
    b = live.Bundle.open(opt.folder, live.sha(opt.folder / "release.json"))
    obs = feed.observe(issue_hour(STAMP)) if opt.fetch else archived(opt.root)
    series = rebuild(opt.root, opt.original, b, obs, validate=opt.validate)
    dt = time.monotonic() - t
    LOG.info(
        "Complete %.2fs, peak RSS %d",
        dt,
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if opt.compare or opt.write_adjusted:
        name = "harbor" if opt.write_adjusted else b.spec["candidate"]
        info = check(opt.root, name, series, adjusted=opt.write_adjusted)
        info["seconds"] = dt
        file = opt.folder.parent / (b.spec["candidate"] + "-comparison.json")
        file.write_text(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
