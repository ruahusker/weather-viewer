"""Replay fixed FART coastal inputs without access to verification labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_confidence as conf
from scripts.r38_direct import Run, select
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
FIXED = "485c19e279f931f126c108f77b98a8e96fa2a7d1863e55703444ca145163cdf7"
CALENDAR = "9e71ebc039a77dd7cb32613ebda1a99e225d1b601d76cd5a5ebde9fe719a718a"


def driver(root: Path) -> Run:
    opt = argparse.Namespace(
        root=root,
        offhours=False,
        stream=False,
        front=None,
        spectral="sigFour",
        marine=True,
        device="cpu",
        coherent=True,
        wave=True,
        steering="flowWater",
        balanced=True,
        rain_motion="rainA",
        gradient=True,
        renewal="phase",
        coupled=False,
        hydro=None,
        passive=False,
        finite_rate=False,
        settings=root / "settings/harbor.json",
        nets=["pairWindB"],
        innovation=True,
        station_model=None,
        life="seedChange",
        life_gain=0.55,
    )
    sim = Run(opt)
    raw = (root / "logs/final-plan/run.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FIXED or json.loads(raw) != json.loads(
        json.dumps(sim.definition)
    ):
        raise ValueError("Unexpected configuration")
    return sim


def calendar(root: Path, sample: str) -> tuple[Path, list[str]]:
    if sample == "confirmation":
        path = root / "confirmation"
        contents = (path / "obs/origins-2026.json").read_bytes()
        if hashlib.sha256(contents).hexdigest() != CALENDAR:
            raise ValueError("Separate 2026 calendar required")
        return path, [r["stamp"] for r in json.loads(contents)]
    path = root / "offhours" if sample == "alternate" else root
    years = range(2021, 2025) if sample == "train" else [2025]
    dates = []
    for year in years:
        for f in sorted((path / "marine").glob(f"{year}??????.npz")):
            if (
                (path / "archive/history" / f.name).is_file()
                and (path / "archive/goes" / f.name).is_file()
                and (path / "ncr" / f.stem).is_dir()
            ):
                dates.append(f.stem)
    return path, dates


def geometry(sim: Run) -> tuple:
    # Store only native 12 km blocks with eligible water, independent of radar.
    ok = sim.weights > 0
    pairs = np.stack([sim.r[ok] // 4, sim.c[ok] // 4], 1)
    return tuple(np.unique(pairs, axis=0).T)


@torch.inference_mode()
def build(
    sim: Run, stamp: str, cells: tuple, dest: Path, save_echo: bool, test: bool
) -> None:
    model, t0 = sim.initialize(stamp)
    data = []
    maps = []
    for h in range(1, 19):
        native, inputs = conf.evaluate(model, h)
        if test and h in (1, 6, 12, 18):
            np.testing.assert_array_equal(native, model.intensity(h))
        data.append(inputs[:, cells[0], cells[1]].T)
        if save_echo:
            maps.append(select(native, sim.r, sim.c, sim.weights))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=issue_hour(stamp),
        t0=t0,
        version=conf.VERSION,
        base=FIXED,
        features=np.stack(data),
        cells=np.stack(cells),
        dbz=np.array(maps, dtype="f"),
    )
    tmp.replace(dest)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sample", choices=("train", "primary", "alternate", "confirmation"))
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    p.add_argument("--limit", type=int)
    p.add_argument("--check", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sim = driver(opt.root)
    sim.root, dates = calendar(opt.root, opt.sample)
    random.Random(3891).shuffle(dates)
    i, n = opt.shard
    dates = dates[: opt.limit][i::n]
    folder = sim.root / "confidence" / opt.sample
    folder.mkdir(exist_ok=True, parents=True)
    cells = geometry(sim)
    t = time.monotonic()
    LOG.info("%s %d dates %d blocks", opt.sample, len(dates), len(cells[0]))
    for j, stamp in enumerate(dates, 1):
        dest = folder / f"{stamp}.npz"
        if dest.exists():
            continue
        if not (sim.root / "marine" / dest.name).exists():
            LOG.warning("No atmosphere %s", stamp)
            continue
        build(sim, stamp, cells, dest, opt.sample != "train", opt.check)
        LOG.info("%s %d/%d %.2fs", stamp, j, len(dates), time.monotonic() - t)


if __name__ == "__main__":
    main()
