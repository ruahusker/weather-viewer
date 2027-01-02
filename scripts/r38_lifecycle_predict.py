"""Forecast the calibration launches from archived observation-only drivers.

The output is a small 24 km patch around each evaluation site, sampled
from a single integrated Pacific field. The model never receives a site
number, radar outcome, target time image or verification mask.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipeline.plains import pacific_airmass as air
from pipeline.plains import pacific_front as front
from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_lifecycle as life
from pipeline.plains import pacific_spin as spin
from pipeline.plains import pacific_steering as steer
from scripts.r38_windows import CENTERS, issue_hour

LOG = logging.getLogger(__name__)
RADIUS = 10


def bounds() -> list:
    return [((j - geo.NORTH) // 8, (i - geo.WEST) // 8) for j, i in CENTERS.values()]


def patches(p: np.ndarray) -> np.ndarray:
    if p.shape != (19, 4, steer.NY, steer.NX):
        raise ValueError("Expected one hourly area forecast")
    r = RADIUS
    a = np.stack([p[1:, :, y - r : y + r, x - r : x + r] for y, x in bounds()], axis=1)
    if a.shape[-2:] != (2 * r, 2 * r) or not np.isfinite(a).all():
        raise ValueError("Unsupported steering lattice")
    return a.astype("f2")


def main() -> None:
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("name")
    arg.add_argument("--device", default="mps")
    arg.add_argument("--innovation", action="store_true")
    opt = arg.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    torch.set_num_threads(2)
    work = opt.root / "work" / opt.name
    weights = work / "lifecycle.pt"
    net = life.load(weights, opt.device)
    stamps = json.loads((work / "split.json").read_text())["dev"]
    folder = opt.root / "training"
    if opt.innovation and not net.seeded:
        arg.error("A radar increment requires a seeded model")
    dest = opt.root / "phase" / (opt.name + ("Delta" if opt.innovation else ""))
    dest.mkdir(parents=True, exist_ok=True)
    config = {
        "model": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "version": life.VERSION,
        "sample": stamps,
        "centers": bounds(),
    }
    out = dest / "definition.json"
    if opt.innovation:
        config["innovation"] = True
    text = json.dumps(config, indent=2)
    if out.exists() and out.read_text() != text:
        raise ValueError("Changing launch set or weights")
    out.write_text(text)
    for j, stamp in enumerate(stamps):
        if stamp[:4] != "2025":
            raise ValueError("Development issues only")
        path = dest / f"{stamp}.npz"
        if not path.exists():
            with (
                np.load(folder / "front" / path.name) as r,
                np.load(folder / "water" / path.name) as a,
                np.load(folder / "winds" / path.name) as w,
            ):
                tick = issue_hour(stamp)
                if (
                    any(int(z["issue"]) != tick for z in (r, a, w))
                    or str(a["version"]) != air.VERSION
                    or str(r["version"]) != front.VERSION
                    or str(w["version"]) != spin.VERSION
                    or not np.array_equal(a["leads"], front.LEADS)
                    or not 0 <= float(w["age"]) <= 0.2
                ):
                    raise ValueError(f"Mismatched predictors {stamp}")
                raw = (
                    a["x"].astype("f") / 30,
                    w["wind"].astype("f") / 128,
                    life.launch(
                        r["src"],
                        life.measured(opt.root / "seeds" / f"{stamp}.npz", tick),
                    )
                    if net.seeded
                    else life.sensor(r["src"]),
                )
            inputs = [torch.from_numpy(z[None]).to(opt.device) for z in raw]
            with torch.inference_mode():
                state = net(*inputs)[0]
                p = life.exceedance(state).clamp(0, 1).cpu().numpy()
                extra = {}
                if opt.innovation:
                    empty = inputs[-1].clone()
                    empty[:, 4:] = 0
                    background = net(*inputs[:-1], empty)[0]
                    extra["no_radar"] = patches(
                        life.exceedance(background).clamp(0, 1).cpu().numpy()
                    )
            tmp = path.with_suffix(".partial.npz")
            np.savez_compressed(tmp, issue=tick, support=patches(p), **extra)
            tmp.replace(path)
        if j == 0 or (j + 1) % 20 == 0:
            LOG.info("Saved %d forecasts", j + 1)
    LOG.info("Complete %d", len(stamps))


if __name__ == "__main__":
    main()
