"""Apply an independent forecast of coastal echo development to 2025 windows."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import pacific_imagery as geo
from pipeline.plains import pacific_lifecycle as life
from pipeline.plains import pacific_transport as tr
from scripts.r38_lifecycle_predict import RADIUS, bounds
from scripts.r38_windows import CENTERS, issue_hour

LOG = logging.getLogger(__name__)


def coordinates() -> list[tuple]:
    r, c = np.indices((128, 128), dtype="f")
    points = []
    for (j, i), (y, x) in zip(CENTERS.values(), bounds(), strict=True):
        yy = (j - 64 + r - geo.NORTH - 3.5) / 8 - (y - RADIUS)
        xx = (i - 64 + c - geo.WEST - 3.5) / 8 - (x - RADIUS)
        if min(xx.min(), yy.min()) < 0 or max(xx.max(), yy.max()) > 2 * RADIUS - 1:
            raise ValueError("Missing area forecast halo")
        points.append((xx, yy))
    return points


def pool(
    p: np.ndarray,
    prior: np.ndarray,
    weight: float,
    no_radar: np.ndarray | None = None,
    *,
    core_only: bool = False,
) -> np.ndarray:
    x = coordinates()
    if p.shape != (18, len(x), 4, 128, 128) or prior.shape != (
        18,
        len(x),
        4,
        2 * RADIUS,
        2 * RADIUS,
    ):
        raise ValueError("Invalid forecast windows")
    if no_radar is not None and prior.shape != no_radar.shape:
        raise ValueError("Incompatible radar comparison")

    def interpolate(values: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                tr.sample(f.astype("f"), *coords)
                for f, coords in zip(values, x, strict=True)
            ]
        )

    out = np.empty_like(p, dtype="f2")
    for h in range(18):
        a = interpolate(prior[h])
        background = None if no_radar is None else interpolate(no_radar[h])
        out[h] = life.temper(
            p[h].astype("f"), a, h + 1, weight, no_radar=background, core_only=core_only
        )
    return out


def main() -> None:
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("root", type=Path)
    arg.add_argument("network")
    arg.add_argument("phase")
    arg.add_argument("dest")
    arg.add_argument("--weight", type=float, default=0.55)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--core-only", action="store_true")
    mode.add_argument("--absolute", action="store_true")
    arg.add_argument(
        "--tracer",
        help="Use verified phase evidence from another identical circulation",
    )
    opt = arg.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    d = opt.root / "probability"
    loc = d / opt.dest
    base = d / opt.network
    data = opt.root / "phase" / opt.phase
    meta = json.loads((base / "models.json").read_text())
    cfg = json.loads((data / "definition.json").read_text())
    if (
        not meta.get("distribution")
        or cfg["version"] != life.VERSION
        or cfg["centers"] != [list(c) for c in bounds()]
    ):
        raise ValueError("Mismatched life cycle forecast")
    loc.mkdir(exist_ok=True)
    info = {
        "lifecycle": cfg["model"],
        "life_gain": opt.weight,
        "source": opt.network,
        **meta,
    }
    save = loc / "models.json"
    if cfg.get("innovation") and not opt.absolute:
        info["innovation"] = True
    if opt.core_only:
        if not info.get("innovation"):
            raise ValueError("Expected paired radar increments")
        info["core_only"] = True
    if opt.tracer:
        tracer = d / opt.tracer
        check = json.loads((tracer / "models.json").read_text())
        if not check.get("renewal") or any(
            check.get(k) != meta.get(k)
            for k in (
                "hashes",
                "decoder",
                "wave",
                "gradient",
                "balanced",
                "rain_motion",
            )
        ):
            raise ValueError("Incompatible circulation or echo decoder")
        info.update(renewal=check["renewal"], tracer=opt.tracer)
    if save.exists() and json.loads(save.read_text()) != info:
        raise ValueError("Existing variant")
    save.write_text(json.dumps(info, indent=2))
    for i, stamp in enumerate(cfg["sample"]):
        if stamp[:4] != "2025":
            raise ValueError("Development only")
        path = loc / f"{stamp}.npz"
        if path.exists():
            continue
        with np.load(base / path.name) as control, np.load(data / path.name) as prof:
            if int(control["issue"]) != issue_hour(stamp) or int(
                prof["issue"]
            ) != issue_hour(stamp):
                raise ValueError("Misaligned area forecast")
            raw = dict(control)
            background = prof["no_radar"] if info.get("innovation") else None
            raw["prob"] = pool(
                raw["prob"],
                prof["support"],
                opt.weight,
                background,
                core_only=opt.core_only,
            )
            if opt.tracer:
                with np.load(tracer / path.name) as other:
                    if int(other["issue"]) != issue_hour(stamp) or not np.array_equal(
                        raw["start"], other["start"]
                    ):
                        raise ValueError("Different launch observations for tracer")
                    raw["evidence"] = other["evidence"]
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **raw)
        tmp.replace(path)
        if i == 0 or (i + 1) % 20 == 0:
            LOG.info("Processed %s", i + 1)
    LOG.info("Complete %s", len(cfg["sample"]))


if __name__ == "__main__":
    main()
