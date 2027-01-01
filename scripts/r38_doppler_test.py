"""Isolate the effect of actual Doppler winds on F01-03 displacement.

Use only interior radar pixels with valid source data along *both* paths.
Compare persistence, reflectivity tracking and an added Doppler increment
without growth or intensity changes. This checks motion, not a rain product.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_bands as bands
from pipeline.plains import pacific_cloud as cloud
from pipeline.plains import pacific_doppler as dop
from pipeline.plains import pacific_transport as tr
from scripts.r38_examples import geometry, initial
from scripts.r38_marine_archive import restore
from scripts.r38_verify import EVENTS, FIELDS, summary, verify
from scripts.r38_windows import CENTERS, Radar, issue_hour

LOG = logging.getLogger(__name__)


def forecasts(
    scene: bands.Scene, volumes: list[dop.Volume], *, remaining: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Each arm maps the same initial reflectivity exactly once."""
    target = geometry()[1]
    motion = scene.velocity[:4, 3]
    increment, confidence = dop.analyze(volumes, scene.state[0])
    if remaining:
        # The two tracking updates have already displaced the model winds.
        # Apply only to the unresolved forecast contribution at each point.
        increment = dop.untracked(increment, scene.reliability, scene.trust)
    modes = [np.zeros_like(motion), motion, dop.corrected(motion, increment)]
    out = []
    for v in modes:
        offsets = np.zeros_like(v)
        for t in range(1, 4):
            offsets[t] = tr.trace(offsets[t - 1], (v[t - 1] + v[t]) * 0.5)
        paths = tr.coherent_paths(offsets, v, radar=True)
        hour = []
        for t in range(1, 4):
            disp = paths[t] - scene.radar_age * v[0]
            z, w = tr.sample(scene.radar[:2], *target.coords(disp), edge=False)
            hour.append(
                np.where(w >= 0.99, z * 20, -128).reshape(len(CENTERS), 128, 128)
            )
        out.append(np.stack(hour))
    influence = tr.sample(confidence, target.x, target.y)
    return np.stack(out), influence.reshape(len(CENTERS), 32, 32)


def match(
    root: Path, stamp: str, net: cloud.CloudEvolution, *, remaining: bool = False
) -> tuple:
    issue = issue_hour(stamp)
    sources = sorted((root / "doppler" / stamp).glob("???.npz"))
    data = [dop.Volume.read(f, issue) for f in sources]
    with (
        np.load(root / "atmos" / f"{stamp}.npz") as orig,
        np.load(root / "marine" / f"{stamp}.npz") as marine,
        np.load(root / "archive/goes" / f"{stamp}.npz") as sat,
    ):
        scene = bands.Scene(
            issue, restore(orig, marine), sat, initial(root, stamp), net
        )
    y, confidence = forecasts(scene, data, remaining=remaining)
    with np.load(root / "truth" / f"{stamp}.npz") as f:
        z = f["dbz"][:4].copy()
        if not np.array_equal(f["times"][0], initial(root, stamp).seconds[1]):
            raise ValueError("Launch radar mismatch")
        ok = (y > -100).all(0)
        z[1:][~ok] = -128
        for i, site in enumerate(CENTERS):
            if site not in {f.stem for f in sources}:
                z[:, i] = -128
        obs = Radar(z, f["ceiling"][:4], f["distance"], f["times"][:4])
    return verify(obs, y), float((confidence > 0.2).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name")
    p.add_argument("--remaining", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    root = opt.root
    net = cloud.load(root / "work/cloud.pt")
    rows = []
    entries = []
    t = time.monotonic()
    for d in sorted((root / "doppler").glob("2025??????")):
        stamp = d.name
        if not all(
            (root / k / f"{stamp}.npz").exists()
            for k in ("truth", "archive/goes", "marine")
        ):
            continue
        score, weight = match(root, stamp, net, remaining=opt.remaining)
        if not score[..., 0].any():
            continue
        entries.append(score)
        rows.append(stamp)
        if len(rows) == 1 or len(rows) % 10 == 0:
            LOG.info(
                "%s %d influence %.4f %.1fs",
                stamp,
                len(rows),
                weight,
                time.monotonic() - t,
            )
    result = np.stack(entries)
    folder = root / "scores" / opt.name / "2025"
    folder.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        folder / "scores.npz", stamps=rows, scores=result, fields=FIELDS, events=EVENTS
    )
    info = {"n": len(rows), "total": summary(result.sum((1, 2)), 2000)}
    for h in range(3):
        info[str(h + 1)] = summary(result[:, h].sum(1), 500)
    report = {
        "arms": ["persistence", "tracking", "doppler"],
        "all": info,
        "remaining": opt.remaining,
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    LOG.info(
        "%d cases FSS20 %s to %s",
        len(rows),
        info["total"]["20"]["fss33"][1],
        info["total"]["20"]["fss33"][2],
    )


if __name__ == "__main__":
    main()
