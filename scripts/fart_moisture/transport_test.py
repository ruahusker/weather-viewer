"""Assess layer steering independently from the generator using 2025 radar.

Only a diagnostic. Transport the first *observation* over one hour to assess
the predicted wind. It is not an issued forecast, a model input, or a test
of predicting late echoes. Use the identical destination cells and require
observations at every source for every steering alternative.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import episode_pairs, storm_motion
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
LEVELS = np.asarray([5.0, 20.0, 35.0], "f")
TALLY = ("cells", "cross", "scale", "obs", "advected", "absolute_error")


def choices(wind: storm_motion.Wind) -> dict[str, np.ndarray]:
    ref = wind.original()
    out = {"hold": np.zeros_like(ref), "legacy": ref}
    for k in storm_motion.LAYERS:
        field = wind.layer(k)
        for pct in (55, 75, 90, 100, 115):
            out[k + "-" + str(pct)] = storm_motion.capped(field * (0.01 * pct))
    return out


def smooth(a: np.ndarray) -> np.ndarray:
    valid = np.isfinite(a)
    active = (a[..., None] >= LEVELS) & valid[..., None]
    return cv2.blur(
        np.concatenate([active, valid[..., None]], axis=-1).astype("f"),
        (5, 5),
        borderType=cv2.BORDER_CONSTANT,
    )


def diagnostic(flow: dict[str, np.ndarray], ref: np.ndarray) -> np.ndarray:
    previous = smooth(ref[0])
    now = smooth(ref[1])
    valid = now[..., -1] > 0.999
    simulated = []
    for motion in flow.values():
        adv = storm_motion.sample(previous, motion)
        valid &= adv[..., -1] > 0.999
        simulated.append(adv)
    truth = now[valid, :3]
    records = []
    for adv in simulated:
        f = adv[valid, :3]
        records.append(
            np.stack(
                (
                    np.full(3, len(f)),
                    2 * (f * truth).sum(0, dtype=float),
                    (f * f + truth * truth).sum(0, dtype=float),
                    truth.sum(0, dtype=float),
                    f.sum(0, dtype=float),
                    np.abs(f - truth).sum(0, dtype=float),
                ),
                axis=-1,
            )
        )
    return np.stack(records)


def run(root: Path, dest: Path, limit: int = 0, step: int = 1) -> None:
    if dest.exists():
        raise FileExistsError(str(dest))
    t = time.monotonic()
    scores = []
    for n, (rows, obs) in enumerate(episode_pairs.development(root, limit, step)):
        current = rows[1]
        flow = choices(storm_motion.Wind.from_patch(current))
        if n == 0:
            names = tuple(flow)
        elif tuple(flow) != names:
            raise ValueError("Order changed")
        scores.append(
            {
                "site": current["name"],
                "valid": current["valid"],
                "lead": current["lead"],
                "stats": diagnostic(flow, obs),
            }
        )
        if n == 0 or (n + 1) % 250 == 0:
            LOG.info(
                "%s diagnostic comparisons after %.1fs", n + 1, time.monotonic() - t
            )
    meta = {
        "code": sha(Path(__file__)),
        "wind": sha(Path(storm_motion.__file__)),
        "forecast": episode_pairs.FORECAST,
        "observed": episode_pairs.OBSERVED,
        "limit": limit,
        "step": step,
    }
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(
            f,
            info=json.dumps(meta),
            levels=LEVELS,
            methods=names,
            columns=TALLY,
            **{k: np.stack([s[k] for s in scores]) for k in scores[0]},
        )
    dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("path", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.path, args.limit, args.step)
