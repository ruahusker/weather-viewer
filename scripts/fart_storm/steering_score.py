"""Test texture displacement on common observations and anchored starting frames."""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import (
    archive,
    cases,
    clock_replay,
    motion_check,
    placement_run,
    steering,
)
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
TRACK = ("continued", "followed", "died", "false_ahead", "cleared", "lingered")


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "steering_score"


def follow(
    y: np.ndarray,
    x: np.ndarray,
    ok: np.ndarray,
    movement: np.ndarray,
    transform: np.ndarray,
) -> np.ndarray:
    """Translate *initial hits* using measured motion for scoring only.

    x includes one identical initial frame for every variant. Cross the patch
    boundary or an unmeasured cell and the downstream comparison is undefined.
    """
    out = np.zeros((len(x), len(TRACK)), "i4")
    if (
        min(movement[:2]) < 121
        or not np.isfinite(movement).all()
        or movement[6] < 0.3
        or movement[7]
        or movement[4] < 9
    ):
        return out
    if np.any(x[:, 0] != x[0, 0]):
        raise ValueError("Unmatched initial forecast")
    dx, dy = np.rint(transform @ movement[2:4]).astype(int)
    hit = ok & y[0] & x[0, 0]
    r, c = np.nonzero(hit)
    r += dy
    c += dx
    inside = (r >= 0) & (c >= 0) & (r < y.shape[1]) & (c < y.shape[2])
    r, c = r[inside], c[inside]
    moving = np.zeros_like(ok)
    moving[r, c] = True
    for j, a in enumerate((moving & ok & y[1], moving & ok & ~y[1], hit & ~y[1])):
        out[:, 2 * j] = a.sum()
        out[:, 2 * j + 1] = (a & x[:, 1]).sum((1, 2))
    return out


def analyze(data: dict, fields: np.ndarray, clip: np.ndarray) -> dict:
    stash = defaultdict(list)
    for i, y in enumerate(data["y"]):
        matrix = d.projection(tuple(map(int, data["at"][i])))
        base = data["base"][i]
        x = np.broadcast_to(base, (len(steering.ARMS), *base.shape)).copy()
        x[1:, 1:] = fields[:, i]
        for k in (1, 2):
            if not np.isfinite(y[k]).any():
                continue
            h = int(data["lead"][i]) + k
            stash["lead"].append(h)
            stash["row"].append(i)
            stash["k"].append(k)
            stash["site"].append(data["site"][i])
            stash["clip"].append(clip[i, k - 1])
            scores = np.array(
                [
                    [
                        d.counts(y[k] >= cut, m[k] >= cut, np.isfinite(y[k]))
                        for cut in d.CUTS
                    ]
                    for m in x
                ]
            )
            stash["scores"].append(scores)
            stash["changes"].append(
                np.sum(
                    ((x[:, k] >= 20) != (base[k] >= 20)) & np.isfinite(y[k]),
                    axis=(1, 2),
                )
            )
            ok = np.isfinite(y[k - 1]) & np.isfinite(y[k])
            a, b = y[k - 1] >= 20, y[k] >= 20
            r = motion_check.motion(a, b, ok, matrix)
            moves = [
                motion_check.motion(m[k - 1] >= 20, m[k] >= 20, ok, matrix) for m in x
            ]
            stash["moves"].append(np.stack([r, *moves]))
            stash["events"].append(
                np.stack(
                    [
                        motion_check.transition(a, b, m[k - 1] >= 20, m[k] >= 20, ok)
                        for m in x
                    ]
                )
            )
            if k == 1:
                matches = follow(y[:2] >= 20, x[:, :2] >= 20, ok, r, matrix)
            else:
                matches = np.zeros((len(x), len(TRACK)), "i4")
            stash["downstream"].append(matches)
    return {k: np.stack(v) for k, v in stash.items()}


def process(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method, rec = job
    dest = folder(root) / f"{t}.npz"
    if not dest.exists():
        f = steering.folder(root) / dest.name
        if digest(f) != rec["files"][str(t)]:
            raise ValueError("Unmatched texture")
        with np.load(f, allow_pickle=False) as z:
            archive.aligned(z, info, t, rec["method"])
            out = analyze(
                placement_run.read(info, files, arm, t), z["fields"], z["clip"]
            )
        part = dest.with_suffix(".part")
        with part.open("xb") as stream:
            np.savez_compressed(stream, issue=t, method=method, **out)
        part.replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if int(z["issue"]) != t or str(z["method"]) != method:
            raise ValueError("Unmatched result")
    return str(t), digest(dest)


def run(root: Path, pin: str, workers: int) -> None:
    info, files, arm = placement_run.inputs(root)
    rec = archive.read(steering.folder(root) / "receipt.json", pin)
    source = archive.read(steering.folder(root) / "method.json", rec["method"])
    if (
        source["control"] != clock_replay.CONTROL
        or source["code"] != digest(Path(steering.__file__))
        or source["plan"] != clock_replay.PLAN
        or tuple(source["arms"]) != steering.ARMS
        or set(rec["files"]) != set(map(str, cases.launches(info)))
    ):
        raise ValueError("Unregistered forecasts")
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "input": pin,
            "labels": placement_run.LABELS,
            "arms": steering.ARMS,
            "lags": [1, 2],
            "track": TRACK,
            "code": digest(Path(__file__)),
            "modules": {
                q.__name__: digest(Path(q.__file__))
                for q in (motion_check, placement_run, d)
            },
        },
    )
    jobs = [(root, t, info, files, arm, method, rec) for t in cases.launches(info)]
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for i, (t, sha) in enumerate(pool.map(process, jobs), 1):
            LOG.info("Velocity %d/24 t=%s", i, t)
            results[t] = sha
    LOG.info(
        "Velocity complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": results}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--steering", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    run(args.root, args.steering, args.workers)
