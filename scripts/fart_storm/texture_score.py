"""Repeat fixed-coverage and timing diagnostics for the independent draws."""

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
    textures,
    upstream,
)
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "texture_score"


def score(data: dict, draws: np.ndarray, t: int) -> dict:
    result = defaultdict(list)
    rng = np.random.default_rng(13060 + t)
    forecasts = draws[:, 0]
    votes = forecasts.sum(0)
    for i, y in enumerate(data["y"]):
        for k in range(3):
            ok = np.isfinite(y[k])
            if not ok.any():
                continue
            b = data["base"][i, k] >= 20
            w = y[k] >= 20
            mask = np.zeros_like(ok)
            mask[ok] = upstream.top(votes[i, k][ok], int((ok & b).sum()), rng)
            result["lead"].append(int(data["lead"][i]) + k)
            result["row"].append(i)
            result["k"].append(k)
            result["coverage"].append(d.counts(w, mask, ok))
            result["original"].append(d.counts(w, b, ok))
            result["scores"].append(
                np.array([[d.counts(w, x[i, k], ok) for x in z] for z in draws])
            )
            result["hits"].append(
                np.array(
                    [
                        np.bincount(votes[i, k][ok & m], minlength=len(draws) + 1)
                        for m in (ok, w, b, w & b)
                    ]
                )
            )
            result["overlap"].append(
                np.array([(ok & b & x[i, k]).sum() for x in forecasts])
            )
            if k:
                common = ok & np.isfinite(y[k - 1])
                result["flow"].append(
                    np.array(
                        [
                            [
                                motion_check.transition(
                                    y[k - 1] >= 20, w, x[i, k - 1], x[i, k], common
                                )
                                for x in z
                            ]
                            for z in draws
                        ]
                    )
                )
            else:
                result["flow"].append(
                    np.zeros((*draws.shape[:2], len(motion_check.FLOW)), "i4")
                )
    out = {k: np.stack(v) for k, v in result.items()}
    if not np.array_equal(
        out["original"][:, :3], out["coverage"][:, :3]
    ) or not np.array_equal(out["hits"].sum(2), out["original"][:, :4]):
        raise ValueError("Inconsistent vote totals")
    return out


def process(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method, rec = job
    target = folder(root) / f"{t}.npz"
    if not target.exists():
        path = textures.folder(root) / target.name
        if digest(path) != rec["files"][str(t)]:
            raise ValueError("Changed draws")
        with np.load(path, allow_pickle=False) as z:
            archive.aligned(z, info, t, rec["method"])
            draws = np.unpackbits(z["masks"], axis=-1).astype(bool)
        if not np.array_equal(draws[:, 0, :, 0], draws[:, 1, :, 0]):
            raise ValueError("Different starting point")
        data = placement_run.read(info, files, arm, t)
        out = score(data, draws, t)
        part = target.with_suffix(".part")
        with part.open("xb") as f:
            np.savez_compressed(f, issue=t, method=method, **out)
        part.replace(target)
    with np.load(target, allow_pickle=False) as z:
        if str(z["method"]) != method or int(z["issue"]) != t:
            raise ValueError("Unmatched draw summary")
    return str(t), digest(target)


def run(root: Path, pin: str, workers: int) -> None:
    info, files, arm = placement_run.inputs(root)
    rec = archive.read(textures.folder(root) / "receipt.json", pin)
    source = archive.read(textures.folder(root) / "method.json", rec["method"])
    if (
        source["control"] != clock_replay.CONTROL
        or source["code"] != digest(Path(textures.__file__))
        or source["plan"] != clock_replay.PLAN
        or tuple(source["speed"]) != textures.SPEEDS
        or source["steering"] != digest(Path(textures.steering.__file__))
        or set(rec["files"]) != set(map(str, cases.launches(info)))
    ):
        raise ValueError("Invalid repetition")
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "input": pin,
            "labels": placement_run.LABELS,
            "code": digest(Path(__file__)),
            "modules": {
                q.__name__: digest(Path(q.__file__))
                for q in (motion_check, placement_run, d, upstream)
            },
        },
    )
    jobs = [(root, t, info, files, arm, method, rec) for t in cases.launches(info)]
    docs = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for j, (t, sha) in enumerate(pool.map(process, jobs), 1):
            docs[t] = sha
            LOG.info("Repetition %d/24 issue=%s", j, t)
    LOG.info(
        "Repeated scores %s",
        freeze(dest / "receipt.json", {"method": method, "files": docs}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--textures", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    run(args.root, args.textures, args.workers)
