"""Three-way verification of the already scored short-range forecasts.

Export the fixed r29 and history-soft trials with radar to the existing
verification workspace. No external model data leave that workspace. Never
use a comparison to change a forecast or to choose the treatment.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_inputs, cell_metrics, cell_review, cell_score
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import metrics
from scripts.fart_moisture.following_inputs import center
from scripts.fart_scorecard import offline, summary

LOG = logging.getLogger(__name__)
VERDICT = "94dc8def7f2f042f4e007cb3b4ec904c2963b1e5d31314908e486c2e1a4bc7b0"
NAMES = ("public", "history-soft", "HRRR")
BANDS = ((4, 9), (6, 6), (10, 12), (4, 12))


def check_path(path: Path) -> None:
    if (
        path.resolve().name != "placement-v2"
        or path.resolve().parent.name != "fart-scorecard-20261227"
    ):
        raise ValueError("Require the separate scorecard folder")


def export(root: Path, path: Path) -> None:
    check_path(path)
    if path.resolve().is_relative_to(
        root.resolve().parent.parent
    ) or root.resolve().is_relative_to(path.resolve()):
        raise ValueError("Keep scorecard separate")
    source = cell_inputs.work(root, "v1")
    p = source / "placement/report.json"
    if digest(p) != VERDICT or read(p)["decision"]["outcome"] != "further verification":
        raise ValueError("Original decision required")
    tasks, names = cell_review.inputs(source, read(p)["labels"])
    if names[0] != "public" or names[3] != "history-soft":
        raise ValueError("Unexpected forecaster")
    out = path / "cases"
    out.mkdir(exist_ok=True, parents=True)
    sig = freeze(
        path / "design.json",
        {
            "code": digest(Path(__file__)),
            "forecast": cell_review.PIN,
            "review": VERDICT,
            "fields": NAMES,
            "bands": BANDS,
            "labels": "Level II reflectivity",
        },
    )
    cases = defaultdict(dict)
    seen = set()
    for job in tasks:
        a, y, x, _ = cell_score.unpack(job)
        t, h, site = int(a["issue"]), int(a["lead"]), str(a["site"])
        if (
            (site, t + h) in seen
            or tuple(a["at"]) != center(site)
            or x.shape[1:] != (128, 128)
            or not np.isfinite(x).all()
            or not np.isfinite(y).any()
            or not 4 <= h <= 12
        ):
            raise ValueError("Repeated, unobserved or misaligned case")
        seen.add((site, t + h))
        cases[t, h][site] = (tuple(a["at"]), x[[0, 3]], y)
    if len(seen) != 3215:
        raise ValueError("Incomplete additional sample")
    files = {}
    for (t, h), entries in sorted(cases.items()):
        f = out / f"{t}-{h:02d}.npz"
        coords, forecasts, observations = zip(*entries.values(), strict=True)
        z = {
            "time": t,
            "lead": h,
            "site": list(entries),
            "centers": np.asarray(coords),
            "forecasts": np.stack(forecasts),
            "radar": np.stack(observations),
            "method": sig,
        }
        if not f.exists():
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(stream, **z)
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as saved:
            if any(
                not np.array_equal(saved[k], v, equal_nan=k == "radar")
                for k, v in z.items()
            ):
                raise ValueError("Different forecasts on disk")
        files[f.name] = digest(f)
    LOG.info(
        "Exported %d times %s",
        len(files),
        freeze(
            path / "manifest.json", {"files": files, "design": sig, "sample": len(seen)}
        ),
    )


def shared(
    centers: np.ndarray,
    observations: np.ndarray,
    forecasts: np.ndarray,
    field: np.ndarray,
) -> dict:
    """Reference-dependent recovery counts must use public FART for all three."""
    scores = []
    objects = []
    support = []
    for pos, radar, pair in zip(centers, observations, forecasts, strict=True):
        i, j, valid, distance = offline.locations(*pos)
        x = field[i, j]
        good = np.isfinite(radar)
        if (
            not good.any()
            or not (valid[good] & np.isfinite(x[good])).all()
            or not np.isfinite(pair).all()
        ):
            raise ValueError("Incomplete common mask")
        maps = np.where(good[None], np.concatenate((pair, x[None])), -32.0)
        match = metrics.Match(radar, maps[0])
        scores.append(np.stack([match.score(z) for z in maps]))
        objects.append(cell_metrics.evaluate(radar, maps))
        support.append((good.sum(), match.n, distance[good].sum()))
    return {
        "scores": np.stack(scores),
        "objects": np.stack(objects),
        "support": np.asarray(support),
    }


def check_case(job: tuple) -> tuple:
    path, name, checksum, sig, proof = job
    cv2.setNumThreads(1)
    src = path / "cases" / name
    if digest(src) != checksum:
        raise ValueError("Forecast changed")
    f = path / "results" / name
    with np.load(src, allow_pickle=False) as x:
        t, h = int(x["time"]), int(x["lead"])
        if str(x["method"]) != proof or name != f"{t}-{h:02d}.npz" or not 4 <= h <= 12:
            raise ValueError("Uncertified time")
        if not f.exists():
            init = offline.stamp(t)
            raw, meta = offline.download(init, h)
            field, grid = offline.decode(raw, init, h)
            meta["grid"] = grid
            results = shared(x["centers"], x["radar"], x["forecasts"], field)
            with f.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(
                    stream,
                    info=json.dumps(meta, sort_keys=True),
                    identity=sig,
                    source=checksum,
                    time=t,
                    lead=h,
                    site=x["site"],
                    **results,
                )
            f.with_suffix(".part").replace(f)
        with np.load(f, allow_pickle=False) as z:
            if (
                str(z["identity"]) != sig
                or str(z["source"]) != checksum
                or int(z["time"]) != t
                or int(z["lead"]) != h
                or not np.array_equal(z["site"], x["site"])
            ):
                raise ValueError("Unverified result")
    return name, digest(f)


def compare(path: Path, pin: str, workers: int) -> None:
    check_path(path)
    src = path / "manifest.json"
    rec = read(src)
    if (
        digest(src) != pin
        or digest(path / "design.json") != rec["design"]
        or rec["sample"] != 3215
        or read(path / "design.json")["code"] != digest(Path(__file__))
    ):
        raise ValueError("Use only frozen comparison samples")
    version = freeze(
        path / "score-method.json",
        {
            "source": pin,
            "exam": digest(Path(offline.__file__)),
            "scores": digest(Path(metrics.__file__)),
            "cells": digest(Path(cell_metrics.__file__)),
            "aggregate": digest(Path(summary.__file__)),
        },
    )
    (path / "results").mkdir(exist_ok=True)
    jobs = [
        (path, k, v, version, rec["design"]) for k, v in sorted(rec["files"].items())
    ]
    start = time.monotonic()
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (name, checksum) in enumerate(pool.map(check_case, jobs), 1):
            files[name] = checksum
            if i % 150 == 0:
                LOG.info("Scored %d/%d %.1fs", i, len(jobs), time.monotonic() - start)
    seal = freeze(path / "receipt.json", {"files": files, "method": version})
    rows = []
    matched = set()
    grids = set()
    for name, checksum in sorted(files.items()):
        file = path / "results" / name
        if digest(file) != checksum:
            raise ValueError("Changed score")
        with np.load(file, allow_pickle=False) as z:
            grid = json.loads(str(z["info"]))["grid"]
            grids.add(grid)
            n = len(z["site"])
            h = int(z["lead"])
            v = int(z["time"]) + h
            a = {k: z[k] for k in ("site", "support", "scores", "objects")}
            if not np.all(
                a["scores"][..., 0] == a["support"][:, 1, None, None]
            ) or np.any(a["support"][:, 1] != a["support"][:, 0]):
                raise ValueError("Reproduction lost radar coverage")
            for s in a["site"]:
                if (s, v) in matched:
                    raise ValueError("Duplicate measurement")
                matched.add((s, v))
            rows.append(dict(**a, valid=np.full(n, v), lead=np.full(n, h)))
    if len(matched) != 3215 or len(grids) != 1:
        raise ValueError("Incomplete matched cases")
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    groups = {}
    for x, y in ((0, 1), (0, 2), (1, 2)):
        pair = {
            k: (v[:, [x, y]] if k in ("objects", "scores") else v)
            for k, v in data.items()
        }
        groups[NAMES[y] + " minus " + NAMES[x]] = {
            f"F{i:02d}-{j:02d}": summary.group(pair, i, j) for i, j in BANDS
        }
    LOG.info(
        "Completed %s",
        freeze(
            path / "results.json",
            {
                "measurement": "NEXRAD Level II composite",
                "forecasts": NAMES,
                "decision": VERDICT,
                "receipt": seal,
                "measure": version,
                "inputs": pin,
                "resampling": "8000 paired weather-week draws",
                "cases": len(matched),
                "times": len(files),
                "grids": sorted(grids),
                "groups": groups,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    entry = p.add_mutually_exclusive_group(required=True)
    entry.add_argument("--export", type=Path)
    entry.add_argument("--compare")
    p.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    a = p.parse_args()
    if a.export:
        export(a.export, a.path)
    else:
        compare(a.path, a.compare, a.workers)
