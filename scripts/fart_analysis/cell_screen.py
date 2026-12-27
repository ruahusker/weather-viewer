"""Screen probability-guided intensity corrections using only 2025 out-of-fold forecasts."""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_policy as policy
from scripts.fart_analysis import cell_score
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics, tracked_score

LOG = logging.getLogger(__name__)


def case(job: tuple) -> dict:
    inputs, prob, methods = job
    a, y, previous, _ = cell_score.unpack(inputs)
    dbz = policy.predict(a, prob, methods)
    x = tracked_score.image(a, dbz.astype("f") / 100)
    if not np.array_equal(previous[:3], x[:3]):
        raise ValueError("Control forecasts changed")
    mask = np.isfinite(y)
    if mask.any():
        match = metrics.Match(y, x[0])
        scores = np.stack([match.score(m) for m in x])
    else:
        scores = np.zeros((len(x), len(metrics.LEVELS), len(metrics.TOTALS)))
    return {
        "key": inputs[2],
        "part": inputs[1],
        "valid": int(a["issue"]) + int(a["lead"]),
        "lead": int(a["lead"]),
        "scores": scores,
        "cores": cell_score.cells.evaluate(y, x),
    }


def evaluate(root: Path, methods: dict, folder: str, workers: int) -> None:
    cv2.setNumThreads(1)
    dest = root / "patches" / folder
    dest.mkdir(exist_ok=True)
    names = policy.CONTROLS + tuple(methods)
    a, p = policy.validation(root)
    jobs = cell_score.jobs(root / "early", parts=("development",))
    if [j[2] for j in jobs] != a["key"].tolist():
        raise ValueError("Misaligned development forecasts")
    tasks = [(j, {g: f[i] for g, f in p.items()}, methods) for i, j in enumerate(jobs)]
    rows = []
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, r in enumerate(pool.map(case, tasks, chunksize=4), 1):
            rows.append(r)
            if i % 250 == 0:
                LOG.info("Screen %d/%d %.1fs", i, len(tasks), time.monotonic() - start)
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    path = dest / "scores.npz"
    if not path.exists():
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **data)
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if any(not np.array_equal(z[k], v) for k, v in data.items()):
            raise ValueError("Score drift")
    report = cell_score.report(data, names)
    LOG.info(
        "Screen %s",
        freeze(
            dest / "report.json",
            {
                "training": policy.FIT,
                "score_file": digest(path),
                "code": digest(Path(__file__)),
                "policy": digest(Path(policy.__file__)),
                "methods": {k: asdict(v) for k, v in methods.items()},
                "results": report,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=7)
    a = p.parse_args()
    evaluate(a.root, policy.screen(), "screen", a.workers)
