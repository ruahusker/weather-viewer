"""Join the additional radar only after the selected forecaster is sealed."""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_extra, cell_freeze, cell_inputs, cell_score
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read

LOG = logging.getLogger(__name__)
PIN = "8504378d7c1d0464ff1b000123cb53359e62684fa49516afdc82a5f2dd71f60b"


def inputs(work: Path, labels: dict) -> tuple:
    folder = work / "placement"
    if digest(folder / "receipt.json") != PIN:
        raise ValueError("Missing original cell forecasts")
    receipt = read(folder / "receipt.json")
    method = read(folder / "method.json")
    if (
        digest(folder / "method.json") != receipt["method"]
        or method["choice"] != cell_freeze.CHOICE
        or method["file"] != digest(Path(cell_freeze.__file__))
        or method["code"][cell_score.__name__] != digest(Path(cell_score.__file__))
    ):
        raise ValueError("Unsealed method")
    tasks = []
    for part, pin in cell_extra.EXTRA.items():
        cases = receipt["files"][part]
        src = work / part / "sharpen-2574/receipt.json"
        obs = work / part / "observed-2574/labels.json"
        if digest(src) != pin or digest(obs) != labels[part]:
            raise ValueError("Wrong radar inputs")
        index = read(obs)
        files = read(src)["files"]
        truth = index["records"]
        if (
            index["prediction"] != pin
            or set(files) != set(cases)
            or set(files) != set(truth)
        ):
            raise ValueError("Different matched support")
        tasks.extend(
            (work, part, k, v, truth[k], cases[k], receipt["method"], "placement")
            for k, v in sorted(files.items())
            if k not in receipt["omit"][part]
        )
    if len(tasks) != receipt["count"]:
        raise ValueError("Missing forecasts")
    return tasks, tuple(method["arms"])


def decision(r: dict) -> dict:
    k = cell_freeze.CHOICE
    fields = r["20"]
    checks = {
        "core_csi": r["objects"]["csi"][k]["interval"][0] > 0,
        "hits": r["counts"][k][2] > r["counts"]["public"][2],
        "core_false": r["objects"]["far"][k]["change"] <= 0,
        "fss20": fields["fss33"][k]["change"] >= 0,
        "fss35": r["35"]["fss33"][k]["change"] >= 0,
        "rain_false": fields["far"][k]["change"] <= 0,
        "clear": fields["false_per_1000"][k]["change"] <= 3,
    }
    return {
        "checks": checks,
        "outcome": "further verification" if all(checks.values()) else "hold",
    }


def run(root: Path, labels: dict, workers: int) -> None:
    work = cell_inputs.work(root, "v1")
    folder = work / "placement"
    tasks, names = inputs(work, labels)
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, r in enumerate(pool.map(cell_score.case, tasks, chunksize=5), 1):
            rows.append(r)
            if i % 500 == 0:
                LOG.info("Scored %d", i)
    a = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    if len(set(zip(a["valid"], a["site"], strict=True))) != len(rows):
        raise ValueError("Repeated radar at a valid time")
    path = folder / "scores.npz"
    if not path.exists():
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **a)
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as f:
        if any(not np.array_equal(f[k], v) for k, v in a.items()):
            raise ValueError("Score drift")
    result = cell_score.report(a, names)
    for part in labels:
        result[part] = {
            "F4-9": cell_score.stats(a, (a["part"] == part) & (a["lead"] <= 9), names)
        }
    status = decision(result["later"]["F4-9"])
    LOG.info("Decision %s", status)
    LOG.info(
        "Scores %s",
        freeze(
            folder / "report.json",
            {
                "forecasts": PIN,
                "labels": labels,
                "score_file": digest(path),
                "code": digest(Path(__file__)),
                "results": result,
                "decision": status,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=7)
    for k in cell_extra.EXTRA:
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    run(a.root, {k: getattr(a, k) for k in cell_extra.EXTRA}, a.workers)
