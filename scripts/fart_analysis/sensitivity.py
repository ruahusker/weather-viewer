"""Apply comparable development choices to the older 2025 two-hour archive."""

from __future__ import annotations

import argparse
import importlib
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis import screen
from scripts.fart_analysis import transfer_score as old
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)


def init(root: Path, method: str) -> None:
    old.init(root)
    module = importlib.import_module("scripts.fart_analysis." + method)
    if module.weather is not old.growth.weather:
        raise ValueError("Need original growth evidence")
    old.STATE = (*old.STATE[:-1], module.candidates())


def run(root: Path, n: int, method: str) -> None:
    if not method.isidentifier() or method == "results":
        raise ValueError("Method")
    module = importlib.import_module("scripts.fart_analysis." + method)
    folder = root / "repeat"
    out = folder / ("trial-" + method)
    out.mkdir(exist_ok=True)
    keys = sorted(data.read(folder / "receipt.json")["files"])
    sig = freeze(
        out / "procedure.json",
        {
            "script": digest(Path(__file__)),
            "archive_score": digest(Path(old.__file__)),
            "code": screen.code(module),
            "forecast": digest(folder / "receipt.json"),
            "measurement": old.episode_pairs.OBSERVED,
            "choices": {k: asdict(r) for k, r in module.candidates().items()},
        },
    )
    begin = time.monotonic()
    groups = []
    with ProcessPoolExecutor(
        max_workers=n, initializer=init, initargs=(root, method)
    ) as pool:
        for i, group in enumerate(pool.map(old.part, keys), 1):
            if group:
                groups.append(group)
            if i == 1 or i % 180 == 0 or i == len(keys):
                LOG.info(
                    "%s %d/%d %.1fs", method, i, len(keys), time.monotonic() - begin
                )
    result = {}
    for k, r in module.candidates().items():
        values = screen.combine([g[k] for g in groups])
        if len(values["pair_start"]) != 6576:
            raise ValueError("Missing verification pairs")
        name = out / f"{k}.npz"
        if not name.exists():
            with name.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, **values)
            name.with_suffix(".part").replace(name)
        with np.load(name, allow_pickle=False) as z:
            if any(not np.array_equal(z[key], val) for key, val in values.items()):
                raise ValueError("Changed score")
        card = old.card(values)
        result[k] = {"card": card, "rule": asdict(r), "file": digest(name)}
        LOG.info(
            "%s %.5f %s",
            k,
            card["late"]["thresholds"]["20"]["fss33"]["change"],
            card["summary"]["failed"],
        )
    LOG.info(
        "Sensitivity %s",
        freeze(out / "report.json", {"method": sig, "results": result}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=5, choices=range(1, 9))
    p.add_argument("--method", required=True)
    a = p.parse_args()
    run(a.root, a.workers, a.method)
