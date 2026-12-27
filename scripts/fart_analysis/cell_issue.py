"""Create private paired FART cell forecasts. No verification radar is read."""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import cell_data, outflow
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import tracked_blend, tracked_lock, tracked_score

LOG = logging.getLogger(__name__)
STATE = None


def load(path: Path, pin: str) -> dict:
    if digest(path) != pin:
        raise ValueError("Source changed")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z}


def init(root: Path, sig: str) -> None:
    global STATE
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    STATE = (root, sig)


def case(job: tuple) -> tuple:
    work, identity = STATE
    part, key, src, pin, metadata = job
    dest = work / "outflow" / part / key
    if not dest.exists():
        row = load(work / part / "sharpen-2574" / key, src)
        air = load(work / "columns" / part / key, pin)
        if str(air["source"]) != src or str(air["pin"]) != metadata:
            raise ValueError("Weather mismatch")
        maps, r = outflow.forecast(row, air["fields"])
        values = maps[:, row["i"], row["j"]]
        if not np.array_equal(values[0], row["public"].astype("f") / 100):
            raise ValueError("Reference changed")
        dbz = np.rint(values * 100).astype("i2")
        if not np.allclose(dbz * 0.01, values, rtol=0, atol=0.0051):
            raise ValueError("Encoding error")
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f, identity=identity, source=src, weather=pin, values=dbz, stats=r
            )
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if (
            str(z["identity"]) != identity
            or str(z["source"]) != src
            or str(z["weather"]) != pin
        ):
            raise ValueError("Stale issue")
    return part, key, digest(dest)


def run(root: Path, workers: int) -> None:
    work = root / "early"
    output = work / "outflow"
    output.mkdir(exist_ok=True)
    tasks = []
    inputs = {}
    for part in cell_data.FORECASTS:
        data, _, _ = cell_data.roster(work / part)
        air = work / "columns" / part / "receipt.json"
        rec = read(air)
        code = air.parents[1] / "method.json"
        if (
            rec["method"] != digest(code)
            or read(code)["code"] != digest(Path(cell_data.__file__))
            or set(rec["files"]) != set(data)
        ):
            raise ValueError("Incomplete weather roster")
        inputs[part] = digest(air)
        (output / part).mkdir(exist_ok=True)
        tasks.extend(
            (part, k, v, rec["files"][k], rec["method"])
            for k, v in sorted(data.items())
        )
    sig = freeze(
        output / "method.json",
        {
            "script": digest(Path(__file__)),
            "air": inputs,
            "forecasts": cell_data.FORECASTS,
            "code": {
                m.__name__: digest(Path(m.__file__))
                for m in (outflow, tracked_blend, tracked_lock, tracked_score)
            },
            "arms": outflow.METHODS,
        },
    )
    files = {s: {} for s in inputs}
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(work, sig)
    ) as pool:
        for i, (name, key, pin) in enumerate(pool.map(case, tasks, chunksize=5), 1):
            files[name][key] = pin
            if i == 1 or i % 250 == 0 or i == len(tasks):
                LOG.info(
                    "%d/%d %s %.1fs", i, len(tasks), name, time.monotonic() - start
                )
    LOG.info(
        "Forecasts %s", freeze(output / "receipt.json", {"method": sig, "files": files})
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, default=7, choices=range(1, 9))
    a = p.parse_args()
    run(a.root, a.workers)
