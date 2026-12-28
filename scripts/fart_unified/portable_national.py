"""Recheck the 10Z national example with the correct two sensor histories.

The earlier continental run had the right generator inputs, but gave radar
to a separate ranking expert that only saw those inputs up through F12 in
development. Keep that entire study intact. Compare the corrected path to its
unchanged published input and generator, preserving identical serialisation.
"""

from __future__ import annotations

import argparse
import logging
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_amount as amount
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import portable_model as model

LOG = logging.getLogger(__name__)
EARLIER = "a1b3e1e1786f050922938fe13abaa72855c54e9db98f95b00b2f992a3b46bb51"
PRIOR = "c5488c5a3c38864e3bf5b568824014abc7cfc03cf891f39dd07b9a82b2aeb700"


def stage(state: run.Replay, h: int, ref: dict, history: tuple) -> tuple:
    fine, z = state.inputs(h)
    if h < 12:
        return None, None, {}
    start = time.perf_counter()
    b = state.original(h)
    mask = state.data.area
    new = b
    cost = {}
    if h > 15:
        x = state.data.features(h, state.radar)
        a = time.perf_counter()
        p, q, raw = state.model.predict(x, mask, h)
        net = time.perf_counter()
        fixed, _ = run.draw.pair(
            state.sharp, ci.ISSUE, h, fine, z, raw["full"], x, b, mask, False
        )
        at = time.perf_counter()
        _, _, target = run.cr.refine(b, fixed, mask, h, p, q)
        end = time.perf_counter()
        new = amount.revise(history, b, target, mask, h)
        cost = {
            "features": a - start,
            "network": net - a,
            "draw": at - net,
            "placement": end - at,
            "adjust": time.perf_counter() - end,
        }
        if (
            run.fingerprint(run.draw.serialized(fixed, b, mask, h))
            != ref["fixed"]["sha"]
        ):
            raise ValueError("Full-radar generator changed")
    if run.fingerprint(b) != ref["original"]["sha"]:
        raise ValueError("Different original map")
    new = run.draw.serialized(new, b, mask, h)
    if h <= 15 and not np.array_equal(new, b):
        raise ValueError("Early map changed")
    return b, new, cost


def save(path: Path, sig: str, h: int, x: np.ndarray) -> str:
    packed = run.grids.pack("reflectivity", x[ci.EDGE])
    if not path.exists():
        with path.with_suffix(".part").open("wb") as stream:
            np.savez_compressed(stream, method=sig, lead=h, constant=packed)
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["method"]) != sig
            or int(z["lead"]) != h
            or not np.array_equal(packed, z["constant"])
        ):
            raise ValueError("Changed example")
    return digest(path)


@torch.inference_mode()
def main(root: Path, issued: Path) -> str:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder, _, rows = report.load(root, PRIOR)
    report.check_rows(rows)
    source = folder.parent / "survival-constant"
    older = archive.read(source / "audit.json", EARLIER)
    prev = archive.read(source / "method.json", older["method"])
    if prev["audit"] != PRIOR or prev["source"] != digest(Path(amount.__file__)):
        raise ValueError("Invalid timing study")
    checks = amount.registration(root, prev["stability"])
    if checks != prev["evidence"]:
        raise ValueError("Different archived evidence")
    expected = archive.read(folder.parent / "issued.json")
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Missing original data")
    dest = folder.parent / "matched-v3"
    dest.mkdir(exist_ok=True)
    sig = freeze(
        dest / "method.json",
        {
            "code": digest(Path(__file__)),
            "sensors": model.design(),
            "study": EARLIER,
            "forecasts": PRIOR,
        },
    )
    start = time.perf_counter()
    state = run.Replay(root, issued)
    model.match_sensors(state.model)
    history = []
    prior = None
    results = {}
    for h in range(run.START, 61):
        now = time.perf_counter()
        cpu = time.process_time()
        b, x, cost = stage(state, h, rows[h].get("maps", {}), tuple(history))
        if b is None:
            continue
        cost.update(replay=time.perf_counter() - now, cpu=time.process_time() - cpu)
        m = run.metrics(x, b, prior if prior is not None else x, state.data.area)
        maps = {
            "original": rows[h]["maps"]["original"],
            "new": m,
            "old": older["hours"][str(h)]["maps"]["constant"],
        }
        if h <= 15 and maps["new"] != maps["original"]:
            raise ValueError("Inconsistent handoff")
        row = {"time": cost, "maps": maps}
        if h in run.EXAMPLE:
            row["example"] = save(dest / f"{h:02d}.npz", sig, h, x)
        results[h] = row
        history = [*history[-1:], b]
        prior = x
        LOG.info(
            "F%02d %d changed moderate cells, %.2fs", h, m["changed20"], cost["replay"]
        )
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Parent changed during the comparison")
    return freeze(
        dest / "audit.json",
        {
            "method": sig,
            "hours": results,
            "late": {
                k: report.totals(results, amount.LATE, k)
                for k in ("original", "old", "new")
            },
            "wall": time.perf_counter() - start,
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    a = p.parse_args()
    LOG.info("National sensor check %s", main(a.root, a.issued))
