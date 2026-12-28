"""Rehearse the constant survival adjustment on the signed 10Z forecast.

No post-issue observations. Inputs and controls match the earlier private
national trial. Measure category and boundary behavior before serialization.
"""

from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import continental_draw as draw
from scripts.fart_unified import continental_inputs as ci
from scripts.fart_unified import continental_rank as cr
from scripts.fart_unified import continental_report as report
from scripts.fart_unified import continental_run as run
from scripts.fart_unified import motion_amount as amount

LOG = logging.getLogger(__name__)
CALENDARS = ("extra", "fit", "triplets", "separated")
FORECASTS = {
    "extra": "cd61e4c91dc0a01a7912db3075ec93fad385708ee5a88ae00e449fbbc013eceb",
    "fit": "4f5a15f5c33e30bac9a4c553ce13c432c89b8ea439abdaf95cbf605b4095ce26",
    "triplets": "b42b696e2fa5aa3a3f7a2dbc33af06520f98c66200980201f68173e38eaa43a9",
}
LATE = tuple(range(36, 61))


def revise(
    old: tuple, b: np.ndarray, m: np.ndarray, valid: np.ndarray, h: int
) -> np.ndarray:
    """Half of a change within the recently wet footprint, using the original history."""
    if (
        not 12 <= h <= 60
        or b.shape != m.shape
        or valid.shape != m.shape
        or valid.dtype != bool
    ):
        raise ValueError("Different gridded inputs")
    if h < amount.revival.START:
        return m.copy()
    if len(old) != 2 or any(
        x.shape != m.shape or not np.isfinite(x).all() for x in (*old, b, m)
    ):
        raise ValueError("Need exactly two original histories")
    code = np.where(valid, 2 * (old[0] >= 20) + (old[1] >= 20), -1).astype("i1")
    change = amount.choose(code, b, m)
    result = m.copy()
    result[change] = amount.adjust(
        b[change], m[change], np.full(int(change.sum()), 0.5, "f")
    )
    if not np.array_equal(m >= 5, result >= 5) or not np.array_equal(
        result[m >= 35], m[m >= 35]
    ):
        raise ValueError("Visibility or core changed")
    return result


def stage(state: run.Replay, h: int, row: dict, old: tuple) -> tuple:
    fine, z = state.inputs(h)
    if h < 12:
        return None, None, {}
    b = state.original(h)
    m = b
    valid = state.data.area
    cost = {}
    if h > 15:
        start = time.perf_counter()
        wx = state.data.features(h, state.radar)
        fetched = time.perf_counter()
        p, q, r = state.model.predict(wx, valid, h)
        fixed, _ = draw.pair(
            state.sharp, ci.ISSUE, h, fine, z, r["full"], wx, b, valid, False
        )
        at = time.perf_counter()
        _, _, m = cr.refine(b, fixed, valid, h, p, q)
        end = time.perf_counter()
        cost.update(features=fetched - start, draw=at - fetched, refine=end - at)
        if (
            run.fingerprint(draw.serialized(fixed, b, valid, h))
            != row["maps"]["fixed"]["sha"]
        ):
            raise ValueError("Fixed parent changed")
    for k, val in [("original", b), ("count", m)]:
        if run.fingerprint(draw.serialized(val, b, valid, h)) != row["maps"][k]["sha"]:
            raise ValueError("Unexpected parent")
    start = time.perf_counter()
    revised = revise(old, b, m, valid, h)
    middle = time.perf_counter()
    new = draw.serialized(revised, b, valid, h)
    cost.update(adjust=middle - start, encode=time.perf_counter() - middle)
    if h < 36 and run.fingerprint(new) != row["maps"]["count"]["sha"]:
        raise ValueError("Premature change")
    if h <= 15 and not np.array_equal(b, new):
        raise ValueError("Early change")
    cost["restored_up"] = int(np.count_nonzero((m < 20) & (new >= 20)))
    cost["restored_down"] = int(np.count_nonzero((m >= 20) & (new < 20)))
    cost["different"] = int(np.count_nonzero((revised != m) & valid))
    return b, new, cost


def registration(root: Path, status: str) -> dict:
    folder = root / "unified/timing-stability"
    card = archive.read(folder / "survival-constant.json", status)
    if card["name"] != "survival-constant" or set(card["reports"]) != set(
        CALENDARS[:3]
    ):
        raise ValueError("Unmatched timing experiment")
    checks = {}
    for g in CALENDARS[:3]:
        home = amount.window_maps.folder(root, g, "survival-constant")
        path = home / "timing" if g == "triplets" else home
        scores = archive.read(path / "report.json", card["reports"][g])
        evidence = archive.read(
            root / "unified" / "steering" / g / "survival.json", FORECASTS[g]
        )
        rec = archive.read(home / "receipt.json", evidence["forecasts"]["constant"])
        method = archive.read(home / "method.json", rec["method"])
        if (
            set(scores["files"]) != set(rec["files"])
            or method["name"] != "survival-constant"
            or method["recipe"] != {**evidence["method"], "mode": "constant"}
            or method["recipe"]["code"] != digest(Path(amount.__file__))
            or method["recipe"]["first"] != amount.revival.START
        ):
            raise ValueError("Different verified population")
        for a in [scores, scores["separate"]] if g == "triplets" else [scores]:
            if a["summary"]["failed"] or not all(a["summary"]["checks"].values()):
                raise ValueError("Development comparison incomplete")
        checks[g] = rec["method"]
    return checks


@torch.inference_mode()
def process(root: Path, pin: str, status: str, issued: Path) -> str:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder, _, rows = report.load(root, pin)
    report.check_rows(rows)
    evidence = registration(root, status)
    expected = json.loads((folder.parent / "issued.json").read_bytes())
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Archive unavailable")
    dest = folder.parent / "survival-constant"
    dest.mkdir(exist_ok=True)
    policy = freeze(
        dest / "method.json",
        {
            "audit": pin,
            "evidence": evidence,
            "stability": status,
            "source": digest(Path(__file__)),
            "amount": digest(Path(amount.__file__)),
            "reader": digest(Path(report.__file__)),
        },
    )
    start = time.perf_counter()
    state = run.Replay(root, issued)
    valid = state.data.area
    history = []
    prior = None
    results = {}
    for h in range(run.START, 61):
        then = time.perf_counter()
        cpu = time.process_time()
        b, new, cost = stage(state, h, rows[h], tuple(history))
        if b is None:
            continue
        cost.update(replay=time.perf_counter() - then, cpu=time.process_time() - cpu)
        metrics = run.metrics(new, b, prior if prior is not None else new, valid)
        expected_metrics = rows[h]["maps"]
        if h <= 35 and metrics != expected_metrics["count"]:
            raise ValueError("Earlier count map changed")
        rec = {"time": cost, "maps": {**expected_metrics, "constant": metrics}}
        if h in run.EXAMPLE:
            packed = run.grids.pack("reflectivity", new[ci.EDGE])
            file = dest / f"{h:02d}.npz"
            if not file.exists():
                with file.with_suffix(".part").open("wb") as fp:
                    np.savez_compressed(fp, method=policy, lead=h, constant=packed)
                file.with_suffix(".part").replace(file)
            with np.load(file, allow_pickle=False) as z:
                if (
                    str(z["method"]) != policy
                    or int(z["lead"]) != h
                    or not np.array_equal(z["constant"], packed)
                ):
                    raise ValueError("Changed sample")
            rec["example"] = digest(file)
        results[h] = rec
        history = [*history[-1:], b]
        prior = new
        LOG.info(
            "F%02d %d revised, %d / %d restored",
            h,
            cost["different"],
            cost["restored_up"],
            cost["restored_down"],
        )
    if run.identity(issued / ci.STAMP) != expected:
        raise ValueError("Changing archive")
    stats = {
        k: report.totals(results, LATE, k)
        for k in ("original", "count", "half", "constant")
    }
    return freeze(
        dest / "audit.json",
        {
            "method": policy,
            "hours": results,
            "late": stats,
            "wall": time.perf_counter() - start,
            "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("audit")
    ap.add_argument("status")
    ap.add_argument("--issued", type=Path, default=Path("data/plains/grids"))
    a = ap.parse_args()
    LOG.info("Constant rehearsal %s", process(a.root, a.audit, a.status, a.issued))
