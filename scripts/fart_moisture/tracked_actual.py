"""Measure blind early echo forecasts against contiguous national radar.

Every pair is checked against the archived publication. The motion checks
compare two candidates on exactly the same previous hits. Thus dropping
a correctly predicted storm at the first hour cannot improve a candidate's
denominator for the next hour.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.grids import Reader
from scripts.fart_moisture import metrics, short_leads
from scripts.fart_moisture import tracked_issue as trial
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive
from scripts.fart_moisture.score_live import image

LOG = logging.getLogger(__name__)
STEPS = (
    "remain",
    "ended",
    "began",
    "dry",
    "lost_public",
    "lost_trial",
    "stale_public",
    "stale_trial",
    "start_public",
    "start_trial",
    "false_public",
    "false_trial",
    "public_on",
    "trial_on",
)
LEVELS = (5, 20, 35)


def movement(
    y0: np.ndarray, y1: np.ndarray, p0: np.ndarray, p1: np.ndarray, zones: list
) -> np.ndarray:
    """Compare lost hits and trailing false echoes on the same cells.

    Remaining/ending events require both systems to have correctly predicted
    the previous echo. New/continuously dry events require both to have
    correctly left the same location clear one hour earlier.
    """
    if (
        y0.shape != y1.shape
        or p0.shape != p1.shape
        or p0.shape != (2, *y0.shape)
        or any(q.shape != y0.shape for q in zones)
    ):
        raise ValueError("Unequal motion grids")
    alive = np.isfinite(y0) & np.isfinite(y1)
    if (
        not alive.any()
        or not np.isfinite(p0[:, alive]).all()
        or not np.isfinite(p1[:, alive]).all()
    ):
        raise ValueError("Invalid two-hour coverage")
    records = []
    for level in LEVELS:
        a = y0 >= level
        b = y1 >= level
        hit = alive & a & (p0[0] >= level) & (p0[1] >= level)
        quiet = alive & ~a & (p0[0] < level) & (p0[1] < level)
        remains = hit & b
        ends = hit & ~b
        starts = quiet & b
        dry = quiet & ~b
        base, candidate = p1 >= level
        flags = [
            remains,
            ends,
            starts,
            dry,
            remains & ~base,
            remains & ~candidate,
            ends & base,
            ends & candidate,
            starts & base,
            starts & candidate,
            dry & base,
            dry & candidate,
            alive & base,
            alive & candidate,
        ]
        records.append([[np.count_nonzero(f & z) for f in flags] for z in zones])
    return np.array(records, np.int64)


def sample(root: Path, stamp: str, h: int, rd: Reader) -> tuple[np.ndarray, str]:
    folder = root / "tracked-issue" / stamp
    file = folder / f"f{h:02d}.npz"
    sig = sha(file)
    if json.loads(file.with_suffix(".json").read_bytes()) != {
        "name": file.name,
        "sha256": sig,
    }:
        raise ValueError("Changed forecast")
    inputs, digests = trial.inputs(rd, h)
    start = trial.issue(stamp)
    target = start + timedelta(hours=h)
    with np.load(file, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if (
            meta["fields"] != digests
            or meta["issue"] != stamp
            or meta["lead"] != h
            or meta["choice"] != trial.lock.CHOICE
            or meta["methods"] != list(trial.METHODS)
            or meta["pin"] != trial.PIN
            or meta["layers"] != list(trial.FIELDS)
            or meta["code"] != sha(Path(trial.__file__))
            or datetime.fromisoformat(meta["target"]) != target
            or not start
            <= datetime.fromisoformat(meta["generated"])
            < target - timedelta(minutes=10)
        ):
            raise ValueError("Forecast origin, method or chronology mismatch")
        data = z["pred"].astype("f") / 100.0
    if (
        data.shape != (2, len(trial.METHODS), rd.cells)
        or not np.array_equal(
            data[:, 0], np.stack([inputs[k] for k in trial.PUBLIC[:2]])
        )
        or np.any(data[1] > data[0])
        or not np.array_equal(data[:, 0] >= 35, data[:, -1] >= 35)
    ):
        raise ValueError("Different published reference or broken intensity guard")
    return np.stack([[image(field) for field in layer] for layer in data]), sig


def assess(root: Path, stamp: str, h: int) -> None:
    start = trial.issue(stamp)
    when = start + timedelta(hours=h)
    key = when.strftime("%Y%m%d%H")
    folder = root / "tracked-observed" / stamp
    dest = folder / (key + ".npz")
    if not 4 <= h <= 12:
        raise ValueError("Wrong lead")
    source = root / "short" / stamp
    proof = source / "receipt.json"
    info = json.loads(proof.read_bytes())
    if (
        info["issued"] != stamp
        or not start < datetime.fromisoformat(info["complete"]) < when
        or any(
            sha(source / n) != info["grids"][n]
            for n in ("index.json", *[k + ".z16" for k in trial.PUBLIC])
        )
    ):
        raise ValueError("Missing public reference")
    rd = Reader(root / "short", stamp)
    current, sig = sample(root, stamp, h, rd)
    if h > 4:
        earlier, prior = sample(root, stamp, h - 1, rd)
        earlier = earlier[:, [0, -1]]
    else:
        base = np.stack([image(rd._row(k, 3)) for k in trial.PUBLIC[:2]])
        earlier = np.stack([base, base], axis=1)
        prior = sha(proof)
    scans = [
        root / "truth" / f"radar-{(start + timedelta(hours=t)):%Y%m%d%H}.npz"
        for t in (h - 1, h)
    ]
    ref = {
        "issue": stamp,
        "h": h,
        "valid": key,
        "proof": sha(proof),
        "previous": prior,
        "forecast": sig,
        "radar": [sha(p) for p in scans],
        "code": sha(Path(__file__)),
    }
    if dest.exists():
        with np.load(dest, allow_pickle=False) as f:
            if json.loads(str(f["meta"])) != ref:
                raise ValueError("Recorded scores differ")
        return
    y0, y1 = [short_leads.observation(p) for p in scans]
    zones = short_leads.regions()
    rows = []
    steps = []
    for i, (y, maps) in enumerate(zip(y1, current, strict=True)):
        g = metrics.Match(y, maps[0])
        rows.append(np.stack([g.score(m) for m in maps]))
        steps.append(movement(y0[i], y, earlier[i], maps[[0, -1]], zones))
    results = np.stack(rows)
    with np.load(
        root / "short-observed" / stamp / (key + ".npz"), allow_pickle=False
    ) as z:
        if not np.array_equal(results[:, 0], z["actual"]):
            raise ValueError("Independent public scores disagree")
    folder.mkdir(parents=True, exist_ok=True)
    archive(
        dest,
        meta=json.dumps(ref, sort_keys=True),
        scores=results,
        motion=np.stack(steps),
        columns=STEPS,
        levels=LEVELS,
        zones=short_leads.ZONES,
        methods=trial.METHODS,
    )
    LOG.info("Matched %s F%02d to %s, %s", stamp, h, key, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("valid", type=int, choices=range(11, 24))
    a = p.parse_args()
    cv2.setNumThreads(1)
    for hr in range(max(7, a.valid - 12), min(19, a.valid - 4) + 1):
        assess(a.root, f"20261227{hr:02d}", a.valid - hr)
