"""Test FART clock errors with radar held fixed, including forecast-empty scans."""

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
from scripts.fart_moisture.metrics import largest_echo
from scripts.fart_storm import archive, cases, clock_replay, placement_run
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
RADII = (0, 33, 60, "tile")
WHEN = ("now", "earlier", "later", "both_sides", "none")
LIMITS = (1, 3, 6)


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "phase"


def union_counts(y: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Could any time inside the tolerance have hit? A hindsight upper bound.

    Keep the two signs separate. A return somewhere on the tile may be an
    unrelated cell, so its presence is necessary but not sufficient.
    """
    if (
        y.ndim != 2
        or events.ndim != 3
        or len(events) % 2 != 1
        or len(events) < 3
        or events.shape[1:] != y.shape
        or events.dtype != bool
        or y.dtype != bool
    ):
        raise ValueError("Need a binary event with symmetric adjacent hours")
    result = np.zeros((len(RADII), len(WHEN)), "i4")
    if not y.any():
        return result
    mid = len(events) // 2
    distances = []
    for field in (events[mid], events[:mid].any(0), events[mid + 1 :].any(0)):
        if field.any():
            v = (
                cv2.distanceTransform(
                    (~field).astype("u1"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
                )[y]
                * d.STEP
            )
        else:
            v = np.full(y.sum(), np.inf)
        distances.append(v)
    table = np.stack(distances)
    for i, radius in enumerate(RADII):
        now, earlier, later = (
            np.isfinite(table) if radius == "tile" else table <= radius
        )
        index = np.select(
            [now, earlier & later, earlier, later], [0, 3, 1, 2], default=4
        )
        result[i] = np.bincount(index, minlength=len(WHEN))
    if (
        not np.all(result.sum(1) == y.sum())
        or (np.diff(result[:, 4]) > 0).any()
        or (np.diff(result[:, 0]) < 0).any()
    ):
        raise ValueError("Invalid matches")
    return result


def seq(blocks: dict[int, np.ndarray], k: int, limit: int) -> np.ndarray:
    """Slice at hourly spacing around a fixed observation in block zero."""
    if k not in (0, 1, 2) or (limit == 1 and k != 1) or limit not in LIMITS:
        raise ValueError("Outside scoring range")
    if limit == 1:
        stack = blocks[0]
    else:
        offsets = range(-limit, limit + 1, 3)
        if not set(offsets).issubset(blocks):
            raise ValueError("Needs both sides of the requested window")
        stack = np.concatenate([blocks[j] for j in offsets])[k : k + 2 * limit + 1]
    if len(stack) != 2 * limit + 1 or not np.array_equal(stack[limit], blocks[0][k]):
        raise ValueError("Lost center forecast")
    return stack


def compare(
    y: np.ndarray, x: np.ndarray, mask: np.ndarray, at: tuple, limit: int
) -> dict:
    """Samples at multiples of three use identical frame positions in each block."""
    obs = y >= 20
    valid = np.isfinite(y)
    forecasts = (x >= 20) & mask
    scores = np.stack([d.counts(obs, b, valid) for b in forecasts])
    result = {"scores": scores, "opportunity": union_counts(obs, forecasts)}
    if scores[limit, 3] != result["opportunity"][0, 0]:
        raise ValueError("Lost central hits")
    if limit > 1:
        matcher = d.Shift.make(valid, mask, d.projection(at))
        result["shift"] = np.stack([matcher.score(obs, b) for b in forecasts[::3]])
    return result


def source(root: Path, pin: str, info: dict) -> dict:
    dest = clock_replay.path(root)
    receipt = archive.read(dest / "receipt.json", pin)
    sig = archive.read(dest / "method.json", receipt["method"])
    if (
        sig["code"] != digest(Path(clock_replay.__file__))
        or sig["control"] != clock_replay.CONTROL
        or sig["plan"] != clock_replay.PLAN
        or sig["weather"] != clock_replay.WEATHER
        or tuple(sig["offsets"]) != clock_replay.OFFSETS
        or set(receipt["files"]) != set(map(str, cases.launches(info)))
    ):
        raise ValueError("Invalid clock archive")
    return receipt


def load(root: Path, info: dict, t: int, receipt: dict) -> dict:
    if (
        clock_replay.verify(root, info, t, receipt["method"])
        != receipt["files"][str(t)]
    ):
        raise ValueError("Changed alternate forecasts")
    blocks = defaultdict(dict)
    with np.load(clock_replay.path(root) / f"{t}.npz", allow_pickle=False) as a:
        maps, dry = a["base"], a["dry"]
        for (i, delta), x, m in zip(a["rows"], maps, dry, strict=True):
            if delta in blocks[i]:
                raise ValueError("Repeated offset")
            blocks[i][int(delta)] = (x, ~m)
    return blocks


def analyze(data: dict, more: dict) -> dict:
    out = defaultdict(list)
    for i, obs in enumerate(data["y"]):
        at = tuple(map(int, data["at"][i]))
        tile = data["mask"][i]
        blocks = {0: data["base"][i], **{k: x for k, (x, a) in more.get(i, {}).items()}}
        allowed = {
            0: ~data["dry"][i],
            **{k: a for k, (x, a) in more.get(i, {}).items()},
        }
        for k, y in enumerate(obs):
            if not np.isfinite(y).any():
                continue
            for limit in LIMITS:
                if (limit == 1 and k != 1) or (limit > 1 and limit not in blocks):
                    continue
                x = seq(blocks, k, limit)
                record = compare(y, x, tile, at, limit)
                permitted = seq(allowed, k, limit) & tile
                record.update(
                    row=i,
                    k=k,
                    lead=int(data["lead"][i]) + k,
                    site=data["site"][i],
                    system=largest_echo(y),
                    support=union_counts(y >= 20, permitted),
                    support_counts=np.stack(
                        [d.counts(y >= 20, b, np.isfinite(y)) for b in permitted]
                    ),
                )
                if limit == 1 and "maps" in data:
                    for key, value in compare(y, data["maps"][i], tile, at, 1).items():
                        record["candidate_" + key] = value
                for name, v in record.items():
                    out[f"r{limit}_{name}"].append(v)
    return {k: np.stack(v) for k, v in out.items()}


def one(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method, receipt = job
    dest = folder(root) / f"{t}.npz"
    if not dest.exists():
        data = placement_run.read(info, files, arm, t)
        out = analyze(data, load(root, info, t, receipt))
        tmp = dest.with_suffix(".part")
        with tmp.open("xb") as f:
            np.savez_compressed(f, issue=t, method=method, **out)
        tmp.replace(dest)
    with np.load(dest, allow_pickle=False) as z:
        if int(z["issue"]) != t or str(z["method"]) != method:
            raise ValueError("Stale score")
    return str(t), digest(dest)


def run(root: Path, pin: str, workers: int) -> None:
    info, files, arm = placement_run.inputs(root)
    receipt = source(root, pin, info)
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "clock": pin,
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "labels": placement_run.LABELS,
            "candidate": placement_run.PILOT,
            "limits": LIMITS,
            "km": RADII,
            "timing": WHEN,
            "code": digest(Path(__file__)),
            "sources": {
                k.__name__: digest(Path(k.__file__))
                for k in (d, placement_run, clock_replay)
            },
        },
    )
    jobs = [(root, t, info, files, arm, method, receipt) for t in cases.launches(info)]
    files = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for i, (t, sha) in enumerate(pool.map(one, jobs), 1):
            files[t] = sha
            LOG.info("Phase %d/24 t=%s", i, t)
    LOG.info(
        "Timing complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--clock", required=True)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    run(args.root, args.clock, args.workers)
