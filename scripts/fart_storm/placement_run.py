"""Score signed spatial and temporal errors on the frozen 2025 development sample."""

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
from scripts.fart_storm import archive, cases, clock_replay, probe, recount
from scripts.fart_storm import displacement as d

LOG = logging.getLogger(__name__)
PILOT = "780e4aa296fb22c743522953a818457add354231c3596fb2ea80a2d20c64fab4"
LABELS = "b51c8e8fa53e8899ab9ea8239ba5643090db1e3837a1308cb968d01d2a0b92d4"
TRACE = "fd3710d3e158b7af6698ec525416d332fffb8288d7c85f5bae2fdcaaaeb52510"
PROTOCOL = "d6a2cb4865914f020b9f78b08e2863d272a6b55e955489185686c97df3e18d82"
GROUP = (1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16)
STAGES = ("active_raw", "after_taper", "final", "possible", "any_support")
RANGES = ("forecast", "weak_or_stronger", "35", "active_raw", "possible", "any_support")
PAIRS = ((121, 90), (24, 60))
ATTRIBUTES = (
    "measured",
    "wet",
    "weak_only",
    "hit",
    "raw20",
    "taper20",
    "false",
    "added",
    "added_hit",
    "removed",
    "removed_hit",
)


def folder(root: Path) -> Path:
    return clock_replay.path(root).parent / "position"


def inputs(root: Path) -> tuple:
    report, info, files, arm, _ = recount.bindings(root, "fit", "check12", PILOT)
    if info != cases.load(root, "fit", clock_replay.PLAN) or report["independent"]:
        raise ValueError("Only the 2025 development sample is eligible")
    for (parent, _), expected in zip(
        (files[0], files[2]), (clock_replay.CONTROL, LABELS), strict=True
    ):
        if digest(parent / "receipt.json") != expected:
            raise ValueError("Different baseline or radar labels")
    ref = probe.folder(root)
    rec = archive.read(ref / "receipt.json", TRACE)
    config = archive.read(ref / "method.json", rec["method"])
    if (
        config["control"] != clock_replay.CONTROL
        or config["plan"] != clock_replay.PLAN
        or config["code"] != digest(Path(probe.__file__))
        or config["algorithm"] != digest(Path(d.__file__))
    ):
        raise ValueError("Different trace")
    files.append((ref, rec))
    ticks = cases.launches(info)
    for i, (_, r) in enumerate(files):
        expected = [ticks[j - 1] for j in GROUP] if i == 1 else ticks
        if set(r["files"]) != set(map(str, expected)):
            raise ValueError("Unexpected cohort")
    return info, files, arm


def read(info: dict, files: list, arm: int, t: int) -> dict:
    """Refuse missing or reordered cells. Never make predictions for the other 12."""
    data = {}
    for (parent, receipt), keys in zip(
        files,
        (
            ("base", "dry", "site", "lead", "at"),
            ("maps",),
            ("y",),
            ("zone", "active", "raw", "before", "mask"),
        ),
        strict=True,
    ):
        if keys == ("maps",) and str(t) not in receipt["files"]:
            continue
        f = parent / f"{t}.npz"
        if f.is_symlink() or digest(f) != receipt["files"][str(t)]:
            raise ValueError(f"Changed source {f}")
        with np.load(f, allow_pickle=False) as z:
            archive.aligned(z, info, t, receipt["method"])
            for name in keys:
                data[name] = z[name][:, :, arm] if name == "maps" else z[name]
    shape = (len(data["site"]), 3, 128, 128)
    for name in ("base", "dry", "y", "zone", "raw", "before", "maps"):
        if name in data:
            x = data[name]
            if (
                x.shape != shape
                or np.isinf(x).any()
                or (name != "y" and np.isnan(x).any())
            ):
                raise ValueError("Malformed stage")
    y, mask, base = data["y"], data["mask"][:, None], data["base"]
    if (
        np.any(np.isfinite(y) & ~mask)
        or not np.array_equal(data["dry"], data["zone"] == 0)
        or not np.array_equal(data["active"], (~data["dry"]).any((2, 3)))
        or np.any((data["zone"] < 2) & (base >= 20))
    ):
        raise ValueError("Mismatched support")
    if "maps" in data:
        x = data["maps"]
        locked = (
            data["lead"][:, None, None, None] + np.arange(3)[None, :, None, None] <= 15
        )
        if np.any((locked | (base >= 35) | (x >= 35)) & (x != base)):
            raise ValueError("Core or early-hour drift")
    return data


def frame(data: dict, i: int, k: int, role: str) -> tuple:
    site, lead = data["site"][i], int(data["lead"][i]) + k
    y, x, base = (data[a][i, k] for a in ("y", role, "base"))
    before, raw, region = (data[a][i, k] for a in ("before", "raw", "zone"))
    mask = data["mask"][i]
    measured = np.isfinite(y)
    wet = y >= 20
    pred = (x >= 20) & mask
    matrix = d.projection(tuple(map(int, data["at"][i])))
    shift = d.Shift.make(measured, mask, matrix)
    angles = shift.score(wet, pred)
    scores = np.array([d.counts(y >= cut, x >= cut, measured) for cut in d.CUTS])
    possible, allowed = (region >= 2) & mask, (region >= 1) & mask
    zones = []
    for z in range(len(d.REGIONS)):
        keep = measured & (region == z)
        gain, loss = pred & (base < 20), ~pred & (base >= 20)
        channels = (
            measured,
            wet,
            wet & (x >= 5) & ~pred,
            wet & pred,
            wet & (raw >= 20),
            wet & (before >= 20),
            pred & ~wet,
            gain,
            gain & wet,
            loss,
            loss & wet,
        )
        zones.append([np.count_nonzero(v & keep) for v in channels])
    rows, components = [], []
    for j, (minimum, cap) in enumerate(PAIRS):
        row, pairs = d.pair_features(wet, pred, measured, matrix, minimum, cap)
        rows.append(row)
        components.extend([[i, k, j, *p] for p in pairs])
    ranges = [(wet, pred), (wet, (x >= 5) & mask), (y >= 35, (x >= 35) & mask)]
    out = {
        "site": site,
        "lead": lead,
        "row": i,
        "k": k,
        "largest": largest_echo(y),
        "active": data["active"][i, k],
        "coverage": mask.sum(),
        "scores": scores,
        "zones": np.array(zones, "i4"),
        "windows": len(shift.target),
        "angles": angles,
        "centers": np.array(rows),
    }
    if role == "base":
        ranges.extend([(wet, raw >= 20), (wet, possible), (wet, allowed)])
        out["stages"] = np.array(
            [
                d.counts(wet, v, measured)
                for v in (raw >= 20, before >= 20, pred, possible, allowed)
            ]
        )
        out["upper"] = shift.score(wet, possible)
    out["near"] = np.stack([d.bins(b, a, region) for a, b in ranges])
    return out, components


def score(data: dict, role: str) -> dict:
    result = defaultdict(list)
    tracks, centers = [], []
    for i, y in enumerate(data["y"]):
        tracks.append(d.time_pair(y, data[role][i]))
        for k in range(3):
            if not np.isfinite(y[k]).any():
                continue
            row, pairs = frame(data, i, k, role)
            for name, x in row.items():
                result[name].append(x)
            centers.extend(pairs)
    out = {k: np.stack(v) for k, v in result.items()}
    out["features"] = np.array(centers, dtype="d").reshape(-1, 7)
    out["short"] = np.stack(tracks)
    out["mid"] = data["lead"] + 1
    out["mid_site"] = data["site"]
    measured, wet, hit, false = out["zones"].sum(1)[:, (0, 1, 3, 6)].T
    if (
        not np.array_equal(
            out["scores"][:, 1, :4],
            np.column_stack([measured, wet, hit + false, hit]),
        )
        or not np.array_equal(out["scores"][:, 1, 1], out["near"][:, 0].sum((1, 2)))
        or not np.array_equal(out["scores"][:, 1, 3], out["near"][:, 0, :, 0].sum(1))
    ):
        raise ValueError("Nonconserving attribution")
    return out


def process(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    root, t, info, files, arm, method = job
    data = read(info, files, arm, t)
    records = {}
    for role in ("base", "maps"):
        if role not in data:
            continue
        dest = folder(root) / f"{role}-{t}.npz"
        if not dest.exists():
            out = score(data, role)
            tmp = dest.with_suffix(".part")
            with tmp.open("xb") as f:
                np.savez_compressed(f, issue=t, method=method, role=role, **out)
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != method
                or str(z["role"]) != role
                or len(z["site"]) != np.isfinite(data["y"]).any((2, 3)).sum()
            ):
                raise ValueError("Stale result")
        records[dest.name] = digest(dest)
    return t, records


def run(root: Path, workers: int) -> None:
    info, files, arm = inputs(root)
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    method = freeze(
        dest / "method.json",
        {
            "plan": clock_replay.PLAN,
            "control": clock_replay.CONTROL,
            "labels": LABELS,
            "pilot": PILOT,
            "trace": TRACE,
            "positions": d.POSITIONS,
            "score": d.SCORES,
            "stages": STAGES,
            "distances": d.DISTANCE,
            "ranges": RANGES,
            "pairs": PAIRS,
            "regions": d.REGIONS,
            "columns": ATTRIBUTES,
            "protocol": PROTOCOL,
            "code": digest(Path(__file__)),
            "algorithm": digest(Path(d.__file__)),
        },
    )
    work = [(root, t, info, files, arm, method) for t in cases.launches(info)]
    results = {}
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        for j, (t, scores) in enumerate(pool.map(process, work), 1):
            LOG.info("Position %d/24 t=%d arms=%d", j, t, len(scores))
            results.update(scores)
    LOG.info(
        "Position complete %s",
        freeze(dest / "receipt.json", {"method": method, "files": results}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = p.parse_args()
    run(args.root, args.workers)
