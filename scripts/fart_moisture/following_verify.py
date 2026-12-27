"""Compare sealed late-hour predictions with matched 3 km Level II composites.

Run only after the forecast-only receipt has been saved. Do not substitute a
missing volume, move an antenna or include unsupported pixels. Check movement
on pairs of volumes sharing the same forecast launch and radar geometry.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import following_archive as af
from scripts.fart_moisture import following_issue as issue
from scripts.fart_moisture import (
    metrics,
    placement,
    samples,
    sequence_common,
    storm_holdout,
    storm_scores,
)
from scripts.fart_moisture.following_inputs import ANTENNAS
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
REFERENCE = 0
PREVIOUS = issue.NAMES.index("previous")
CANDIDATE = issue.NAMES.index("candidate")


def complete(path: Path, lock: str, digest: str) -> dict:
    if sha(path) != digest:
        raise ValueError("Different forecast receipt")
    seal = json.loads(path.read_bytes())
    paths = {f"b{i:04d}.npz" for i in range(0, af.SIZE, af.BATCH)}
    if (
        seal["lock"] != lock
        or set(seal["files"]) != paths
        or seal["count"] != af.SIZE * af.WINDOW
    ):
        raise ValueError("Unsealed forecasts")
    return seal["files"]


def load(issued: Path, start: int, roster: list, files: dict, key: str) -> list[dict]:
    path = issued / f"b{start:04d}.npz"
    if sha(path) != files[path.name]:
        raise ValueError("Sealed forecast changed")
    with np.load(path, allow_pickle=False) as z:
        payload = {k: z[k] for k in z}
    issue.validate(payload, roster, key)
    return [
        {k: v[i] for k, v in payload.items() if k != "lock"}
        for i in range(len(payload["valid"]))
    ]


@lru_cache(32)
def observed(
    folder: Path, site: str, valid: int, at: tuple[int, int], shortest: int
) -> tuple[str, str, np.ndarray] | None:
    file = storm_holdout.target(folder, site, valid)
    if not file.exists():
        return None
    if file.is_symlink() or not file.is_file():
        raise ValueError("Unexpected observation path")
    with np.load(file, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
    scan = meta["outcome"]
    if (
        meta["valid"] != valid
        or meta["site"] != site
        or max(
            abs(x - y)
            for x, y in zip(ANTENNAS[site], (scan["lon"], scan["lat"]), strict=True)
        )
        > 0.12
        or len(scan["sha256"]) != 64
    ):
        raise ValueError("Unexpected radar site or time")
    # A scan near valid time is always later than the latest eligible
    # initialization. The actual lead of each map is checked in load().
    job = {"valid": valid, "issue": valid - shortest, "lead": shortest}
    record = {"path": str(file.resolve()), "site": site, "scan": scan["sha256"]}
    y = samples.observed(job, record, np.asarray(at))
    if not np.isfinite(y).any():
        raise ValueError("No radar support")
    y.flags.writeable = False
    return scan["sha256"], sha(file), y


def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Scores and reliability counts on identical reported 3 km cells."""
    if (
        p.ndim != 3
        or p.shape[1:] != y.shape
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.isfinite(y).any()
    ):
        raise ValueError("Bad probability support")
    keep = np.isfinite(y)
    answer = (y[keep] >= 20.0).astype("d")
    rows = []
    for f in p[:, keep]:
        items = np.searchsorted(metrics.BIN_EDGES[1:-1], f, side="right")
        terms = np.stack([np.ones_like(f), f, answer, (f - answer) ** 2], axis=1)
        rows.append(
            np.stack(
                [
                    np.bincount(items, weights=w, minlength=len(metrics.BIN_EDGES) - 1)
                    for w in terms.T
                ],
                axis=-1,
            )
        )
    return np.stack(rows)


def single(a: dict, y: np.ndarray) -> dict:
    maps = a["maps"]
    if (
        a["support"].shape != y.shape
        or np.any(np.isfinite(y) & ~a["support"])
        or len(maps) != len(issue.NAMES)
    ):
        raise ValueError("Missing map at a measured cell")
    ref = metrics.Match(y, maps[REFERENCE])
    order = [CANDIDATE, *range(CANDIDATE)]
    measure = placement.matched(ref, maps[order])
    return {
        **{k: a[k] for k in ("name", "valid", "lead", "offset", "at")},
        "scores": np.stack([ref.score(x) for x in maps]),
        "placed": measure,
        "brier": brier(a["prob"], y),
        "size": np.array(
            [
                metrics.largest_echo(y),
                *(metrics.largest_echo(np.where(ref.valid, f, np.nan)) for f in maps),
            ]
        ),
    }


def pair(a: dict, b: dict, first: np.ndarray, last: np.ndarray) -> dict:
    delta = int(b["lead"] - a["lead"])
    if (
        a["name"] != b["name"]
        or delta not in (1, 2)
        or b["valid"] - a["valid"] != delta
        or b["offset"] - a["offset"] != delta
        or not np.array_equal(a["at"], b["at"])
    ):
        raise ValueError("Cross-launch movement score")
    truth = np.stack([first, last])
    if not np.isfinite(truth).all(0).any():
        raise ValueError("No joint radar support")
    earlier, later = a["maps"], b["maps"]
    measures = storm_scores.results([a, b], truth, earlier, later)
    targets = [REFERENCE, PREVIOUS]
    common = []
    for level in (5.0, 20.0, 35.0):
        methods = [*targets, CANDIDATE]
        common.append(
            sequence_common.compare(
                earlier[methods], later[methods], first, last, level
            )
        )
    return {
        **{k: b[k] for k in ("name", "valid", "lead", "offset")},
        "span": delta,
        "matched": np.stack(common),
        "dynamic": measures["scores"][:, 1],
        "static": measures["static"],
        **{k: measures[k] for k in ("transition", "wet", "carry", "reference")},
    }


def pack(rows: list[dict], prefix: str) -> dict:
    if not rows:
        raise ValueError("Missing verification rows")
    return {prefix + k: np.stack([r[k] for r in rows]) for k in rows[0]}


def verify(root: Path, lock: Path, key: str, digest: str, dest: Path) -> None:
    if dest.exists():
        raise FileExistsError(dest)
    record = issue.contract(lock, key)
    if record["measurement_code"] != sha(Path(__file__)):
        raise ValueError("Comparison differs from the registration")
    base = root / "following"
    folder = base / "issued"
    proofs = complete(folder / "complete.json", key, digest)
    if not (base / "observed").is_dir():
        raise ValueError("Missing verification directory")
    plan = af.episode_cache.roster(base, "future")
    available = record["scheduled"]["available_scans"]
    times = {}
    missed = set()
    used = {}
    frames = []
    pairs = []
    start = time.monotonic()
    observed.cache_clear()
    for i in range(0, af.SIZE, af.BATCH):
        payload = load(folder, i, plan[i : i + af.BATCH], proofs, key)
        for j in range(0, len(payload), af.WINDOW):
            window = payload[j : j + af.WINDOW]
            scans = {}
            for offset, item in enumerate(window):
                site, t = str(item["name"]), int(item["valid"])
                stamp = f"{site}-{t}"
                shortest = min(record["base_hours"]) + offset
                outcome = observed(base, site, t, tuple(item["at"].tolist()), shortest)
                if outcome is None:
                    missed.add(stamp)
                    continue
                volume, signature, y = outcome
                if (
                    times.setdefault(stamp, signature) != signature
                    or used.setdefault(volume, stamp) != stamp
                ):
                    raise ValueError("Moved or duplicated verifying volume")
                frames.append(single(item, y))
                scans[offset] = y
            for before, after in ((0, 1), (1, 2), (0, 2)):
                if before in scans and after in scans:
                    pairs.append(
                        pair(window[before], window[after], scans[before], scans[after])
                    )
        if i % 200 == 0 or i + af.BATCH == af.SIZE:
            LOG.info(
                "%d/%d sequences, %d forecasts, %d pairs, %.1fs",
                i + af.BATCH,
                af.SIZE,
                len(frames),
                len(pairs),
                time.monotonic() - start,
            )
    if (
        len(used) != available
        or len(times) != available
        or missed.intersection(times)
        or len(missed) + available != record["scheduled"]["radar_scans"]
        or len(frames) != available * len(record["base_hours"])
    ):
        raise ValueError("Unexpected radar availability")
    info = {
        "lock": key,
        "issued": digest,
        "available": times,
        "missing": sorted(missed),
        "code": sha(Path(__file__)),
        "methods": issue.NAMES,
        "probabilities": issue.PROB,
        "totals": metrics.TOTALS,
        "placement": "candidate first, comparison in name order",
        "matched": "threshold (5,20,35), reference (r27e,previous), transition (cleared,retained,onset,dry), count (total,reference,candidate)",
    }
    with dest.with_suffix(".part").open("wb") as out:
        np.savez_compressed(
            out,
            info=json.dumps(info, sort_keys=True),
            **pack(frames, ""),
            **pack(pairs, "pair_"),
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info("Saved %s %s", dest, sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("key")
    p.add_argument("issued")
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    verify(args.root, args.lock, args.key, args.issued, args.dest)
