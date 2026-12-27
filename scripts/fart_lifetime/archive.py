"""Align the paired and five-year training grids, preserving the complete split."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import history, labels, physics, response
from scripts.fart_moisture import (
    episode_pairs,
    following_inputs,
    following_verify,
    samples,
    sequence_run,
    spatial_fit,
    spatial_tiles,
    storm_motion,
)
from scripts.fart_moisture.diagnostics import AREA
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SHAPE = (21, 21)
SPECS = {
    "site": ("U4", ()),
    "valid": ("i8", ()),
    "lead": ("i2", ()),
    "features": ("f2", (*SHAPE, len(physics.COLUMNS))),
    "target": ("f4", (*SHAPE, len(response.HEADS), 2)),
}


def identity() -> dict:
    return {
        p.name: sha(p)
        for p in [
            Path(__file__),
            *(
                Path(m.__file__)
                for m in (
                    history,
                    labels,
                    physics,
                    response,
                    episode_pairs,
                    following_inputs,
                    following_verify,
                    samples,
                    spatial_fit,
                    spatial_tiles,
                    storm_motion,
                )
            ),
        ]
    }


def files(root: Path, split: str) -> dict:
    paths = sorted((root / "context" / split).glob("???.npz"))
    names = {p.stem: sha(p) for p in paths}
    signature = hashlib.sha256(
        "".join(f"{v}  {k}.npz\n" for k, v in names.items()).encode()
    ).hexdigest()
    if len(paths) != 106 or signature != spatial_fit.RECORDS[split][1]:
        raise ValueError("Invalid forecast matrices")
    return {p.stem: p for p in paths}


def fields(file: Path) -> dict:
    with np.load(file, allow_pickle=False) as f:
        if (
            str(f["name"]) != file.stem
            or tuple(f["code"]) != spatial_tiles.KEY
            or int(f["version"]) != spatial_tiles.VERSION
        ):
            raise ValueError("Changed five-year tiles")
        weather = {"profile": f["profile"], "local": f["local"]}
        out = {}
        for i, (issue, h, valid) in enumerate(f["cases"]):
            if issue + h != valid or (valid, h) in out:
                raise ValueError("Misaligned time")
            out[(valid, h)] = (weather["profile"][i][AREA], weather["local"][i])
        return out


def expand(site: str, profiles: dict, valid: int, h: int) -> physics.Inputs:
    g = physics.geometry(following_inputs.center(site))
    sample = Interpolation(g.mask, (128, 128), 4)
    a, b = profiles[valid, h]
    return physics.compute(a.astype("f"), b.astype("f"), g, sample)


def one(site: str, valid: int, h: int, grid: physics.Inputs, y: np.ndarray) -> dict:
    count = labels.measures(y, grid.cells)
    count[~grid.mask[labels.CENTERS]] = 0.0
    return {
        "site": site,
        "valid": valid,
        "lead": h,
        "features": grid.features[labels.CENTERS],
        "target": response.targets(count),
    }


def development(root: Path, stats: dict, limit: int = 0) -> Iterator[dict]:
    paths = files(root, "dev")
    profiles = {}
    latest = None
    # Compare independent extractions from the original 2025 matrices and
    # the actual inputs available to this study, across all weather types.
    wind_max = feature_max = total = n = 0.0
    current = 0
    for pair, y in episode_pairs.development(root / "episodes", limit):
        row = pair[-1]
        site = str(row["name"])
        h = int(row["lead"])
        valid = int(row["valid"])
        if latest != site:
            profiles = fields(paths[site])
            latest = site
        if tuple(row["at"]) != following_inputs.center(site):
            raise ValueError("Misplaced forecast patch")
        new = physics.patch(row)
        old = expand(site, profiles, valid, h)
        if not np.array_equal(old.mask, new.mask):
            raise ValueError("Different forecast domain")
        wind_max = max(wind_max, float(np.abs(new.cells - old.cells).max()))
        diff = np.abs(new.features - old.features)
        feature_max = max(feature_max, float(diff.max()))
        total += diff.sum(dtype="d")
        n += diff.size
        control = storm_motion.Wind.from_patch(row).layer(labels.LAYER, labels.STEER)
        current = max(current, float(np.abs(new.cells - control).max()))
        yield one(site, valid, h, new, y)
    stats.update(
        old_wind_max=wind_max,
        control_wind_max=current,
        feature_max=feature_max,
        feature_mean=float(total / n),
    )


def training(root: Path, seal: str, stats: dict) -> Iterator[dict]:
    parent = root / "lifetime/training"
    file = parent / "receipt.json"
    if sha(file) != seal:
        raise ValueError("Unknown radar training sample")
    report = json.loads(file.read_bytes())
    expected = {f"{s}-{t}" for s, t in history.plan(root / "v1")}
    found = set(report["files"])
    missing = set(report["missing"])
    if (
        report["plan"] != history.PLAN
        or found & missing
        or found | missing != expected
        or len(found) < 0.9 * history.N
    ):
        raise ValueError("Incomplete radar archive")
    paths = files(root, "train")
    matched = set()
    for site, items in samples.plan(root / "v1", "train").items():
        profiles = fields(paths[site])
        center = following_inputs.center(site)
        for job, record in items:
            valid = job["valid"]
            h = job["lead"]
            key = f"{site}-{valid - 1}"
            if key in missing:
                continue
            before = following_verify.observed(parent, site, valid - 1, center, h - 1)
            if before is None or before[1] != report["files"][key] or key in matched:
                raise ValueError("Radar digest mismatch")
            after = samples.observed(job, record, np.array(center))
            if not np.isfinite(after).any():
                raise ValueError("Missing radar target")
            matched.add(key)
            grid = expand(site, profiles, valid, h)
            yield one(site, valid, h, grid, np.stack((before[2], after)))
    if matched != found:
        raise ValueError("Incomplete matching")
    stats.update(used=len(found), gaps=len(missing))


def prepare(root: Path, out: Path, split: str, seal: str) -> None:
    t = time.monotonic()
    code = identity()
    stats = {}
    if split == "train":
        stream = training(root, seal, stats)
        count = history.N
    else:
        if split != "dev" or seal:
            raise ValueError("Expect 2025 development or 2020–24 training")
        stream = development(root, stats)
        count = labels.COUNT
    out = out / split
    out.mkdir(exist_ok=True, parents=True)
    if (out / "receipt.json").exists():
        raise FileExistsError("Sealed development matrices")
    arrays = {
        k: np.lib.format.open_memmap(
            out / f"{k}.npy", mode="w+", dtype=kind, shape=(count, *shape)
        )
        for k, (kind, shape) in SPECS.items()
    }
    for i, entry in enumerate(stream):
        for key, v in entry.items():
            arrays[key][i] = v
        if (i + 1) % 500 == 0:
            LOG.info("%s %d/%d in %.1fs", split, i + 1, count, time.monotonic() - t)
    if i + 1 != stats.get("used", count) or identity() != code:
        raise ValueError("Changed processor or sample")
    for v in arrays.values():
        v.flush()
    meta = {
        "split": split,
        "older_scans": seal,
        "signature": code,
        "development": episode_pairs.RECEIPT,
        "observations": episode_pairs.OBSERVED,
        "matrices": spatial_fit.RECORDS[split][1],
        "n": i + 1,
        "stats": stats,
        "files": {k: sha(out / f"{k}.npy") for k in arrays},
    }
    sequence_run.write(out / "receipt.json", meta)
    LOG.info("Sealed %s %s %s", split, sha(out / "receipt.json"), stats)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("split", choices=("train", "dev"))
    p.add_argument("--seal", default="")
    p.add_argument("--pilot", type=int, default=0)
    a = p.parse_args()
    if a.pilot:
        stats = {}
        for row in development(a.root, stats, a.pilot):
            pass
        LOG.info("Pilot %d %s", a.pilot, stats)
    else:
        prepare(a.root, a.root / "lifetime/physical", a.split, a.seal)
