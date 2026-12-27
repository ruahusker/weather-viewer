"""Freeze the second late-echo test and issue the forecasts without radar outcomes."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pipeline.plains import refl_gen as gen
from scripts.fart_moisture import (
    dry_wake,
    echo_evolution,
    echo_extent,
    echo_tables,
    field_national,
    metrics,
    sequence_run,
    storm_bands,
    storm_motion,
    storm_synthesis,
)
from scripts.fart_moisture import following_archive as af
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
SEAL = "4a7a381ae69f3f298740c377a489a4277ea60e5e01042a85b08317734c81e6ca"
NAMES = (*storm_synthesis.BASE, "previous", "candidate")
PROB = ("soundings", "field_path", "transition")
CODE = (
    "following_archive",
    "following_issue",
    "late_decision",
    "late_replay",
    "episode_cache",
    "surface_scores",
    "echo_joint",
    "echo_joint_fit",
    "echo_fit",
    "echo_response",
    "echo_training",
    "echo_tables",
    "echo_evolution",
    "echo_extent",
    "storm_bands",
    "storm_axis",
    "spatial_air",
    "lift",
    "storm_motion",
    "storm_labels",
    "storm_fit",
    "storm_synthesis",
    "distribution",
    "dry_wake",
    "column_change",
    "following_inputs",
    "sequence_common",
    "metrics",
    "placement",
    "storm_scores",
    "samples",
)
TILE = 128


def matrix(
    setting: echo_extent.Extent,
    prior: storm_synthesis.Response,
    model: echo_tables.Tables,
    row: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Only precomputed FART predictors are read, even for the controls."""
    state = storm_synthesis.State.from_patch(row)
    wind = storm_motion.Wind.from_patch(row)
    ribbon = storm_bands.Band.patch(row, state)
    posterior = model.patch(row, final=True)
    context = echo_evolution.Context.build(ribbon, posterior)
    lead = int(row["lead"])
    result = setting.apply(context, lead)
    maps = np.stack([*row["reference"], prior.predict(state), result])
    prob = np.stack(
        [
            wind.sampler.interpolate(row["forecast"][0].astype("f"))[..., 1].clip(
                0.0, 1.0
            ),
            state.cover[..., 1],
            posterior[..., 1],
        ]
    )
    core = maps[0] >= 35
    if (
        maps.shape != (len(NAMES), TILE, TILE)
        or not np.isfinite(maps).all()
        or maps.max() > gen.MAX_DBZ
        or np.any((maps < gen.MIN_DBZ) & (maps != gen.CLEAR_DBZ))
        or np.any((maps[4:] >= 35) != core)
        or np.any(maps[4:, core] != maps[0, core])
        or np.any((maps[4:] >= 5) & ~state.support)
        or prob.shape != (len(PROB), TILE, TILE)
        or not np.isfinite(prob).all()
        or np.any((prob < 0) | (prob > 1))
    ):
        raise ValueError("Invalid forecast or changed intense echoes")
    return maps, prob


def recipe(option: str) -> echo_extent.Extent:
    group, _, name = option.partition("-")
    if (
        option != "point-narrow"
        or group not in echo_evolution.FITS
        or name not in echo_extent.designs()
    ):
        raise ValueError("Unregistered table or area response")
    return echo_extent.designs()[name]


def spec(option: str) -> dict:
    choice = recipe(option)
    fit = option.partition("-")[0]
    files = {s: sha(Path(__file__).with_name(s + ".py")) for s in CODE}
    if sha(field_national.LOCK) != dry_wake.SEAL:
        raise ValueError("First study changed")
    return {
        "calendar": af.following_inputs.CALENDAR,
        "forecasts": SEAL,
        "weather": af.IDENTITY,
        "study_version": 2,
        "years": {"spatial": "2020–2024", "development": 2025, "test": 2026},
        "scheduled": {
            "sequences": af.SIZE,
            "hours": af.SIZE * af.WINDOW,
            "radar_scans": 3600,
            "available_scans": 3512,
        },
        "batch": af.BATCH,
        "base_hours": [13, 24, 36, 48, 58],
        "code": files,
        "original": sequence_run.methods(),
        "earlier": dry_wake.SEAL,
        "fit_group": fit,
        "transition_fit": echo_evolution.FITS[fit],
        "transitions": echo_tables.echo_fit.RECEIPT,
        "methods": list(NAMES),
        "probabilities": list(PROB),
        "levels": metrics.LEVELS.tolist(),
        "previous": asdict(storm_synthesis.designs()["selected"]),
        "candidate": option,
        "method": asdict(choice),
    }


def source(root: Path, option: str) -> tuple[af.Archive, echo_tables.Tables]:
    data = af.Archive.open(root, SEAL)
    recipe(option)
    fit = option.partition("-")[0]
    fits = echo_tables.Tables.load(
        root / "episodes" / "thermal" / f"{fit}-0-1.npz", final=True
    )
    if fits.tag != echo_evolution.FITS[fit] or fits.group != fit:
        raise ValueError("Unexpected transition weights")
    return data, fits


def previous() -> storm_synthesis.Response:
    return storm_synthesis.designs()["selected"]


def validate(payload: dict, roster: list, key: str) -> None:
    expected = [
        (s, j["valid"] - n + 1 + k, j["lead"] - n + 1 + k, k)
        for s, j, n in roster
        for k in range(n)
    ]
    seen = list(
        zip(*(payload[k] for k in ("name", "valid", "lead", "offset")), strict=True)
    )
    n = len(expected)
    if seen != expected or str(payload["lock"]) != key:
        raise ValueError("Incorrect forecast times or lock")
    for site, loc in zip(payload["name"], payload["at"], strict=True):
        if not np.array_equal(af.following_inputs.center(str(site)), loc):
            raise ValueError("Invalid coordinates")
    for col, dims in (("maps", (len(NAMES),)), ("prob", (len(PROB),)), ("support", ())):
        x = payload[col]
        if x.shape != (n, *dims, TILE, TILE) or not np.isfinite(x).all():
            raise ValueError("Incomplete maps")
    if (
        payload["support"].dtype != bool
        or not payload["support"].any(axis=(-2, -1)).all()
    ):
        raise ValueError("Incomplete geography")


def pack(
    rows: list[dict],
    method: echo_extent.Extent,
    old: storm_synthesis.Response,
    model: echo_tables.Tables,
    key: str,
) -> dict:
    frames = [matrix(method, old, model, row) for row in rows]
    return {
        "lock": key,
        "maps": np.stack([x[0] for x in frames]),
        "prob": np.stack([x[1] for x in frames]),
        **{
            k: np.stack([r[k] for r in rows])
            for k in ("at", "valid", "lead", "offset", "support", "name")
        },
    }


def contract(path: Path, key: str) -> dict:
    if sha(path) != key:
        raise ValueError("Unrecognized registration")
    record = json.loads(path.read_bytes())
    check = spec(record["candidate"])
    if {s: record[s] for s in check} != check:
        raise ValueError("Forecast code or parameters changed")
    return record


def issue(root: Path, path: Path, key: str) -> None:
    record = contract(path, key)
    data, fits = source(root, record["candidate"])
    method = recipe(record["candidate"])
    old = previous()
    folder = root / "following" / "issued"
    folder.mkdir(exist_ok=True)
    receipt = folder / "complete.json"
    start = time.monotonic()
    files = {}
    for i in range(0, af.SIZE, af.BATCH):
        if shutil.disk_usage(folder).free < 38 * 2**30:
            raise OSError("Insufficient archive space")
        file = folder / f"b{i:04d}.npz"
        if file.exists():
            with np.load(file, allow_pickle=False) as z:
                payload = {k: z[k] for k in z}
        else:
            if receipt.exists():
                raise ValueError("Lost a sealed forecast")
            rows = [r for chain in data.batch(i) for r in chain]
            payload = pack(rows, method, old, fits, key)
        validate(payload, data.schedule[i : i + af.BATCH], key)
        if not file.exists():
            with file.with_suffix(".part").open("wb") as out:
                np.savez_compressed(out, **payload)
            file.with_suffix(".part").replace(file)
        files[file.name] = sha(file)
        if i % 100 == 0 or i + af.BATCH == af.SIZE:
            LOG.info(
                "%d/%d sequences %.1f s",
                i + af.BATCH,
                af.SIZE,
                time.monotonic() - start,
            )
    receipt_data = {"lock": key, "files": files, "count": af.SIZE * af.WINDOW}
    if receipt.exists():
        if receipt_data != json.loads(receipt.read_bytes()):
            raise ValueError("Modified sealed forecasts")
    else:
        sequence_run.write(receipt, receipt_data)
    LOG.info("Sealed %d hours %s", af.SIZE * af.WINDOW, sha(receipt))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    echo_tables.torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("digest")
    args = p.parse_args()
    issue(args.root, args.lock, args.digest)
