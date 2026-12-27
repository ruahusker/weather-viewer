"""Diagnose which 2025 weather conditions support the proposed changes.

Every action and probability is computed out of fold. Sample all relevant
pixels in the last frame of each 2025 pair. Label them with both ground
truths only after producing the unmodified and adjusted forecast.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains.moisture_echo import Interpolation
from scripts.fart_lifetime import inventory, lifecycle
from scripts.fart_moisture import echo_tables, episode_pairs, storm_labels
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
WEATHER = (
    "speed",
    "saturation",
    "lower",
    "middle",
    "tendency",
    "parcel",
    "import",
    "condense",
    "convergence",
    "vapor",
    "gradient",
    "depth",
    "temp",
    "spread",
    "terrain",
    "shear",
)
FEATURES = (
    "area",
    "chance",
    "initiation",
    "weak",
    "dry",
    "light",
    "local",
    "texture",
    "pop",
    "amount",
    "thunder",
    "rh700",
    "omega",
    "dbz",
    "q5",
    "q20",
    *WEATHER,
)
GROUP = ("add", "remove", "kept", "near")


def signed_fields(w: np.ndarray, sampler: Interpolation) -> list[np.ndarray]:
    """Preserve both signs and the native units of weather diagnostics."""
    if w.shape != (*sampler.mask.shape, len(WEATHER)):
        raise ValueError("Unrecognized atmospheric fields")
    return [
        v
        for j in range(0, len(WEATHER), 4)
        for v in np.moveaxis(
            sampler.interpolate(np.roll(w, j * -1, axis=-1)[..., :8]), -1, 0
        )
    ]


def climate(row: dict, s: lifecycle.State) -> list[np.ndarray]:
    f = s.frame
    sampler = Interpolation(row["coarse"], row["support"].shape, 4)
    coarse = echo_tables.diagnostic(row)
    w = coarse[..., [storm_labels.COLUMNS.index(k) for k in WEATHER]]
    light = cv2.GaussianBlur((f.height >= 5).astype("f"), (0, 0), 11.0)
    local = cv2.GaussianBlur((f.height >= 20).astype("f"), (0, 0), 7.0)
    current = np.nan_to_num(row["wx"].astype("f"), nan=0.0)
    pred = sampler.interpolate(np.roll(row["forecast"][1].astype("f"), 4, axis=-1))
    return [
        f.intensity,
        f.probability,
        s.initiation,
        f.occurrence,
        f.shade,
        light,
        local,
        f.texture,
        *np.moveaxis(current, -1, 0),
        f.height,
        pred[..., 0],
        pred[..., 1],
        *signed_fields(w, sampler),
    ]


def extract(
    row: dict, y: np.ndarray, index: int, model: lifecycle.Learner, rule: lifecycle.Rule
) -> dict | None:
    h = int(row["lead"])
    state = model.patch(row)
    base = state.base
    forecast = rule.apply(state, h)
    measured = np.isfinite(y).all(axis=0)
    raw = np.full_like(base, -1, dtype="i1")
    raw[(base < 20) & (forecast >= 20)] = 0
    raw[(base >= 20) & (forecast < 20)] = 1
    raw[(base >= 20) & (forecast >= 20) & (base < 25)] = 2
    raw[(base < 20) & (forecast < 20) & (forecast >= 17)] = 3
    active = measured & (raw >= 0)
    n = active.sum()
    if not n:
        return None
    x = np.stack([v[active] for v in climate(row, state)], -1)
    if x.shape != (n, len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid weather predictors")
    return {
        "x": x.astype("f2"),
        "group": raw[active],
        "index": np.full(n, index, "i4"),
        "truth": np.stack([v[active] for v in y], -1).astype("f"),
        "forecast": forecast[active].astype("f2"),
    }


def run(root: Path, folder: Path) -> None:
    model = lifecycle.Learner.open(root / "lifetime", "none", development=True)
    start = time.monotonic()
    rule = lifecycle.options()["small"]
    pieces = []
    names = []
    for i, (rows, y) in enumerate(episode_pairs.development(root / "episodes")):
        row = rows[1]
        names.append((str(row["name"]), int(row["valid"]), int(row["lead"])))
        data = extract(row, y, i, model, rule)
        if data is not None:
            pieces.append(data)
        if (i + 1) % 1000 == 0:
            LOG.info("Compared %d pairs in %.1fs", i + 1, time.monotonic() - start)
    if len(names) != 6576 or len(set(names)) != len(names):
        raise ValueError("Incomplete 2025 sample")
    values = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    provenance = {
        "sites": names,
        "source": episode_pairs.RECEIPT,
        "field": inventory.FIELD,
        "features": FEATURES,
        "groups": GROUP,
        "code": {f.name: sha(f) for f in [Path(__file__), Path(lifecycle.__file__)]},
    }
    name = folder / "signed-edits.npz"
    with name.open("xb") as f:
        np.savez_compressed(f, meta=json.dumps(provenance, sort_keys=True), **values)
    LOG.info("Edited pixels by group %s, %s", np.bincount(values["group"]), sha(name))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    a = cli.parse_args()
    run(a.root, a.folder)
