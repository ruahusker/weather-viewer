"""Repeat the three full-observation fits once, changing only radar targets.

The original full run binds the seeds, observed inputs, code and optimizer.
Each launch still sees its own state. Repeated verification site-hours use
one common cleaned target. These counts must never enter a forecast channel.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import alternatives, arrays, forecast, polar_targets, train

LOG = logging.getLogger(__name__)
NAME = "label90"
PRIMARY = alternatives.FULL_TRAIN


def settings(root: Path) -> tuple:
    original = train.folder(root, "full")
    rec = archive.read(original / "receipt.json", PRIMARY)
    meta = archive.read(original / "method.json", rec["method"])
    keep = [
        train.Fit(**c)
        for c in meta["configs"]
        if c["source"] == "observed" and c["heads"] == 3
    ]
    if (
        digest(Path(train.__file__)) != meta["source"]
        or digest(Path(forecast.net.__file__)) != meta["network"]
        or digest(Path(arrays.__file__)) != meta["data"]
        or tuple(meta["columns"]) != arrays.CHANNELS
        or meta["inputs"] != arrays.INPUTS["train"]
        or meta["labels"] != arrays.OUTCOMES["train"]
        or meta["radar"][0] != "radar"
        or len(keep) != 3
        or len(set(keep)) != 3
        or any(c.name not in rec["models"] for c in keep)
    ):
        raise ValueError("Unexpected original training run")
    return meta, keep


def method(root: Path, pins: list[str]) -> dict:
    meta, configs = settings(root)
    if (
        len(pins) != len(polar_targets.COUNTS)
        or len(set(pins)) != len(pins)
        or any(not re.fullmatch("[0-9a-f]{64}", h) for h in pins)
    ):
        raise ValueError("One verified receipt for each training year")
    return {
        **meta,
        "configs": [asdict(c) for c in configs],
        "original": PRIMARY,
        "original_labels": meta["labels"],
        "labels": dict(zip(map(str, polar_targets.COUNTS), pins, strict=True)),
        "screen": list(polar_targets.audit.SCREENS[0]),
        "builder": digest(Path(polar_targets.__file__)),
        "change": digest(Path(__file__)),
    }


def substitute(
    data: arrays.Corpus,
    ids: np.ndarray,
    key: str,
    expected: np.ndarray,
    replacement: np.ndarray,
) -> None:
    """Replace every launch aimed at one station and time. Do not alter coverage."""
    polar_targets.compare(expected, replacement)
    if (
        not len(ids)
        or any(
            polar_targets.key(str(data.site[i]), int(data.hour[i] + data.lead[i]))
            != key
            for i in ids
        )
        or not np.all(data.target[ids] == expected)
    ):
        raise ValueError("Mismatched launch or original radar class counts")
    data.target[ids] = replacement


def update(root: Path, data: arrays.Corpus, year: int, pin: str) -> dict:
    path = polar_targets.home(root, year)
    rec = archive.read(path / "receipt.json", pin)
    if archive.read(path / "method.json", rec["method"]) != polar_targets.plan(year):
        raise ValueError("Different training screen")
    examples = polar_targets.examples(root, year)
    ids = np.flatnonzero(data.year == year)
    by = {}
    for i in ids:
        key = polar_targets.key(str(data.site[i]), int(data.hour[i] + data.lead[i]))
        by.setdefault(key, []).append(i)
    if len(ids) != polar_targets.COUNTS[year][0] or not (
        set(rec["files"]) == set(examples) == set(by)
    ):
        raise ValueError("Incomplete year")
    original = data.target[ids].sum((0, 1, 2), dtype="i8")
    unique = np.zeros((2, 4), "i8")
    for key, (_, _, y) in examples.items():
        file = path / (key + ".npz")
        if digest(file) != rec["files"][key]:
            raise ValueError("Changed target")
        a = polar_targets.counts(y)
        b = polar_targets.read(file, rec["method"], key, y)
        substitute(data, np.asarray(by[key]), key, a, b)
        unique += np.stack([a, b]).sum((1, 2), dtype="i8")
    corrected = data.target[ids].sum((0, 1, 2), dtype="i8")
    if unique.tolist() != rec["counts"] or corrected.sum() != original.sum():
        raise ValueError("Different training populations")
    out = {
        "original": original.tolist(),
        "corrected": corrected.tolist(),
        "examples": len(ids),
        "unique": len(examples),
    }
    LOG.info("Rechecked %d %s", year, out)
    return out


def models(root: Path, pin: str) -> list:
    """Forecast-side loader only reads metadata and weights, never training samples."""
    where = train.folder(root, NAME)
    rec = archive.read(where / "receipt.json", pin)
    meta = archive.read(where / "method.json", rec["method"])
    if meta != method(root, [meta["labels"][str(y)] for y in polar_targets.COUNTS]):
        raise ValueError("Unknown training settings")
    configs = [train.Fit(**v) for v in meta["configs"]]
    if set(rec["models"]) != {c.name for c in configs}:
        raise ValueError("Wrong members")
    return [
        train.restore(where, c.name, rec["models"][c.name], rec["method"])
        for c in configs
    ]


def fit(root: Path, pins: list[str]) -> str:
    if (
        not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
    ):
        raise RuntimeError("Train on M5 Metal without fallback")
    torch.set_num_threads(1)
    directory = train.folder(root, NAME)
    directory.mkdir(exist_ok=True)
    policy = method(root, pins)
    if policy["torch"] != str(torch.__version__) or policy["device"] != "mps":
        raise ValueError("Changed training environment")
    sig = freeze(directory / "method.json", policy)
    data = arrays.Corpus.load(root, "train", {"train": policy["radar"][1]})
    totals = {
        str(y): update(root, data, y, p)
        for y, p in zip(polar_targets.COUNTS, pins, strict=True)
    }
    if sum(k["examples"] for k in totals.values()) != len(data.year):
        raise ValueError("Wrong number of launches")
    src = train.tensors(data, "mps")
    records = {}
    for cfg in (train.Fit(**d) for d in policy["configs"]):
        records[cfg.name] = train.train_model(directory, cfg, sig, data, src, "mps")
        train.restore(directory, cfg.name, records[cfg.name], sig)
        torch.mps.empty_cache()
    out = freeze(
        directory / "receipt.json",
        {"method": sig, "training": totals, "models": records},
    )
    models(root, out)
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("targets", nargs=len(polar_targets.COUNTS))
    a = p.parse_args()
    LOG.info("Training complete %s", fit(a.root, a.targets))
