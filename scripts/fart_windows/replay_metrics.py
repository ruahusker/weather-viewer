"""Common additional-date paired verification with whole UTC start days."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_windows import new_dates as nd
from scripts.fart_windows import new_observations as obs
from scripts.fart_windows import verify

LABELS = "864db4811224099e1d80ef0226df7ede2bacdce774fb5f4c3310451be1e16b29"
NETWORKS = {"asos": slice(0, nd.ASOS), "crn": slice(nd.ASOS, None)}


def blocks(ts: np.ndarray) -> np.ndarray:
    if ts.ndim != 1 or not len(ts) or not (np.diff(ts) > 0).all():
        raise ValueError("Need ordered issue times")
    days, ix = np.unique(ts // 24, return_inverse=True)
    # Every same-day start receives exactly the same draw weight.
    return verify.draws(len(days))[:, ix].astype("d")


def values(root: Path) -> tuple:
    meta, z, readings = obs.read(root, LABELS)
    return meta, z, readings, blocks(z["issues"])


def receipt(root: Path, name: str, data: dict, source: Path) -> str:
    return f.record(
        nd.folder(root, "separate") / (name + ".json"),
        {
            "observations": LABELS,
            "method": f.hash_file(Path(__file__)),
            "code": f.hash_file(source),
            "bootstrap": {
                "unit": "UTC start day",
                "seed": verify.SEED,
                "draws": verify.N,
            },
            "networks": data,
        },
    )
