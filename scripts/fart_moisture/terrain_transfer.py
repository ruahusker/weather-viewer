"""Evaluate the unchanged two terrain fits on reserved later 2025 CWOP files."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.terrain_fit import TERRAIN_SHA, ex, metrics, samples

LOG = logging.getLogger(__name__)
LOCK = "493e9b3452002156ec68b1cf99d0bd1f8d7083d5aca7251b760909ecdfa14a7d"


def compare(root: Path, folder: Path) -> dict:
    path = root / "candidate.json"
    if sha(path) != LOCK or sha(root / "terrain.npy") != TERRAIN_SHA:
        raise ValueError("Wrong terrain or coefficients")
    frozen = json.loads(path.read_bytes())
    report = {"lock": LOCK, "scores": {}}
    first = None
    for name, features in [
        ("legacy", None),
        ("aligned", np.load(root / "terrain.npy", mmap_mode="r", allow_pickle=False)),
    ]:
        (x, t, _, dist), files = samples(folder, 2025, features, reserve=True)
        if (files.keys() & frozen["inputs"]["2025"].keys()) != {"surface-2025.npy"}:
            raise ValueError("Development overlap")
        coef = np.array(frozen[name]["coef"], "f")
        spec = frozen[name]["settings"]
        if first is None:
            first = t, dist
            report["inputs"] = files
            report["scores"]["baseline"] = metrics(t, dist)
        elif files != report["inputs"] or not np.array_equal(first, (t, dist)):
            raise ValueError("Station samples differ")
        dt = (x @ coef) * ex.taper_weight(dist, spec["d0"], spec["s"])
        report["scores"][name] = metrics(
            t - np.clip(dt, -frozen["clamp"], frozen["clamp"]), dist
        )
        LOG.info("%s %s", name, report["scores"][name]["all"])
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    result = compare(a.root, a.folder)
    (a.root / "transfer.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )
