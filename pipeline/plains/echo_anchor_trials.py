"""Score conservative, radar-anchored fusion rules using the 2025 selection year only."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from .echo_anchor import anchor, preserve
from .echo_blend import mix
from .echo_metrics import counts, groups
from .echo_scores import save
from .storm_cases import sha

LOG = logging.getLogger(__name__)
TRIALS = (
    (0, 75),
    (2, 75),
    (5, 75),
    (0, 22),
    (2, 22),
    (4, 22),
    (0, 15),
    (2, 15),
    (4, 15),
    (0, 8),
    (2, 8),
    (4, 8),
)


def score(folder: Path, texture: bool = False) -> None:
    cv2.setNumThreads(1)
    info = json.loads((folder / "pairs.json").read_bytes())
    batches, leads, weeks = {}, [], []
    for fname, signature in info["names"]:
        source = folder / fname
        if source.parent != folder or sha(source) != signature:
            raise ValueError("Changed development files")
        with np.load(source) as z:
            if not 20250101 <= int(z["day"]) < 20260101:
                raise ValueError("Unexpected evaluation year")
            weeks.append(int(z["issue"]) // 168)
            i, j = z["i"], z["j"]
            h = int(z["h"])
            leads.append(h)
            radar = z["reference"]
            valid = np.isfinite(radar)
            y = np.where(valid, z["target"], np.nan)
            q = valid.astype("f")
            plain = mix(radar, z["sky"], q, h)
            methods = {"reference": radar, "unbounded": plain}
            if texture:
                contrast = z["contrast"]
                for start in (8, 13):
                    for gain in (0.50, 0.65, 0.80):
                        for amount in (0, 4, 8):
                            name = f"{start}/{gain:.2f}/{amount}"
                            methods[name] = preserve(
                                radar, plain, q, h, contrast, rise=gain, detail=amount, start=start
                            )
            else:
                for fall, rise in TRIALS:
                    methods[f"{fall}/{rise}"] = anchor(radar, plain, q, h, fall, rise)
            for k, v in methods.items():
                batches.setdefault(k, []).append(counts(i, j, y, v))
        if len(leads) % 300 == 0:
            LOG.info("Development sites %d", len(leads))
    hours = np.asarray(leads)
    results = {}
    for name, batch in batches.items():
        data = np.stack(batch)
        results[name] = {"all": groups(data, hours)}
        for k in range(4):
            subset = np.asarray(weeks) % 4 == k
            results[name][str(k)] = groups(data[subset], hours[subset])
    save(
        folder / ("texture.json" if texture else "comparison.json"),
        {"results": results, "files": info["files"], "development": info["info"]},
    )
    LOG.info("Compared %d methods on %d sites", len(results), len(hours))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--texture", action="store_true")
    args = parser.parse_args()
    score(args.folder, args.texture)
