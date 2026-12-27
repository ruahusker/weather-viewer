"""Match frozen 2025 ingredient cache and forecast air, then inspect residuals."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_moisture import column_change as change
from scripts.fart_moisture import distribution_dev as dev
from scripts.fart_moisture import samples
from scripts.fart_moisture.diagnostics import SUBSET
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
CACHE = "fe001934273a2eab866abba66739fc108797b16780f6729886d35b4fea097cea"
NAMES = (
    "hour",
    "lead",
    "n",
    "p20",
    "q20",
    "p35",
    "y20",
    "y35",
    "pop",
    "amount",
    "rh700",
    "omega700",
    "p05",
    "y05",
    *change.NAMES,
)


def pairs(base: Path):
    source = base / "dev-00-01"
    folder = base / "dry2"
    meta = json.loads((folder / "index.json").read_bytes())
    if (
        sha(source / "index.json") != CACHE
        or sha(Path(change.__file__)) != meta["code"]
        or meta["names"] != list(change.NAMES)
    ):
        raise ValueError("Different trial input")
    n = 0
    weather = iter(dev.cases(source))
    for name, digest in sorted(meta["files"].items()):
        path = folder / name
        if sha(path) != digest:
            raise ValueError("Damaged pressure diagnostic")
        with np.load(path, allow_pickle=False) as f:
            site, valid, lead, state = [
                f[k] for k in ["site", "valid", "lead", "state"]
            ]
        for i, t in enumerate(valid):
            row = next(weather)
            if (row["name"], row["valid"], row["lead"]) != (site[i], t, lead[i]):
                raise ValueError("Mismatched records")
            yield row, state[i].astype("f")
            n += 1
    if n != 8230 or next(weather, None) is not None:
        raise ValueError("Unpaired records")


def summary(base: Path, path: Path) -> None:
    data = []
    for i, (row, fields) in enumerate(pairs(base)):
        y, n = samples.aggregate(row["observed"])
        p = row["forecast"][1].astype("f")
        ok = n > 0
        if np.any(ok & ~row["coarse"]) or np.any((fields[..., 9] <= 0) & ok):
            raise ValueError("Unexpected station geometry")
        z = row["wx"][SUBSET].astype("f")
        values = np.stack(
            [np.full(len(n[ok]), row[k], "f") for k in ("valid", "lead")]
            + [
                x[ok]
                for x in [
                    n,
                    p[..., 1],
                    p[..., 5],
                    p[..., 2],
                    y[..., 1],
                    y[..., 2],
                    z[..., 0],
                    z[..., 1],
                    z[..., 3],
                    z[..., 4],
                    p[..., 0],
                    y[..., 0],
                ]
            ],
            axis=-1,
        )
        data.append(np.column_stack([values, fields[ok]]))
        if (i + 1) % 1500 == 0:
            LOG.info("%s development cases", i + 1)
    a = np.concatenate(data)
    if a.shape[1] != len(NAMES):
        raise ValueError("Wrong predictor set")
    np.save(path, a, allow_pickle=False)
    LOG.info("%s locations cached", len(a))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(1)
    summary(a.folder, a.output)
