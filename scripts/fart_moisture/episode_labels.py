"""Prepare strictly paired 2025 observations for the motion experiment."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import following_inputs, samples, sequence_inputs
from scripts.fart_moisture.earlier_scans import roster
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)


def collect(root: Path, earlier: Path, dest: Path) -> None:
    wanted = roster(root / "main.json")
    pairs = {
        (name, j["valid"] - 1): (j, site)
        for name, rows in samples.plan(root, "dev").items()
        for j, site in rows
        if j["lead"] == 24
    }
    if set(wanted) != set(pairs):
        raise ValueError("Unexpected radar archive")
    if dest.exists():
        raise FileExistsError(dest)
    data = []
    for name, t in wanted:
        first = sequence_inputs.inspect(earlier, name, t)
        if first is None:
            LOG.warning("Missing scan %s %s", name, t)
            continue
        j, s = pairs[name, t]
        at = np.array(following_inputs.center(name))
        if (
            j["year"] != 2025
            or j["valid"] != t + 1
            or s["site"] != name
            or s["scan"] == first["scan"]
        ):
            raise ValueError("Wrong radar pair")
        old = {**j, "lead": 23, "valid": t}
        target = np.stack(
            [samples.observed(old, first, at), samples.observed(j, s, at)]
        )
        if not (np.isfinite(target[0]) & np.isfinite(target[1])).any():
            raise ValueError("Empty observed support")
        data.append(
            {
                "site": name,
                "valid": j["valid"],
                "at": at,
                "scans": [first["scan"], s["scan"]],
                "dbz": target,
            }
        )
    if len(data) < 1600:
        raise ValueError("Incomplete measurements")
    archive(
        dest,
        identity=json.dumps(
            {"calendar": sha(root / "main.json"), "code": sha(Path(__file__))}
        ),
        **{k: np.stack([r[k] for r in data]) for k in data[0]},
    )
    LOG.info("Saved %d matched radar pairs %s", len(data), sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("earlier", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    collect(a.root, a.earlier, a.dest)
