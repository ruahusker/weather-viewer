"""Integrate a finite subset of a registered physics batch on one Mac.

The original physics module supplies every forecast and the final full receipt.
Keep the same code, drivers, step sizes, projections and per-run worker count.
A subset receipt records provenance. It cannot stand in for a completed cohort.
"""

from __future__ import annotations

import argparse
import logging
import platform
import re
from pathlib import Path

import cv2
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases, physics

LOG = logging.getLogger(__name__)


def selection(info: dict, assigned: list[int], name: str) -> list[int]:
    """Indices are one-based positions in the fixed, seasonally mixed sequence."""
    order = cases.launches(info)
    if (
        not re.fullmatch("m[15]-[0-9a-z-]{1,32}", name)
        or len(set(assigned)) != len(assigned)
        or not assigned
        or min(assigned) < 1
        or max(assigned) > len(order)
    ):
        raise ValueError("Need distinct registered positions and a machine tag")
    return [order[i - 1] for i in assigned]


def run(root: Path, group: str, plan: str, tag: str, positions: list[int]) -> None:
    info = cases.load(root, group, plan)
    method, meta = archive.index(root, info, plan, "physics")
    if meta["workers"] != 8 or digest(root / "drivers.json") != physics.DRIVER:
        raise ValueError("Incompatible solver")
    work = selection(info, positions, tag)
    parent = root / "storm" / group
    folder = parent / "physics"
    if (folder / "receipt.json").exists():
        raise ValueError("Cohort already sealed")
    dest = parent / "portions"
    dest.mkdir(exist_ok=True, parents=True)
    evidence = freeze(
        dest / f"{tag}-selection.json",
        {
            "name": tag,
            "source": digest(Path(__file__)),
            "plan": plan,
            "method": method,
            "positions": positions,
            "launches": work,
            "platform": platform.machine(),
            "runtime": platform.python_version(),
        },
    )
    lib = physics.moist.compile_model(root / "moist/bin")
    weights = physics.env.Weights()
    files = {}
    for i, t in enumerate(work, 1):
        row = physics.process(
            root, folder, t, info, method, lib, weights, meta["workers"]
        )
        _, sha, _ = archive.check(root, info, plan, t, "physics")
        files[str(t)] = sha
        LOG.info(
            "%s %d/%d, position %d, issue %d, %.1fs, %.1f MB, step %d",
            tag,
            i,
            len(work),
            positions[i - 1],
            t,
            row["seconds"],
            row["bytes"] / 1e6,
            row["step"],
        )
    LOG.info(
        "Portion %s",
        freeze(dest / f"{tag}.json", {"assignment": evidence, "files": files}),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("fit", "extra", "reserve"))
    p.add_argument("--plan", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--positions", nargs="+", type=int, required=True)
    a = p.parse_args()
    run(a.root, a.group, a.plan, a.tag, a.positions)
