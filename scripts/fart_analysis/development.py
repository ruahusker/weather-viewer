"""Load 2025 radar patches once. No training or confirmation dates enter this cache."""

from __future__ import annotations

import argparse
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.fart_analysis import ingredients as inputs
from scripts.fart_analysis import resolution as mesh
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import following_verify as radar

LOG = logging.getLogger(__name__)


def run(root: Path, expected: str) -> None:
    dev = inputs.records(root, 2025)
    src = dev / "responses.json"
    if digest(src) != expected:
        raise ValueError("Changed radar response set")
    report = inputs.read(src)
    observations = report["files"]
    out = dev / "labels"
    out.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(dict)
    for site, t, h, n in mesh.jobs(root, 2025):
        for j in range(h, h + n):
            v = t + j
            groups[site][v] = min(j, groups[site].get(v, 60))
    stamp = freeze(
        out / "design.json",
        {"plan": mesh.DEV, "observations": expected, "code": digest(Path(__file__))},
    )
    count = 0
    begin = time.monotonic()
    files = {}
    unique = set()
    for i, (site, leads) in enumerate(sorted(groups.items()), 1):
        times = []
        obs = []
        scans = []
        at = mesh.center(site)
        for v, start in sorted(leads.items()):
            key = f"{site}-{v}"
            entry = radar.observed(dev, site, v, at, start)
            if entry is None:
                if key in observations:
                    raise ValueError("Missing expected observation")
                continue
            sha, receipt, field = entry
            if observations[key] != receipt or sha in unique:
                raise ValueError("Mislabeled or repeated radar volume")
            unique.add(sha)
            times.append(v)
            obs.append(field)
            scans.append(sha)
        dest = out / f"{site}.npz"
        if not dest.exists():
            with dest.with_suffix(".part").open("wb") as f:
                np.savez(
                    f,
                    valid=times,
                    site=site,
                    at=at,
                    sha=scans,
                    truth=np.asarray(obs, dtype="f"),
                    identity=stamp,
                )
            dest.with_suffix(".part").replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            if (
                str(f["identity"]) != stamp
                or f["valid"].tolist() != times
                or f["sha"].tolist() != scans
                or not np.array_equal(f["truth"], obs, equal_nan=True)
            ):
                raise ValueError("Unexpected weather cache")
        files[site] = digest(dest)
        count += len(times)
        if i % 20 == 0 or i == len(groups):
            LOG.info(
                "%d/%d %d radar scans %.1fs",
                i,
                len(groups),
                count,
                time.monotonic() - begin,
            )
    if count != report["count"] or count != len(observations):
        raise ValueError("Unmatched radar inventory")
    LOG.info(
        "Measured development data %s",
        freeze(
            out / "receipt.json", {"identity": stamp, "files": files, "count": count}
        ),
    )


def read(root: Path) -> dict:
    folder = inputs.records(root, 2025) / "labels"
    rec = inputs.read(folder / "receipt.json")
    design = folder / "design.json"
    if digest(design) != rec["identity"] or inputs.read(design)["code"] != digest(
        Path(__file__)
    ):
        raise ValueError("Unexpected measurements")
    fields = {}
    for site, sha in rec["files"].items():
        file = folder / f"{site}.npz"
        if digest(file) != sha:
            raise ValueError("Cache digest")
        with np.load(file, allow_pickle=False) as f:
            if (
                tuple(f["at"]) != mesh.center(site)
                or str(f["identity"]) != rec["identity"]
                or str(f["site"]) != site
            ):
                raise ValueError("Different radar")
            for v, grid in zip(f["valid"], f["truth"], strict=True):
                fields[site, int(v)] = grid
    if len(fields) != rec["count"]:
        raise ValueError("Changed number of cases")
    return fields


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--observations", required=True)
    a = p.parse_args()
    run(a.root, a.observations)
