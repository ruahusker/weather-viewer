"""Audit the sensitivity of 2025 development labels to native correlation filters.

No forecasts, training labels, original scores or scoring criteria are altered.
The current gate screen keeps unreported correlation and >=50 dBZ. Two stricter
screens preserve those exceptions. A third also excludes missing correlation
below 50. Low correlation alone does not identify the cause of a radar return.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from dataclasses import replace
from datetime import timedelta
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import requests

from pipeline.plains import storm_archive, volume
from scripts.fart_analysis import winds
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import storm_holdout
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, compare, scene_audit

LOG = logging.getLogger(__name__)
SCENES = "9b4d01fa0cc0064bfb75fc39c2cfc256440b075297b73e55913ea86bce999624"
SEED = "fart-2025-qc-1"
SCREENS = ((0.9, False), (0.95, False), (0.95, True))
SIZE = 48


def choose(rows: list[dict]) -> dict:
    groups = {k: [] for k in ("neither", "candidate_only", "reference", "quiet")}
    for r in rows:
        if not 36 <= r["lead"] <= 60:
            continue
        a, b = r["measured"][-1]
        if r["observed"] >= scene_audit.MINIMUM:
            k = "reference" if a else "candidate_only" if b else "neither"
        elif r["observed"] == 0 and a == 0 and b > 0:
            k = "quiet"
        else:
            continue
        groups[k].append(r)

    def order(r):
        return hashlib.sha256(
            f"{SEED}/{r['site']}/{r['issue']}/{r['lead']}".encode()
        ).hexdigest()

    return {
        k: {"total": len(v), "sample": sorted(v, key=order)[:SIZE]}
        for k, v in groups.items()
    }


class Replay:
    """Keep just the winning Archive II response until its native gates are rechecked."""

    def __init__(self, session: requests.Session):
        self.session = session
        self.last = None

    def get(self, url: str, **kwargs):
        r = self.session.get(url, **kwargs)
        if kwargs.get("stream"):
            self.last = r
        return r


def select(y: np.ndarray, at: tuple, scan: volume.SweepStack) -> np.ndarray:
    rows, cols, *_ = storm_archive.geometry()
    a, b = at
    i = rows[scan.ids] - a + 64
    j = cols[scan.ids] - b + 64
    mapping = np.full(y.shape, -1, int)
    ok = (i >= 0) & (j >= 0) & (i < 128) & (j < 128)
    mapping[i[ok], j[ok]] = np.flatnonzero(ok)
    idx = mapping[np.isfinite(y)]
    if (idx < 0).any() or not np.array_equal(
        storm_archive.echoes(scan)[idx, 0], y[np.isfinite(y)]
    ):
        raise ValueError("Changed radar at a scored cell")
    return idx


def screen(
    ref: np.ndarray, rho: np.ndarray, threshold: float, strict: bool
) -> np.ndarray:
    """Match native gate screening with the new floor at the original 250 m scale."""
    if ref.shape != rho.shape:
        raise ValueError("Moment shape mismatch")
    reject = (rho < threshold) | (strict & ~np.isfinite(rho))
    return np.where(reject & (ref < 50), volume.NO_ECHO, ref)


def copies(radar: Any, origin: volume.SweepStack) -> list:
    ids, dist, bearing = volume.local(origin.meta["lat"], origin.meta["lon"])
    levels = volume.tilts(radar)
    if not np.array_equal(ids, origin.ids) or len(levels) != len(origin.dbz):
        raise ValueError("Changed angles or beam centers")
    copies = [replace(origin, dbz=origin.dbz.copy()) for _ in SCREENS]
    scans = radar.scan_info()
    for k, i in enumerate(levels):
        az = radar.get_azimuth_angles([i])
        rows, _ = volume.rays(az, bearing)
        mask = np.isfinite(origin.dbz[k])
        if not mask.any():
            continue
        slant, _ = volume.beam(
            dist, radar.get_elevation_angles([i])[rows], origin.meta["z"]
        )
        ranges = radar.get_range(i, "REF")
        gates = np.rint((slant - ranges[0]) / (ranges[1] - ranges[0])).astype(int)
        n = min(len(ranges), int(gates.max()) + 4)
        near = np.clip(gates[mask, None] + np.arange(-2, 3), 0, n - 1)
        pos = (rows[mask, None], near)
        ref = radar.get_data("REF", n, [i])[pos].filled(volume.NO_ECHO).astype("f")
        rho = (
            radar.get_data("RHO", n, [i])[pos].astype("f").filled(np.nan)
            if "RHO" in scans[i]["moments"]
            else np.full_like(ref, np.nan)
        )
        base = screen(ref, rho, 0.78, False).max(axis=1)
        if not np.array_equal(base, origin.dbz[k, mask]):
            raise ValueError("Could not reproduce native maximum")
        for (cut, strict), new in zip(SCREENS, copies, strict=True):
            new.dbz[k, mask] = screen(ref, rho, cut, strict).max(axis=1)
    return copies


def inspect(row: dict, y: np.ndarray, at: tuple) -> dict:
    site = row["site"]
    stamp = storm_holdout.stamp(row["issue"] + row["lead"])
    if (
        stamp.year != 2025
        or not 36 <= row["lead"] <= 60
        or int((y >= 20).sum()) != row["observed"]
    ):
        raise ValueError("Wrong scene")
    session = Replay(winds.SESSION)
    scan = storm_archive.column(session, "K" + site, stamp, True)
    if scan is None or session.last is None:
        raise ValueError("Missing previously scored radar")
    idx = select(y, at, scan)
    data = session.last.content
    if hashlib.sha256(data).hexdigest() != scan.meta["sha256"]:
        raise ValueError("Changed raw radar")
    variants = []
    storm_archive.read(
        BytesIO(data),
        stamp + timedelta(minutes=10),
        velocity_data=False,
        reflectivity=lambda radar, meta: variants.extend(copies(radar, scan)),
    )
    records = []
    for v in (scan, *variants):
        x = storm_archive.echoes(v)[idx, 0]
        if not np.isfinite(x).all():
            raise ValueError("Changed measured coverage")
        hit = x >= 20
        if records and np.any(hit & ~(y[np.isfinite(y)] >= 20)):
            raise ValueError("Cannot add returns")
        beam = v.dbz[:, idx] >= 20
        records.append(
            {
                "dbz": {
                    str(k): int((x >= k).sum()) for k in (5, 15, 20, 25, 30, 35, 50)
                },
                "multiple": int(((beam.sum(0) >= 2) & hit).sum()),
                "near": int(((v.distance[idx] < 60000) & hit).sum()),
            }
        )
    return {"source": scan.meta, "cells": len(idx), "counts": records}


def run(root: Path, mode: str) -> str:
    doc = archive.read(root / "unified/scenes/fit.json", SCENES)
    if mode == "examples":
        groups = {"figure": {"total": 4, "sample": doc["examples"]}}
    elif mode == "sample":
        groups = choose(doc["rows"])
    else:
        raise ValueError("Unknown audit")
    home = root / "unified/qc" / mode
    home.mkdir(exist_ok=True, parents=True)
    rec = arrays.receipt(root, "fit", "outcomes", arrays.OUTCOMES["fit"])
    info = compare.Reference(root, "fit").info
    plan = freeze(
        home / "method.json",
        {
            "scenes": SCENES,
            "outcomes": arrays.OUTCOMES["fit"],
            "cases": groups,
            "seed": SEED,
            "cuts": [list(x) for x in SCREENS],
            "source": [
                digest(Path(x))
                for x in (__file__, volume.__file__, storm_archive.__file__)
            ],
        },
    )
    LOG.info(
        "Plan %s %s",
        plan,
        {k: (len(v["sample"]), v["total"]) for k, v in groups.items()},
    )
    paths = {}
    winds.initialize()
    cached = None
    for group, items in groups.items():
        for row in sorted(items["sample"], key=lambda x: x["issue"]):
            t, s, h = row["issue"], row["site"], row["lead"]
            key = f"{s}-{t + h}"
            if key in paths:
                raise ValueError("Duplicate audit observation")
            target = home / (key + ".json")
            if target.exists():
                item = archive.read(target)
                if item["plan"] != plan or item["row"] != row or item["group"] != group:
                    raise ValueError("Changed audit")
            else:
                if cached != t:
                    (sites, leads), y = arrays.read_file(
                        root / "unified/fit/outcomes", rec, t, "y"
                    )
                    cached = t
                (j,) = np.flatnonzero((sites == s) & (leads == h))
                results = inspect(row, y[j], info["centers"][s])
                freeze(target, {"plan": plan, "row": row, "group": group, **results})
                LOG.info(
                    "%s %d %s %s",
                    group,
                    len(paths) + 1,
                    key,
                    [a["dbz"]["20"] for a in results["counts"]],
                )
            paths[key] = digest(target)
    return freeze(home / "receipt.json", {"method": plan, "files": paths})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("mode", choices=("examples", "sample"))
    cfg = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    LOG.info("Polarimetric audit %s", run(cfg.root, cfg.mode))
