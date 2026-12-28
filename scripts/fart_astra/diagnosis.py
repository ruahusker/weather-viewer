"""Recount the Astra archive and partition misses without fitting a correction."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_astra import archive, report, verify
from scripts.fart_astra import runner as r
from scripts.fart_storm.recount import windows

LOG = logging.getLogger(__name__)
KEYS = (
    "hit",
    "within_33km_box",
    "within_99km_box",
    "elsewhere_on_radar",
    "absent_on_radar",
)


def large(x: np.ndarray) -> np.ndarray:
    a = np.pad(x, ((17, 16), (17, 16))).cumsum(0, dtype="i4").cumsum(1, dtype="i4")
    return a[33:, 33:] + a[:-33, :-33] - a[33:, :-33] - a[:-33, 33:]


def recount(y: np.ndarray, x: np.ndarray) -> tuple:
    ok = np.isfinite(y)
    wet = ok & (y >= 20)
    support = windows(ok)
    centers = ok & (support >= 109)
    n = support[centers]
    first = windows(wet)[centers] / n
    measured = int(ok.sum())
    nwet = int(wet.sum())
    results = []
    parts = []
    for predicted in x:
        p = ok & (predicted >= 20)
        hit = int((p & wet).sum())
        count = int(p.sum())
        if count:
            spread = windows(p)
            second = spread[centers] / n
            cross = 2 * (first * second).sum()
            scale = (first**2 + second**2).sum()
            nearby = int((spread[wet] > 0).sum()) if nwet else 0
            middle = int((large(p)[wet] > 0).sum()) if nwet > nearby else nearby
            parts.append([hit, nearby - hit, middle - nearby, nwet - middle, 0])
        else:
            cross = 0.0
            scale = (first**2).sum()
            parts.append([0, 0, 0, 0, nwet])
        results.append([measured, nwet, count, hit, cross, scale])
    return np.array(results), np.array(parts)


def example(observed: np.ndarray) -> int:
    """One entire triple per issue. Rank only by observed event count at its center hour."""
    blocks = observed.reshape(-1, 3, 128, 128)
    all_three = np.isfinite(blocks).any((2, 3)).all(1)
    if not all_three.any():
        raise ValueError("Missing consecutive scans")
    weight = np.count_nonzero(blocks[:, 1] >= 20, axis=(1, 2))
    return int(np.argmax(np.where(all_three, weight, -1))) * 3


def verify_report(j: Path, pin: str) -> str:
    base = j / "unified/qc/astra/batch"
    records = r.read(base / "report.json", pin)
    if records["code"] != r.sha(Path(report.__file__)):
        raise ValueError("Different assessment")
    rows = {}
    frames = []
    for t in archive.CALENDAR:
        sites, leads, y, fields, _ = verify.atlas(j, records["forecasts"], t)
        primary = example(y)
        example_key = r.stamp(t)
        rows[example_key] = {
            "site": str(sites[primary]),
            "lead": int(leads[primary]),
            "scene": primary,
        }
        for i in np.flatnonzero(np.isfinite(y).any((1, 2))):
            stats, parts = recount(y[i], fields[:, i])
            if (parts < 0).any() or not np.array_equal(parts.sum(1), stats[:, 1]):
                raise ValueError("Unassigned observations")
            frames.append((t, leads[i], stats, parts))
        LOG.info("Counted %s", example_key)
    out = {}
    for label, (start, stop) in report.BANDS.items():
        sample = [x for x in frames if start <= x[1] <= stop]
        section = records["bands"][label]
        saved = section["thresholds"]["20"]
        counts = np.sum([x[2] for x in sample], axis=0)
        if len(sample) != section["frames"] or not np.array_equal(
            counts[:, :4], saved["counts"]
        ):
            raise ValueError("Different observations or predictions")
        skill = counts[:, 4] / counts[:, 5]
        prior = np.array([saved["values"][n]["fss33"] for n in verify.NAMES])
        if np.max(abs(skill - prior)) > 1.0e-7:
            raise ValueError("Area arithmetic did not reproduce")
        misses = np.stack([x[3] for x in sample])
        active = np.array([x[2][:, 1] > 0 for x in sample])
        has_forecast = np.array([x[2][:, 2] > 0 for x in sample])
        out[label] = {
            "cells": misses.sum(0).tolist(),
            "integer_fss": skill.tolist(),
            "wet_frames": int(active[:, 0].sum()),
            "blank_wet_frames": (active & ~has_forecast).sum(0).tolist(),
        }
    return r.save(
        base / "diagnosis.json",
        {
            "receipt": pin,
            "methods": verify.NAMES,
            "partition": KEYS,
            "counts": out,
            "examples": rows,
            "code": r.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("pin")
    LOG.info("Radar miss check %s", verify_report(**vars(p.parse_args())))
