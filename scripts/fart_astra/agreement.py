"""Read-only contingency analysis of radar disagreements in the 30-date archive.

Three simultaneous predictions and the verifying observation form a four-way
table. No forecasts are combined, fitted or fed to another prediction.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_astra import archive, report, verify
from scripts.fart_astra import runner as r

LOG = logging.getLogger(__name__)
CUTS = (5, 20, 35, 45)
FLAGS = np.stack(np.unravel_index(np.arange(16), (2, 2, 2, 2))).astype(bool)
OBS, BASE, AUTO, ACT = FLAGS
SPLITS = {
    "neither": ~BASE & ~ACT,
    "both": BASE & ACT,
    "fart_only": BASE & ~ACT,
    "astra_only": ~BASE & ACT,
    "added_by_decision": ~AUTO & ACT,
    "removed_by_decision": AUTO & ~ACT,
    "added_outside_fart": ~AUTO & ~BASE & ACT,
    "removed_outside_fart": AUTO & ~BASE & ~ACT,
    "fart_clear": ~BASE,
    "fart_echo": BASE,
}


def bins(actual: np.ndarray, fields: np.ndarray, d: int) -> np.ndarray:
    if d not in CUTS or fields.shape != (3, *actual.shape) or np.isinf(actual).any():
        raise ValueError("Bad archive block")
    keep = np.isfinite(actual)
    code = (actual[keep] >= d).astype("u1")
    for data in fields:
        selected = data[keep]
        if not np.isfinite(selected).all():
            raise ValueError("Unpaired forecast")
        code = (code << 1) | (selected >= d)
    return np.bincount(code, minlength=16)


def original(counts: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [counts.sum(), counts[OBS].sum(), counts[m].sum(), counts[OBS & m].sum()]
            for m in (BASE, AUTO, ACT)
        ]
    )


def measures(x: np.ndarray, flag: np.ndarray) -> dict:
    def total(f: np.ndarray) -> np.ndarray:
        return x[..., f].sum(-1)

    hit = total(flag & OBS)
    false = total(flag & ~OBS)
    return {
        "cells": hit + false,
        "events": hit,
        "clear": false,
        "confirmed_share": report.ratio(hit, hit + false),
        "share_of_all_events": report.ratio(hit, total(OBS)),
        "false_per_1000_clear": report.ratio(1000 * false, total(~OBS)),
    }


def split(x: np.ndarray) -> dict:
    if x.ndim != 2 or x.shape[1] != 16 or not len(x) or (x < 0).any():
        raise ValueError("Unexpected table")
    pooled = x.sum(0)
    base = original(pooled)
    samples = report.weights(len(x)) @ x
    rows = {}
    for name, flags in SPLITS.items():
        numbers = measures(pooled, flags)
        sample = measures(samples, flags)
        rows[name] = {
            "values": {k: report.finite(z) for k, z in numbers.items()},
            "intervals": {
                k: report.variation(z)
                for k, z in sample.items()
                if k not in ("cells", "events", "clear")
            },
        }
    for yes, name in ((False, "astra_only"), (True, "both")):
        if pooled[OBS & ACT & (BASE == yes)].sum() != rows[name]["values"]["events"]:
            raise ValueError("Partition error")
    for flag in (OBS, ~OBS):
        selections = ("neither", "both", "fart_only", "astra_only")
        if (
            sum(pooled[flag & SPLITS[k]].sum() for k in selections)
            != pooled[flag].sum()
        ):
            raise ValueError("Incomplete table")
    return {"counts": base.tolist(), "groups": rows}


def study(j: Path, pin: str) -> str:
    folder = j / "unified/qc/astra/batch"
    prior = r.read(folder / "report.json", pin)
    if prior["code"] != r.sha(Path(report.__file__)):
        raise ValueError("Wrong score report")
    records = {}
    for t in archive.CALENDAR:
        _, leads, y, fields, _ = verify.atlas(j, prior["forecasts"], t)
        row = {}
        for name in ("early", "late"):
            low, high = report.BANDS[name]
            select = np.flatnonzero((leads >= low) & (leads <= high))
            a, b = y[select], fields[:, select]
            row[name] = {str(d): bins(a, b, d).tolist() for d in CUTS}
        records[r.stamp(t)] = row
        LOG.info("Checked %s", r.stamp(t))
    out = {}
    for label in report.BANDS:
        out[label] = {}
        for d in map(str, CUTS):
            parts = ("early", "late") if label == "all" else (label,)
            array = np.array(
                [np.sum([q[p][d] for p in parts], 0) for q in records.values()]
            )
            result = split(array)
            if result["counts"] != prior["bands"][label]["thresholds"][d]["counts"]:
                raise ValueError("Previous radar result did not reproduce")
            out[label][d] = result
    return r.save(
        folder / "agreement.json",
        {
            "report": pin,
            "labels": ["observed", *verify.NAMES],
            "index": "8 * observed + 4 * r29a + 2 * auto + operator",
            "dates": records,
            "bands": out,
            "draws": report.DRAWS,
            "seed": report.SEED,
            "source": r.sha(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("pin")
    LOG.info("Agreements %s", study(**vars(p.parse_args())))
