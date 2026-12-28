"""Secondary verification of the two direct forecasts against observed persistence.

Read numerical fields only after the original pair was scored. Reopen the exact
Level II composite used to initialize each run. Never execute forecast code.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from pipeline.plains import grids
from scripts.fart_agent import evaluate as metrics
from scripts.fart_agent import files as f
from scripts.fart_agent.national_evaluate import expand
from scripts.fart_astra import audit, observations, prospective, reference, score

LOG = logging.getLogger(__name__)
PAIR = ("r29a", "astra")
NAMES = (*PAIR, "hold")
BANDS = ((1, 3), (4, 6), (7, 12), (13, 35), (36, 60))


class Evidence:
    """Bind the issued files to the control and to later observations."""

    def __init__(self, lab: Path, report: Path, pin: str) -> None:
        home = report.parent
        self.score = f.check(report, pin)
        ref = f.check(home / "reference.json", self.score["control"])
        seal = f.check(home / "sealed.json", self.score["seal"])
        self.stamp = ref["issue"]
        if (
            self.stamp not in (audit.ISSUE, prospective.ISSUE)
            or self.stamp != seal["issue"]
            or ref["seal"] != self.score["seal"]
            or ref["release"] != reference.R29A
            or ref["same_echo_source_as"] != reference.R29
            or seal["delivery"] != f.hash_file(home / "sha256")
            or self.score["hours"] != len(self.score["sources"])
        ):
            raise ValueError("Inconsistent direct trial")
        if self.stamp == audit.ISSUE:
            if self.score["control"] != score.CONTROL:
                raise ValueError("Wrong replay")
            src = seal["obs"]
            packet = seal["input"]
        else:
            manifest = f.check(home / "manifest.json", seal["manifest"])
            if (
                manifest["delivery"] != seal["delivery"]
                or self.score["issue"] != self.stamp
            ):
                raise ValueError("Wrong prospective trial")
            src = manifest["inputs"]
            packet = manifest["packet"]
        launch = f.check(lab / "raw" / self.stamp / "receipt.json", src)
        if launch["stamp"] != self.stamp or launch["packet"] != packet:
            raise ValueError("Wrong launch observations")
        self.files = {
            name: sig
            for sig, name in (
                s.split("  ") for s in (home / "sha256").read_text().splitlines()
            )
        }
        self.folder = lab / "lab"
        self.at = datetime.strptime(self.stamp, observations.LEX).replace(tzinfo=UTC)
        self.radar = home.parents[1] / "handoff-20261228/radar"
        self.mask = grid.mask()
        self.obs0 = self.actual(self.at, launch["sources"])
        self.reader = grids.Reader(home / "reference", self.stamp)
        for p in (
            self.reader.folder / "index.json",
            self.reader.storage.path("reflectivity"),
        ):
            if f.hash_file(p) != ref["files"][p.name]:
                raise ValueError("Reference changed")

    def actual(self, at: datetime, sources: dict) -> np.ndarray:
        stamp = at.strftime(observations.LEX)
        path = self.radar / ("radar-" + stamp + ".npz")
        if f.hash_file(path) != sources[path.name]["sha256"]:
            raise ValueError("Unexpected observation")
        with np.load(path, allow_pickle=False) as z:
            if str(z["stamp"]) != stamp:
                raise ValueError("Observation time")
            return expand(self.mask, z["composite"])

    def fields(self, h: int) -> tuple[np.ndarray, dict]:
        if not 1 <= h <= min(60, self.score["hours"]):
            raise ValueError("Unpaired hour")
        source = self.score["sources"][h - 1]
        at = self.at + timedelta(hours=h)
        if source["time"] != at.isoformat():
            raise ValueError("Unexpected time")
        actual = self.actual(at, source["radar"])
        name = f"out/f{h:03}.npz"
        path = self.folder / name
        if f.hash_file(path) != self.files[name]:
            raise ValueError("Delivery changed")
        a = audit.take(path, self.mask, ["refl"])
        pair = {
            "r29a": expand(self.mask, self.reader._row("reflectivity", h), -32.0),
            "astra": expand(self.mask, a["refl"], -32.0),
        }
        return actual, pair


def transitions(first: np.ndarray, actual: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Count original state, observed state, predicted state in that order."""
    if (
        not first.shape == actual.shape == field.shape
        or first.ndim != 2
        or np.isinf(first).any()
        or np.isinf(actual).any()
        or not np.isfinite(field).all()
    ):
        raise ValueError("Bad transition pair")
    paired = np.isfinite(first) & np.isfinite(actual)
    code = (first >= 20) * 4 + (actual >= 20) * 2 + (field >= 20)
    return np.bincount(code[paired], minlength=8).reshape(2, 2, 2)


def describe(t: np.ndarray) -> dict:
    if t.shape != (2, 2, 2) or t.min() < 0:
        raise ValueError("Invalid transition cube")
    named = {}
    for k, start, end in (
        ("stayed_clear", 0, 0),
        ("became_wet", 0, 1),
        ("cleared", 1, 0),
        ("remained_wet", 1, 1),
    ):
        total = int(t[start, end].sum())
        pos = int(t[start, end, 1])
        named[k] = {
            "cells": total,
            "predicted": pos,
            "echo_fraction": metrics.divide(pos, total),
        }
    return named


def compare(first: np.ndarray, actual: np.ndarray, pair: dict) -> tuple:
    """Recount the main pair and use the same reduced support for all three."""
    if tuple(pair) != PAIR:
        raise ValueError("Wrong order")
    counts = np.stack([metrics.cells(actual, pair[k], 20) for k in PAIR])
    reduced = np.where(np.isfinite(first), actual, np.nan)
    cases = {**pair, "hold": np.where(np.isfinite(first), first, -32.0)}
    matched = np.stack([metrics.cells(reduced, cases[k], 20) for k in NAMES])
    cubes = np.stack([transitions(first, actual, cases[k]) for k in NAMES])
    if not np.array_equal(cubes.sum((1, 2, 3)), matched[:, 0]) or not np.array_equal(
        cubes[:, :, 1, 1].sum(1), matched[:, 3]
    ):
        raise ValueError("Transition and grid counts differ")
    return counts, matched, cubes


def block(counts: np.ndarray, matched: np.ndarray, cubes: np.ndarray) -> dict:
    main = {k: metrics.scores(c) for k, c in zip(PAIR, counts, strict=True)}
    equal = {k: metrics.scores(c) for k, c in zip(NAMES, matched, strict=True)}
    return {
        "all": main,
        "change": metrics.incremental(main["r29a"], main["astra"]),
        "overlap": equal,
        "transitions": {k: describe(c) for k, c in zip(NAMES, cubes, strict=True)},
    }


def run(lab: Path, report: Path, pin: str) -> str:
    ev = Evidence(lab, report, pin)
    last = min(int(ev.score["hours"]), 60)
    totals = []
    hourly = {}
    for h in range(1, last + 1):
        group = compare(ev.obs0, *ev.fields(h))
        exact = block(*group)
        if exact["all"] != ev.score["radar"]["refl"]["20"][str(h)]:
            raise ValueError(f"Different paired result at {h}")
        totals.append(group)
        hourly[str(h)] = exact
    bands = {}
    for i, j in BANDS:
        if i > last:
            break
        end = min(last, j)
        bands[f"{i}-{end}"] = block(
            *(np.sum(v, axis=0) for v in zip(*totals[i - 1 : end], strict=True))
        )
    return f.record(
        report.with_name("persistence-" + report.name),
        {
            "issue": ev.stamp,
            "scores": pin,
            "hourly": hourly,
            "bands": bands,
            "code": f.hash_file(Path(__file__)),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("pin")
    LOG.info("Persistence and transitions %s", run(**vars(parser.parse_args())))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
