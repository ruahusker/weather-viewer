"""Post-decision accounting from scalar comparison counts, without weather grids.

Each cap assumes perfect placement within one radar footprint at one valid
time, with the number of predictions fixed. It is deliberately unattainable.
This reader writes only aggregate counts inside the comparison workspace.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_scorecard import daily, independent
from scripts.fart_scorecard import held_schedule as plan
from scripts.fart_scorecard.summary import cells, metrics

LOG = logging.getLogger(__name__)
ARMS = ("r29a", plan.NAME, "HRRR")


def partition(counts: np.ndarray) -> dict:
    """Input columns are observed, forecast and matched per site and time."""
    if (
        counts.ndim != 2
        or counts.shape[1] != 3
        or not len(counts)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts != np.floor(counts))
    ):
        raise ValueError("Expected complete integer counts")
    observed, forecast, hits = counts.astype("i8").T
    cap = np.minimum(observed, forecast)
    if (hits > cap).any():
        raise ValueError("More matches than opportunities")
    empty = np.where(forecast == 0, observed, 0)
    short = np.where(forecast > 0, observed - cap, 0)
    displaced = cap - hits
    surplus = forecast - cap
    if not (
        np.array_equal(empty + short + displaced, observed - hits)
        and np.array_equal(displaced + surplus, forecast - hits)
    ):
        raise ValueError("Incomplete miss partition")
    return {
        "site_hours": len(counts),
        "wet_site_hours": int((observed > 0).sum()),
        "empty_wet_site_hours": int(((forecast == 0) & (observed > 0)).sum()),
        "observed": int(observed.sum()),
        "forecast": int(forecast.sum()),
        "hit": int(hits.sum()),
        "miss": int((observed - hits).sum()),
        "false": int((forecast - hits).sum()),
        "empty": int(empty.sum()),
        "short": int(short.sum()),
        "unpaired": int(displaced.sum()),
        "surplus": int(surplus.sum()),
        "limit": int(cap.sum()),
    }


def analyze(data: dict, report: dict, keep: np.ndarray) -> dict:
    out = {}
    for start, end in daily.BANDS:
        name = f"F{start:02d}-{end:02d}"
        active = (
            keep
            & (data["lead"] >= start)
            & (data["lead"] <= end)
            & (data["support"][:, 1] > 0)
        )
        truth = data["scores"][active, :, tuple(metrics.LEVELS).index(20), 1:4]
        cores = data["objects"][
            active, :, cells.LEVELS.index(35), cells.RADII.index(24), :3
        ]
        if any(
            not np.array_equal(z[:, 0, k], z[:, j, k])
            for z, k in ((truth, 0), (cores, 1))
            for j in (1, 2)
        ):
            raise ValueError("Different radar targets across arms")
        rows = {}
        for j, key in enumerate(ARMS):
            cell = partition(truth[:, j])
            peak = partition(cores[:, j][:, [1, 0, 2]])
            p = report["HRRR minus " + (plan.NAME if j == 1 else "r29a")][name]
            index = int(j == 2)
            actual = p["thresholds"]["20"]["counts"]
            storms = p["cells35"]["24"]
            if (
                not cell["site_hours"] == peak["site_hours"] == p["cases"]
                or cell["observed"] != actual["observed_echo"][index]
                or cell["forecast"] != actual["predicted_echo"][index]
                or cell["hit"] != actual["hit"][index]
                or peak["observed"] != storms["observed"]
                or peak["forecast"] != storms["forecast"][index]
                or peak["hit"] != storms["hits"][index]
            ):
                raise ValueError("Unmatched published score")
            rows[key] = {"cells20": cell, "peaks35": peak}
        out[name] = rows
    return out


def run(path: Path, pin: str) -> str:
    year = 2026 if path.name == "independent" else 2025
    daily.root(path, year=year)
    report = daily.read(path / "summary.json", pin)
    rec = daily.read(path / "results.json", report["receipt"])
    proof = daily.read(path / "protocol.json", rec["protocol"])
    if proof["year"] != year or proof["program"] != digest(Path(daily.__file__)):
        raise ValueError("Different scorecard")
    if year == 2026:
        _, hours = independent.inputs(path, proof["export"])
        data = independent.aggregate(path, rec["files"], hours)
        rows = report["groups"]
        groups = {"main": np.ones_like(data["kept"]), "sensitivity": data["kept"]}
    else:
        exported, _ = daily.inputs(path, proof["export"])
        if set(exported["files"]) != set(rec["files"]):
            raise ValueError("Incomplete development calendar")
        data = daily.aggregate(path, rec["files"])
        rows = {"main": report["groups"]}
        groups = {"main": np.ones(len(data["lead"]), dtype=bool)}
    results = {k: analyze(data, rows[k], v) for k, v in groups.items()}
    return freeze(
        path / "misses.json",
        {
            "year": year,
            "report": pin,
            "source": digest(Path(__file__)),
            "results": results,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("pin")
    LOG.info("Receipt %s", run(**vars(parser.parse_args())))
