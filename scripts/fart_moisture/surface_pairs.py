"""Assemble forecast-only matrices first. Keep the observation join separate."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.archive import ROOT, catalog
from pipeline.plains.observations import PROCESSED, hour, instant
from pipeline.plains.products import union_probability
from pipeline.plains.records import gauge_targets
from scripts.fart_moisture.points import VERSION, digest, roster
from scripts.fart_moisture.samples import PLANS

LOG = logging.getLogger(__name__)
COLUMNS = (
    "temp",
    "dew",
    "u",
    "v",
    "speed",
    "peak",
    "mslp",
    "pop",
    "pop6",
    "thunder",
    "snow",
    "wind30",
    "qpf",
    "qpf6",
    "qpf12",
    "visibility",
    "sky",
    "low",
    "fog",
)
PROBS = ("pop", "pop6", "thunder", "snow", "wind30", "low", "fog")
AMOUNTS = ("qpf", "qpf6", "qpf12")


def projected(field: np.ndarray, hourly: np.ndarray) -> np.ndarray:
    """Recover the forecasted scalars using the public units except probability fractions."""
    if hourly.shape != (12, len(field), 3) or field.shape != (len(field), 18):
        raise ValueError("Wrong forecast series")
    rate = hourly[..., 0]
    if not np.array_equal(hourly[-1, :, 1], field[:, 10]):
        raise ValueError("Incorrect ending hour in precipitation history")
    six = union_probability(field[:, 17], hourly[-6:, :, 1])
    return np.column_stack(
        (
            field[:, :7],
            field[:, 10],
            six,
            field[:, [13, 12, 16]],
            rate[-1],
            rate[-6:].sum(0),
            rate.sum(0),
            field[:, [8, 7, 14, 15]],
        )
    ).astype("f")


def event(x: np.ndarray, cutoff: float = 0.01) -> np.ndarray:
    return np.where(np.isfinite(x), x >= cutoff, np.nan)


def observed(rows: np.ndarray, valid_gauge: np.ndarray) -> np.ndarray:
    """Targets ending at the last row. An absent hour invalidates its entire accumulation."""
    if (
        rows.ndim != 3
        or rows.shape[0] != 12
        or rows.shape[2] != 16
        or rows.shape[:2] != valid_gauge.shape
    ):
        raise ValueError("Wrong measurement series")
    f = rows[-1]
    r = np.where(valid_gauge, rows[:, :, 8], np.nan)
    six = r[-6:].sum(0)
    return np.column_stack(
        (
            f[:, :7],
            event(r[-1]),
            event(six),
            f[:, [15, 13]],
            event(f[:, 5], 30),
            r[-1],
            six,
            r.sum(0),
            f[:, [10, 9]],
            1 - event(f[:, 11], 1),
            1 - event(f[:, 10], 3),
        )
    ).astype("f")


class Observations:
    """Only open a year when it is explicitly requested for scoring or training."""

    def __init__(self, year: int, sites: np.ndarray) -> None:
        from datetime import UTC, datetime

        self.start = hour(datetime(year, 1, 1, tzinfo=UTC))
        self.sites = sites
        self.data = np.load(PROCESSED / f"surface-{year}.npy", mmap_mode="r")
        if self.data.shape[1:] != (len(catalog()["surface"]), 16):
            raise ValueError("Wrong station archive")
        self.gauge = gauge_targets(self.data, self.start)

    def at(self, valid: int) -> np.ndarray:
        end = valid - self.start + 1
        if end > len(self.data) or end < 12:
            raise ValueError("Target interval exceeds selected year")
        index = slice(end - 12, end)
        return observed(
            self.data[index, self.sites].astype("f"), self.gauge[index, self.sites]
        )


def confirm_reference(stations: list[dict], valid: np.ndarray) -> np.ndarray:
    """Read independent thermometers and gauges only for reporting on held-out forecasts."""
    from pipeline.plains.verify_reference import readings

    if not stations or any(
        instant(int(t)).year != 2026 for t in (valid.min(), valid.max())
    ):
        raise ValueError("No independent network")
    start, stop = int(valid.min()) - 11, int(valid.max()) + 1
    data = np.full((stop - start, len(stations), 2), np.nan, "f")
    for i, site in enumerate(stations):
        meta, times, obs = readings(ROOT / "crn_archive" / site["file"])
        if meta["wban"] != site["wban"] or any(
            abs(meta[k] - site[k]) > 0.05 for k in ("lat", "lon")
        ):
            raise ValueError("Reference position changed")
        ok = (times >= start) & (times < stop)
        if np.isfinite(obs[ok, 0]).sum() < 0.8 * (stop - start):
            continue
        data[times[ok] - start, i] = obs[ok]
    n = np.isfinite(data[..., 0]).any(0).sum()
    if n < 80:
        raise ValueError("Insufficient reference measurements")
    LOG.info("%d of %d USCRN reference stations", n, len(stations))
    idx = valid - start
    truth = np.full((len(valid), len(stations), len(COLUMNS)), np.nan, "f")
    truth[..., 0] = data[idx, :, 0]
    for j, h in enumerate((1, 6, 12)):
        a = np.sum(data[idx[:, None] - np.arange(h), :, 1], axis=1)
        truth[..., 12 + j] = a
        if h <= 6:
            truth[..., 7 + j] = event(a)
    return truth


def predictors(root: Path, split: str) -> Path:
    """Read no outcome arrays. The point files carry a network fingerprint."""
    folder = root / "points" / split
    meta = json.loads((folder / "network.json").read_bytes())
    if meta["version"] != VERSION:
        raise ValueError("Sampling version changed")
    fingerprint = digest(meta)
    jobs = roster(root, split)
    target = root / "matrices"
    target.mkdir(exist_ok=True)
    dest = target / f"{split}.npz"
    if dest.exists():
        raise FileExistsError(dest)
    inputs = {
        "pred": [],
        "previous": [],
        "field": [],
        "ground": [],
        "upper": [],
        "window": [],
    }
    for job in jobs:
        with np.load(folder / f"{job['key']}.npz", allow_pickle=False) as z:
            if str(z["fingerprint"]) != fingerprint or any(
                int(z[k]) != job[k] for k in ("issue", "lead", "valid")
            ):
                raise ValueError("Forecast timestamp or site mismatch")
            field, hourly = z["field"], z["hourly"]
            p = projected(field[-1], hourly)
            inputs["pred"].append(p)
            inputs["field"].append(field[-1])
            inputs["previous"].append(field[0])
            inputs["ground"].append(z["ground"])
            inputs["upper"].append(z["upper"][:, :, :5, :])
            inputs["window"].append(hourly)
    arrays = {k: np.stack(v) for k, v in inputs.items()}
    issue, valid, lead = (
        np.array([j[k] for j in jobs]) for k in ("issue", "valid", "lead")
    )
    with dest.with_suffix(".part").open("wb") as f:
        np.savez(
            f,
            issue=issue,
            valid=valid,
            lead=lead,
            meta=json.dumps(meta),
            columns=COLUMNS,
            **arrays,
        )
    dest.with_suffix(".part").replace(dest)
    LOG.info(
        "%s %s %d hours, %d releases",
        split,
        arrays["pred"].shape,
        len(set(valid)),
        len(set(issue)),
    )
    return dest


def labels(root: Path, split: str, include_reference: bool = False) -> np.ndarray:
    path = root / "matrices" / f"{split}.npz"
    with np.load(path, allow_pickle=False) as z:
        valid, issue, lead = z["valid"], z["issue"], z["lead"]
        meta = json.loads(str(z["meta"]))
        if tuple(z["columns"]) != COLUMNS or not np.array_equal(issue + lead, valid):
            raise ValueError("Mismatched forecast matrix")
    sites = np.array(meta["site_ids"], dtype=int)
    years = np.array([instant(int(t)).year for t in valid])
    if set(years) != set(PLANS[split][1]):
        raise ValueError("Invalid outcome years")
    collected = {}
    for year in sorted(set(years)):
        archive = Observations(int(year), sites)
        for t in np.unique(valid[years == year]):
            collected[int(t)] = archive.at(int(t))
        del archive
    truth = np.stack([collected[int(t)] for t in valid])
    if include_reference:
        if split not in ("test", "replication"):
            raise ValueError("Reference measurements are for validation only")
        truth = np.concatenate(
            (truth, confirm_reference(meta["reference"], valid)), axis=1
        )
    return truth


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=PLANS, nargs="+", required=True)
    args = parser.parse_args()
    for group in args.split:
        predictors(args.root, group)
