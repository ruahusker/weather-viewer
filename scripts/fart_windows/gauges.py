"""Local event frequencies and paired ASOS gauge labels, separated by year.

Climatology never reads the verification years. No forecasts are fit here.
Every target requires a report in every constituent hour. Coverages are for
verification only and cannot appear in the time-of-issue predictors.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import records
from scripts.fart_agent import files as f
from scripts.fart_windows import extract as ex

LOG = logging.getLogger(__name__)
WIDTHS = (1, 3, 6, 12)
TRAIN = tuple(range(2015, 2025))
LABEL_PINS = {
    2025: "93f2dce5922e1c6c2d0fc10dbc5bf4826937742a3a5d1c7a605466a8702b8eea",
    2026: "3fc0eb42a2952ce5bf056b21f5cef221c93f300cf454b1b21ff754b53ab60684",
}


def start(year: int) -> int:
    return int(np.datetime64(str(year) + "-01-01T00", "h").astype("int64"))


def buckets(times: np.ndarray) -> tuple:
    month = times.astype("datetime64[h]").astype("datetime64[M]").astype("int64") % 12
    return month, times % 24


def wet(inches: np.ndarray) -> np.ndarray:
    """Convert the archive's half-precision hundredths before thresholding."""
    if np.isinf(inches).any() or np.any((inches < 0) | (inches > 8)):
        raise ValueError("Invalid hourly rain")
    return np.where(
        np.isfinite(inches), np.round(inches.astype("d"), 2) >= 0.01, np.nan
    ).astype("f")


def source(year: int, ids: np.ndarray) -> tuple:
    p = records.PROCESSED / f"surface-{year}.npy"
    data = np.load(p, mmap_mode="r", allow_pickle=False)
    if data.shape != (
        start(year + 1) - start(year) + 1,
        len(records.catalog()["surface"]),
        16,
    ):
        raise ValueError("Station archive shape")
    # Annual packs also include the 00 UTC endpoint of the following year.
    # Do not borrow that hour for the preceding year or count it twice.
    data = data[:-1]
    sig = f.hash_file(p.resolve(strict=True))
    usable = records.gauge_targets(data, start(year))[:, ids]
    raw = data[:, ids, 8]
    if f.hash_file(p.resolve(strict=True)) != sig:
        raise ValueError("Station archive changed")
    return sig, wet(raw), usable


def count_windows(y: np.ndarray, t0: int, step: int) -> tuple:
    """Count complete windows ending in each month, UTC hour and station."""
    if (
        y.ndim != 2
        or step not in WIDTHS
        or (np.isfinite(y) & (y != 0) & (y != 1)).any()
        or np.isinf(y).any()
    ):
        raise ValueError("Check array and window")
    a = np.pad(np.cumsum(~np.isfinite(y), axis=0, dtype="int32"), ((1, 0), (0, 0)))
    b = np.pad(np.cumsum(y == 1, axis=0, dtype="int32"), ((1, 0), (0, 0)))
    ready = a[step:] == a[:-step]
    hit = ready & (b[step:] > b[:-step])
    result = np.zeros((2, 12, 24, y.shape[1]), dtype="int32")
    keys = buckets(np.arange(t0 + step - 1, t0 + len(y)))
    np.add.at(result[0], keys, ready)
    np.add.at(result[1], keys, hit)
    return result


def frequency(counts: np.ndarray) -> np.ndarray:
    pop, yes = counts.astype("d")
    if (
        counts.ndim != 4
        or counts.shape[:3] != (2, 12, 24)
        or (yes < 0).any()
        or np.any(yes > pop)
    ):
        raise ValueError("Bad count layout")
    if (pop.sum((1, 2)) <= 0).any():
        raise ValueError("No measured baseline for a month")
    network = yes.sum((1, 2), keepdims=True) / pop.sum((1, 2), keepdims=True)
    local = (yes.sum(1, keepdims=True) + 120 * network) / (
        pop.sum(1, keepdims=True) + 120
    )
    return (yes + 60 * local) / (pop + 60)


def climate(root: Path) -> str:
    roster = ex.sites(root)
    ids = np.array(roster["station_ids"])
    mask = np.array(roster["gauges"], bool)
    src = {}
    agg = np.zeros((len(WIDTHS), 2, 12, 24, len(ids)), dtype="int32")
    for year in TRAIN:
        sig, y, ok = source(year, ids)
        src[str(year)] = sig
        x = np.where(ok & mask[None], y, np.nan)
        for i, width in enumerate(WIDTHS):
            agg[i] += count_windows(x, start(year), width)
        LOG.info("Gauge history %d", year)
    probs = np.stack([frequency(v) for v in agg])
    home = ex.home(root)
    sig = f.arrays(
        home / "climate.npz",
        {"rate": probs, "counts": agg, "widths": np.array(WIDTHS), "ids": ids},
    )
    return f.record(
        home / "climate.json",
        {
            "file": sig,
            "roster": ex.ROSTER,
            "sources": src,
            "first": min(TRAIN),
            "through": max(TRAIN),
            "columns": records.GAUGE_QC,
            "eligible": int(mask.sum()),
            "n": agg[:, 0].sum(axis=(1, 2, 3)).tolist(),
            "observed": agg[:, 1].sum(axis=(1, 2, 3)).tolist(),
            "code": f.hash_file(Path(__file__)),
        },
    )


def forecasts(root: Path, year: int) -> dict:
    folder = ex.home(root) / str(year)
    rec = f.check(folder / "forecasts.json", LABEL_PINS[year])
    p = folder / "forecasts.npz"
    if (
        rec["year"] != year
        or rec["source"] != f.hash_file(Path(ex.__file__))
        or rec["file"] != f.hash_file(p)
        or rec["roster"] != ex.ROSTER
        or rec["drivers"] != ex.DRIVERS
    ):
        raise ValueError("Unrecognized forecast")
    with np.load(p, allow_pickle=False) as z:
        values = dict(z)
    r = ex.sites(root)
    if (
        not np.array_equal(values["issues"], ex.dates(year, r))
        or not np.array_equal(values["ids"], r["station_ids"])
        or not np.array_equal(values["gauges"], r["gauges"])
    ):
        raise ValueError("Calendar or sites changed")
    return values


def labels(root: Path, year: int) -> str:
    z = forecasts(root, year)
    sig, y, ok = source(year, z["ids"])
    offsets = z["issues"] - start(year)
    if (
        offsets.min() < 0
        or offsets.max() + 60 >= len(y)
        or not np.array_equal(y[offsets], wet(z["launch"]), equal_nan=True)
    ):
        raise ValueError("Gauge issue mismatch")
    times = offsets[:, None] + np.arange(1, 61)
    truth = np.where(ok[times] & z["gauges"][None, None], y[times], np.nan)
    folder = ex.home(root) / str(year)
    table = f.arrays(
        folder / "labels.npz", {"y": truth, "issue": z["issues"], "ids": z["ids"]}
    )
    return f.record(
        folder / "labels.json",
        {
            "forecast": LABEL_PINS[year],
            "original": sig,
            "file": table,
            "year": year,
            "qc": records.GAUGE_QC,
            "code": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=("climate", "2025", "2026"))
    args = p.parse_args()
    value = (
        climate(args.root)
        if args.action == "climate"
        else labels(args.root, int(args.action))
    )
    LOG.info("Observation check %s", value)
