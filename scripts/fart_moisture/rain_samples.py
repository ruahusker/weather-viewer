"""Replay the hourly rain specialists on the original observation-only gauge cases.

Uses the archived FART station predictors from the liquid precipitation study.
These lack real-time sensor and local bias adjustments. Keep the station study
separate from paired verification of actual issued forecasts.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.conditions import QPFFastCompanion
from pipeline.plains.precip import PRIOR, Precipitation
from pipeline.plains.qpf_dist import THRESHOLDS, reconstruct_amount_v2
from scripts.fart_moisture.forecasts import BASE, check, sha

LOG = logging.getLogger(__name__)
BLOCK = 32768
LAYOUT = [
    ("valid", "<i4"),
    ("lead", "<i2"),
    ("gauge", "<f4"),
    ("pop", "<f4"),
    ("tenth", "<f4"),
    ("half", "<f4"),
    ("amount", "<f4"),
    ("wet_q", "<f4"),
    ("tenth_q", "<f4"),
    ("half_q", "<f4"),
    ("prior", "<f4"),
    ("expected", "<f4"),
    ("lower_sum", "<f4"),
]


def timestamp(year: int) -> int:
    return int(datetime(year, 1, 1, tzinfo=UTC).timestamp() // 3600)


def extract(source: Path, directory: Path, year: int) -> None:
    if year not in (2025, 2026):
        raise ValueError("Invalid gauge period")
    folder = source / "blend" / ("hydro" if year == 2025 else "test_hydro")
    meta = json.loads((folder / "cases.json").read_bytes())
    data = np.load(folder / "cases.npy", mmap_mode="r", allow_pickle=False)
    desc = meta["source"]
    if (
        desc["start"] < timestamp(year)
        or desc["end"] > timestamp(year + 1)
        or desc["trained_until"] > timestamp(2026)
        or not desc["gauge_qc"]
        or set(desc["gauge_qc"]) != {"routine-95-monthly-v1"}
        or meta["count"] != len(data)
    ):
        raise ValueError("Unexpected data archive")
    check(BASE)
    qdir = BASE.parent / "fart-qpf-fast-v1"
    qpf = QPFFastCompanion(qdir, check(qdir), {})
    rain = Precipitation.load(BASE / "precip.pt")
    np.testing.assert_allclose(THRESHOLDS[[0, 3, 6]], [0.01, 0.10, 0.50])
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / f"hourly-{year}.npy"
    if dest.exists():
        raise FileExistsError(dest)
    part = dest.with_suffix(".part")
    total = 0
    with part.open("wb") as stream:
        for i in range(0, len(data), BLOCK):
            segment = data[i : i + BLOCK]
            rows = segment[np.isfinite(segment["y"][:, 4])]
            if not len(rows):
                continue
            valid = rows["start"] + rows["lead"]
            x, prior = (rows[k].astype(np.float32) for k in ("x", "prior"))
            if (
                valid.min() < timestamp(year)
                or valid.max() >= timestamp(year + 1)
                or (rows["lead"] < 1).any()
                or (rows["lead"] > 60).any()
                or not np.array_equal(x[:, 25], rows["lead"])
            ):
                raise ValueError("Invalid lead or valid time")
            weather = np.zeros((len(x), 18), dtype=np.float32)
            weather[:, PRIOR] = prior
            wet, tails = rain.update(rows["lead"], weather, rain.predict(x, prior))
            dist, depth = qpf.student.predict_dist(x, prior)
            rate = reconstruct_amount_v2(
                dist, depth, qpf.soft_lo, qpf.soft_hi, qpf.scale_factor
            ).clip(0, 8)
            if i == 0:
                np.testing.assert_array_equal(rate, qpf.predict(x, prior))
            output = np.empty(len(rows), dtype=LAYOUT)
            for name, values in zip(
                output.dtype.names,
                (
                    valid,
                    rows["lead"],
                    rows["y"][:, 4],
                    wet[:, 10],
                    tails[:, 1],
                    tails[:, 2],
                    rate,
                    dist[:, 0],
                    dist[:, 3],
                    dist[:, 6],
                    (prior[:, 0] * prior[:, 4]).clip(0, 8),
                    wet[:, 10] * wet[:, 11],
                    reconstruct_amount_v2(dist, depth, 0.0, 0.0, 1.0),
                ),
                strict=True,
            ):
                if not np.isfinite(values).all() or np.min(values) < 0:
                    raise ValueError(f"Nonphysical {name}")
                output[name] = values
            output.tofile(stream)
            total += len(rows)
            if i % (32 * BLOCK) == 0:
                LOG.info("%d processed %s of %s", year, i + len(segment), len(data))
    raw = np.memmap(part, dtype=np.dtype(LAYOUT), mode="r")
    if len(raw) != total or not total:
        raise ValueError("Incorrect count")
    np.save(dest, raw, allow_pickle=False)
    del raw
    part.unlink()
    summary = {
        "period": year,
        "from": desc["start"],
        "through": desc["end"],
        "trained_until": desc["trained_until"],
        "total": total,
        "source": sha(folder / "cases.json"),
        "data": sha(dest),
    }
    dest.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    LOG.info("%s", summary)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("year", type=int, choices=(2025, 2026))
    args = parser.parse_args()
    torch.set_num_threads(1)
    extract(args.source, args.directory, args.year)
