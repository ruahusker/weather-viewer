"""Select three fixed quantiles of the nearby-echo forecast on late 2025 leads.

Use just the longest eligible lead per site and radar time, as in the
geographic checks. For illustrations only require mixed weather. Include
all eligible weather in calibration and cross-check its aggregate scores.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import (
    development,
    ingredients,
    moist_anomaly,
    moist_context,
    moist_learn,
    moist_nearby,
)
from scripts.fart_analysis.calendar import digest, freeze

LOG = logging.getLogger(__name__)
QUANTILES = (10, 50, 90)


def extract(root: Path) -> None:
    path = root / "moist/context"
    folder = path / "examples"
    folder.mkdir(exist_ok=True)
    report = ingredients.read(path / "report.json")
    if (
        digest(path / "report.json") != moist_anomaly.CONTEXT
        or digest(path / "forecast.npz") != report["forecast"]
        or digest(path / "method.json") != report["method"]
        or digest(ingredients.records(root, 2025) / "labels/receipt.json")
        != moist_learn.OBS
    ):
        raise ValueError("Changed forecasts")
    radar = development.read(root)
    with np.load(path / "forecast.npz", allow_pickle=False) as d:
        if str(d["pin"]) != report["method"]:
            raise ValueError("Different forecast")
        site = d["site"]
        h = d["lead"]
        valid = d["valid"]
        p = d["p"][..., [1, 3], 0]
    keep = moist_context.unique(site, valid, h, h >= 36)
    yy = []
    pp = []
    example = []
    shifts = []
    for i in np.flatnonzero(keep):
        y = radar.get((str(site[i]), int(valid[i])))
        if y is None:
            continue
        measured = moist_nearby.event(y)
        ok = measured[..., 2].astype(bool)
        # Forecast disks must be complete at the patch edge.
        ok &= moist_nearby.sums(np.ones_like(y)) == moist_nearby.POINTS
        if not ok.any():
            continue
        obs = measured[ok, 0]
        forecasts = p[i][ok]
        pp.append(forecasts)
        yy.append(obs)
        mse = ((forecasts - obs[:, None]) ** 2).mean(0, dtype="d")
        if len(obs) >= 140 and 0.1 <= obs.mean() <= 0.9:
            example.append((i, y, measured[..., 0], ok, mse))
            shifts.append(mse[0] - mse[1])
    predicted = np.concatenate(pp)
    measured = np.concatenate(yy)
    totals = report["results"]["F36-60"]["once"]
    brier = ((predicted - measured[:, None]) ** 2).mean(0, dtype="d")
    expected = np.asarray(totals["brier"]["mean"])[[1, 3], 0]
    if (
        len(yy) != totals["maps"]
        or len(measured) != totals["centers"]
        or not np.allclose(brier, expected, rtol=1.0e-6, atol=1.0e-9)
        or len(example) < 50
    ):
        raise ValueError(
            f"Footprint changed {len(yy)} {len(measured)} {len(example)} {brier}"
        )
    rank = np.argsort(shifts, kind="stable")
    draws = rank[np.rint((len(rank) - 1) * np.array(QUANTILES) / 100).astype(int)]
    rows = []
    arrays = {}
    for j, index in zip(QUANTILES, draws, strict=True):
        i, y, target, ok, mse = example[index]
        rows.append(
            {
                "percentile": j,
                "site": str(site[i]),
                "lead": int(h[i]),
                "valid": int(valid[i]),
                "count": int(ok.sum()),
                "brier": mse.tolist(),
                "wet": float(target[ok].mean()),
            }
        )
        arrays.update(
            {f"obs{j}": y, f"event{j}": target, f"valid{j}": ok, f"p{j}": p[i]}
        )
    f = folder / "fields.npz"
    if not f.exists():
        with f.with_suffix(".part").open("wb") as tmp:
            np.savez_compressed(tmp, **arrays)
        f.with_suffix(".part").replace(f)
    with np.load(f, allow_pickle=False) as data:
        if any(
            not np.array_equal(data[k], v, equal_nan=True) for k, v in arrays.items()
        ):
            raise ValueError("Wrong example")
    LOG.info("Cases %s", rows)
    LOG.info(
        "Completed %s",
        freeze(
            folder / "report.json",
            {
                "parent": moist_anomaly.CONTEXT,
                "code": digest(Path(__file__)),
                "fields": digest(f),
                "columns": ["time_place_map", "with_probabilities"],
                "scans": len(yy),
                "eligible": len(example),
                "cases": rows,
                "brier": brier.tolist(),
                "centers": len(measured),
                "calibration": [
                    moist_nearby.reliability(measured, predicted[:, i])
                    for i in range(2)
                ],
            },
        ),
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    extract(parser.parse_args().root)
