"""Distinguish a widespread forecast pressure error from an isolated local error.

Check the station ledger beside fixed historical replays. The latter cover more
weather but exclude the public run's short-term on-line adjustments. Count each
valid hour once per lead. Treat clusters of nearby valid times as one event.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from pipeline.plains import feedback as f
from pipeline.plains.archive import catalog
from pipeline.plains.observations import hour, instant
from pipeline.plains.records import target_ids
from scripts.fart_moisture.barometer_samples import read, reports
from scripts.fart_moisture.feedback_audit import BASE

LOG = logging.getLogger(__name__)
LEADS = (24, 36, 48, 60)


def regions(ids: np.ndarray) -> dict[str, np.ndarray]:
    sites = catalog()["surface"]
    loc = np.array([[sites[i][k] for k in ("lon", "lat", "z")] for i in ids])
    lon, lat, z = loc.T
    return {
        "all": np.ones(len(ids), bool),
        "west": lon < -105.0,
        "central": (lon >= -105.0) & (lon < -90.0),
        "east": lon >= -90.0,
        "north": lat >= 40.0,
        "high": z >= 1200.0,
    }


def events(valid: np.ndarray, err: np.ndarray) -> dict:
    if err.ndim != 2 or len(err) != len(valid) or len(np.unique(valid)) != len(valid):
        raise ValueError("Expected one error matrix per valid hour")
    ok = np.isfinite(err)
    count = ok.sum(1)
    use = (count >= 10) & (count >= 0.2 * err.shape[1])
    if not use.any():
        return {}
    data = err[use].astype("d")
    mean = np.nanmean(data, axis=1)
    anomaly = data - mean[:, None]
    worst = int(np.argmin(mean))
    t = valid[use]
    return {
        "hours": int(use.sum()),
        "n": int(count[use].sum()),
        "bias": float(np.nanmean(data)),
        "mae": float(np.nanmean(abs(data))),
        "rms": float(np.sqrt(np.nanmean(data**2))),
        "hour_bias": float(mean.mean()),
        "sd_hour_bias": float(mean.std()),
        "mae_without_hour_bias": float(np.nanmean(abs(anomaly))),
        "broad_fraction_mse": float(1 - np.nansum(anomaly**2) / np.nansum(data**2))
        if np.any(data[ok[use]])
        else 0.0,
        "low_5hpa": int((mean <= -5).sum()),
        "high_5hpa": int((mean >= 5).sum()),
        "min": float(mean[worst]),
        "at": instant(int(t[worst])).isoformat(),
        "quantiles": np.quantile(mean, [0.025, 0.1, 0.5, 0.9, 0.975]).tolist(),
    }


def difference(
    raw: np.ndarray, y: np.ndarray, lead: np.ndarray, valid: np.ndarray, ids: np.ndarray
) -> dict:
    if (
        raw.shape != y.shape
        or raw.shape != (len(lead), len(ids))
        or lead.shape != valid.shape
    ):
        raise ValueError("Pressure layout mismatch")
    areas = regions(ids)
    return {
        str(h): {
            name: events(valid[lead == h], (raw[lead == h] - y[lead == h])[:, mask])
            for name, mask in areas.items()
        }
        for h in LEADS
        if np.any(lead == h)
    }


def ledger(stamp: str) -> dict:
    cutoff = hour(datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC))
    if cutoff > hour(datetime.now(UTC)) - 2:
        raise ValueError("Await settled reports")
    ids = target_ids(catalog()["surface"], in_state=True)
    cases = f.recent(cutoff, "fart-conus-v2a", ids, folder=BASE / "feedback")
    if cases is None or cases.published is None:
        raise ValueError("Missing active station records")
    due = cases.valid <= cutoff
    idx = f.LABELS.index("pressure")
    return difference(
        cases.published[..., idx][due],
        cases.actual[..., idx][due],
        np.broadcast_to(f.LEADS, due.shape)[due],
        cases.valid[due],
        ids,
    )


def historical(root: Path, year: int, receipt: str | None = None) -> dict:
    data = read(root, year, receipt)
    ids = data.ids[data.home]
    truth = reports(year, data.valid, ids)
    return difference(
        data.values[:, -1, :, 6][:, data.home],
        truth[..., 6],
        data.lead,
        data.valid,
        ids,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stamp")
    args = parser.parse_args()
    path = args.root / "pressure" / f"context-{args.stamp}.json"
    if path.exists():
        raise FileExistsError(path)
    report = {"through": args.stamp, "live": ledger(args.stamp)}
    for year in (2023, 2024, 2025):
        report[str(year)] = historical(args.root, year)
    path.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    LOG.info("Wrote %s", path)
