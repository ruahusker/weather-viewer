"""Align FART's own observation-only surface estimates with radar cases.

Only access the issue in question and its initial and valid-hour columns.
The time interpolation uses two predictions from that same issue. It never
uses observations at or after the valid time, or an external model.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from .archive import catalog
from .coverage import HORIZON, NATIONAL, ROOT
from .interpolation import SURFACE_PROJECTION
from .network import FIELDS
from .records import coordinates
from .reforecast import HOURS, Replay
from .release import digest
from .storm_dates import schedule

LOG = logging.getLogger(__name__)


def build() -> None:
    if not NATIONAL or HORIZON != 60:
        raise ValueError("Use the historical national replay")
    repo = ROOT / "training"
    production = ROOT / "releases" / "fart-conus-v2a"
    original = repo / "strict18"
    design = schedule()
    sites = None
    weather = None
    manifests = []
    for directory, weights, stage in (
        (original / "replay", original, "train"),
        (repo / "blend" / "replay", production, "development"),
        (repo / "blend" / "test_replay", production, "test"),
    ):
        selection = stage == "development"
        data = Replay(directory, independent=not selection)
        m = data.meta
        networks = (
            ["best.pt"] if stage == "train" else [f"member-{i}.pt" for i in (1, 2, 3)]
        )
        if (
            m["projection"] != SURFACE_PROJECTION
            or m["selection"] != selection
            or [digest(weights / k) for k in networks] != m["members"]
            or any(
                digest(weights / (k + ".npz" if k == "calibration" else k + ".npy"))
                != m[k]
                for k in ("calibration", "terrain")
            )
        ):
            raise ValueError("Unrecognized FART weights in storm replay")
        if sites is None:
            sites = data.ids
            weather = np.full(
                (len(design), 2, len(sites), len(FIELDS)), np.nan, np.float16
            )
        if not np.array_equal(sites, data.ids):
            raise ValueError("Inconsistent stations")
        period = np.where(
            design[:, 0] < 20250101,
            "train",
            np.where(design[:, 0] < 20260101, "development", "test"),
        )
        chosen = period == stage
        if np.any(design[chosen, 1] < data.start) or np.any(
            design[chosen, 1:3].sum(1) >= data.end
        ):
            raise ValueError("Storm sample falls outside the assigned period")
        manifests.append(
            dict(
                stage=stage,
                **{
                    k: m[k]
                    for k in (
                        "inventory",
                        "start",
                        "end",
                        "selection",
                        "trained_until",
                        "members",
                        "calibration",
                        "terrain",
                        "projection",
                    )
                },
            )
        )
        for first, last, block in data.blocks():
            for i in np.flatnonzero(
                chosen & (design[:, 1] >= first) & (design[:, 1] < last)
            ):
                _day, issue, lead = design[i]
                idx = issue - first
                b = int(np.searchsorted(HOURS, lead))
                a = b - 1
                w = (lead - HOURS[a]) / (HOURS[b] - HOURS[a])
                weather[i, 0] = block[idx, 0]
                weather[i, 1] = (
                    block[idx, a].astype("f") * (1 - w) + block[idx, b].astype("f") * w
                )
        LOG.info("%s %d launches, %d stations", stage, int(chosen.sum()), len(sites))
    if not np.isfinite(weather).all():
        raise ValueError("Missing environmental features")
    dest = repo / "blend" / "storm-weather.npz"
    with dest.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(
            f,
            design=design,
            fields=FIELDS,
            ids=sites,
            meta=json.dumps(manifests),
            xyz=coordinates(catalog()["surface"])[sites],
            weather=weather,
        )
    dest.with_suffix(".tmp").replace(dest)
    LOG.info("FART storm sample archive %s %s", dest, digest(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    build()
