"""Check the January 08 UTC storm against independent Pacific buoy observations.

Evaluation only. No saved reports or residuals are consumed by any forecast.
Use the end of each prior hourly bin, consistent with the buoy archive.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from pipeline.plains import buoys, grids
from pipeline.plains import pacific_obs as marine
from pipeline.plains.neural_atmos_v2 import NeuralAtmosV2Grid
from pipeline.plains.pacific_cloud import WEST
from pipeline.plains.physics_priors import MS_TO_MPH

LOG = logging.getLogger(__name__)
NOW = datetime(2027, 1, 1, 8, tzinfo=UTC)


def download(dest: Path, last: int) -> None:
    if not 1 <= last <= 18 or datetime.now(UTC) < NOW + timedelta(hours=last):
        raise ValueError("Need complete hours for verification")
    dest.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for site in marine.SITES:
            path = dest / f"{site}.csv"
            if path.is_file():
                continue
            try:
                time.sleep(0.25)
                r = session.get(buoys.BASE + f"5day2/{site}_5day.txt", timeout=(3, 6))
                r.raise_for_status()
                df = buoys.parse(r.content)
                selected = df[
                    (df.index > NOW) & (df.index <= NOW + timedelta(hours=last))
                ]
                if len(selected):
                    selected.sort_index().to_csv(path)
            except (ValueError, requests.RequestException) as err:
                LOG.warning("%s %s", site, err)


def vector_error(row: pd.Series, u0: float, v0: float) -> float | None:
    val = float(np.hypot(u0 - row.u, v0 - row.v))
    return val if np.isfinite(val) else None


def evaluate(
    root: Path, original: Path, dest: Path, last: int, column: str = "marine"
) -> list[dict]:
    with np.load(root / "case/gradA/domain.npz") as points:
        coords = np.stack([points["x"] * 90, points["y"] * 111], -1)
    with np.load(root / f"atmos/2027010108-{column}.npz") as model:
        if int(model["issue"]) * 3600 != NOW.timestamp():
            raise ValueError("Wrong time")
        state = model["state"].astype("f")
    lookup = cKDTree(coords)
    stations = {}
    for site, (lat, lon) in marine.SITES.items():
        path = dest / f"{site}.csv"
        if not path.is_file():
            continue
        distance, index = lookup.query([lon * 90, lat * 111])
        if distance > 5:
            continue
        x, y = NeuralAtmosV2Grid().project(np.array([lon]), np.array([lat]))
        pair = np.array([[y[0] - WEST[0].start], [x[0] - WEST[1].start]])
        df = pd.read_csv(path, index_col=0, parse_dates=[0])
        stations[site] = int(index), pair, df
    records = []
    for h in range(1, last + 1):
        end = NOW + timedelta(hours=h)
        with (
            np.load(original / f"candidate-f{h:02}.npz") as a,
            np.load(original / "r36c" / f"f{h:02}.npz") as v,
        ):
            old = grids.unpack("mslp", v["mslp"])
            new = a["p"]
            # Both archived map products use mph, the column and NDBC m/s.
            speed = grids.unpack("wind_speed", v["wind_speed"]) / MS_TO_MPH
            angle = np.deg2rad(grids.unpack("wind_speed_dir", v["wind_speed_dir"]))
            old_wind = (-speed * np.sin(angle), -speed * np.cos(angle))
            wind = a["u"] / MS_TO_MPH, a["v"] / MS_TO_MPH
        for site, (i, pair, df) in stations.items():
            if end not in df.index:
                continue
            row = df.loc[end]
            if not np.isfinite(row.PRES):
                continue
            p, u, v = [
                float(map_coordinates(state[h, k], pair, order=1)[0]) for k in (0, 3, 4)
            ]

            records.append(
                {
                    "hour": h,
                    "site": site,
                    "held_back": site in marine.BLIND,
                    "observed": float(row.PRES),
                    "r36c": float(old[i]),
                    "r37": float(new[i]),
                    "private_column": 1013.25 + p,
                    "wind_error": [
                        vector_error(row, old_wind[0][i], old_wind[1][i]),
                        vector_error(row, wind[0][i], wind[1][i]),
                        vector_error(row, u, v),
                    ],
                }
            )
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("--last", type=int, required=True, choices=range(1, 19))
    p.add_argument("--column", default="marine")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    dest = args.root / "evaluation" / f"ndbc-{args.last:02}"
    if not args.column.replace("-", "").isalnum():
        p.error("Invalid atmospheric column")
    path = dest / "report.json"
    if args.column == "marine":
        download(dest, args.last)
    else:
        if not path.is_file():
            raise ValueError("Prepare the common verification sample first")
        path = dest / f"report-{args.column}.json"
    data = evaluate(args.root, args.original, dest, args.last, args.column)
    path.write_text(json.dumps(data, indent=2, allow_nan=False))
    for key, rows in (
        ("all", data),
        ("withheld", [z for z in data if z["held_back"]]),
        ("California", [z for z in data if 31 <= marine.SITES[z["site"]][0] < 38]),
    ):
        if not rows:
            continue
        pressure = np.array(
            [
                [r[s] - r["observed"] for s in ("r36c", "r37", "private_column")]
                for r in rows
            ]
        )
        wind = np.array([r["wind_error"] for r in rows], float)
        LOG.info(
            "%s %d stations %d matched pressure MAE %s bias %s wind error %s",
            key,
            len({r["site"] for r in rows}),
            len(rows),
            np.abs(pressure).mean(0).round(2),
            pressure.mean(0).round(2),
            np.nanmean(wind, 0).round(2),
        )
    if not data:
        raise RuntimeError("No station matches")


if __name__ == "__main__":
    main()
