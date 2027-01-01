"""Audit actual pre-issue microwave coverage and buoy availability.

The land, range and water masks describe possible verification coverage at
issue, independent of observed weather and forecast skill. A comparison of
groups is descriptive. A sensor effect requires paired forecasts.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_analysis as analysis
from pipeline.plains import pacific_obs as marine
from pipeline.plains.archive import ROOT
from pipeline.plains.atms_v2_live import AGE_STEP, project_v2
from scripts.r38_atmos_archive import reports
from scripts.r38_verify import BANDS, EVENTS, FIELDS, summary
from scripts.r38_windows import CENTERS, OBS, at_launch, issue_hour, layout

LOG = logging.getLogger(__name__)


def coverage(mw: np.ndarray, lon: np.ndarray, lat: np.ndarray) -> dict:
    """Measure coverage of all five ATMS channels, with a valid pass clock."""
    if (
        mw.shape != (6, 240, 384)
        or mw.dtype != np.uint8
        or lon.shape != lat.shape
        or not lon.size
    ):
        raise ValueError("Invalid observation footprint")
    x, y = project_v2(lon, lat)
    if x.min() < 0 or y.min() < 0 or x.max() >= 384 or y.max() >= 240:
        raise ValueError("Out of domain")
    u = mw[:, y, x]
    ok = (u > 0).all(0)
    ages = u[5].astype(float) * AGE_STEP
    return {
        "n": int(ok.size),
        "covered": int(ok.sum()),
        "recent": int(((ages <= 4) & ok).sum()),
        "age_median": float(np.median(ages[ok])) if ok.any() else None,
    }


def sample(root: Path, year: int) -> dict:
    folder = root / "obs"
    rows = json.loads((folder / f"origins-{year}.json").read_text())
    with np.load(folder / f"moorings-{year}.npz") as m:
        obs = m["obs"]
        start = int(m["first"])
        if list(m["stations"]) != list(marine.SITES):
            raise ValueError("Invalid station geometry")
    if year >= 2023:
        with np.load(ROOT / "atms_v2" / f"atms_v2_{year}_6h.npz") as f:
            if not np.isclose(float(f["age_step"]), AGE_STEP):
                raise ValueError("Invalid microwave age convention")
            hours = f["hours"]
            data = f["data"]
    lon, lat, water = (z[OBS] for z in (layout()[2], layout()[3], layout()[6]))
    result = {}
    for row in rows:
        stamp = row["stamp"]
        issue = issue_hour(stamp)
        m = analysis.latest(reports(obs, start, issue), issue * 3600)
        mw = np.zeros((6, 240, 384), np.uint8)
        if year >= 2023:
            ix = int(np.searchsorted(hours, issue))
            if ix < len(hours) and hours[ix] == issue:
                mw = data[ix]
        radar = at_launch(root, stamp)
        distance = radar.distance[OBS]
        ok = (water > 0) & (distance >= 24) & (distance <= 135)
        sites = {}
        for i, k in enumerate(CENTERS):
            if ok[i].any():
                sites[k] = coverage(mw, lon[i][ok[i]], lat[i][ok[i]])
                sites[k]["radar_at_issue"] = bool(radar.times[1, i] > 0)
        result[stamp] = {
            "moored": len(m),
            "pressure": int(np.isfinite(m["p"]).sum()),
            "wind": int((np.isfinite(m["u"]) & np.isfinite(m["v"])).sum()),
            "sites": sites,
        }
    return result


def grouped(inputs: dict, archive: Path) -> dict:
    with np.load(archive) as a:
        if tuple(a["events"]) != EVENTS or tuple(a["fields"]) != FIELDS:
            raise ValueError("Different metrics")
        stamps = a["stamps"]
        scores = a["scores"]
    subset = np.full((len(stamps), len(CENTERS)), -1)
    for i, stamp in enumerate(stamps):
        for j, k in enumerate(CENTERS):
            z = inputs[stamp]["sites"].get(k)
            if z is None:
                if scores[i, :, j, :, :, 0].sum():
                    raise ValueError("Missing site retained for scoring")
                continue
            # Classify only from coverage at time of launch.
            subset[i, j] = (
                2 if z["recent"] >= 0.5 * z["n"] else (1 if z["covered"] else 0)
            )
    report = {}
    for g, name in enumerate(("uncovered", "partial_or_older", "recent_majority")):
        keep = subset == g
        a = (scores * keep[:, None, :, None, None, None]).sum(2)
        b = a[a[..., 0].sum((1, 2, 3)) > 0]
        if len(b):
            report[name] = {
                "starts": len(b),
                "site_starts": int(keep.sum()),
                **{
                    k: summary(b[:, lo - 1 : hi].sum(1))
                    for k, (lo, hi) in BANDS.items()
                },
            }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, default=2025, choices=range(2021, 2027))
    p.add_argument("--runs", nargs="*", default=[])
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    inputs = sample(opt.root, opt.year)
    file = opt.root / "obs" / f"coverage-{opt.year}.json"
    file.write_text(json.dumps(inputs, indent=1, allow_nan=False))
    sites = [z for row in inputs.values() for z in row["sites"].values()]
    LOG.info(
        "%d starts, %d site windows, %d without microwave, %d majority <=4h, median observations %.1f moorings",
        len(inputs),
        len(sites),
        sum(z["covered"] == 0 for z in sites),
        sum(z["recent"] >= 0.5 * z["n"] for z in sites),
        np.median([z["moored"] for z in inputs.values()]),
    )
    for name in opt.runs:
        dest = opt.root / "scores" / name / str(opt.year)
        report = grouped(inputs, dest / "scores.npz")
        (dest / "microwave.json").write_text(
            json.dumps(report, indent=1, allow_nan=False)
        )
        for k, s in report.items():
            LOG.info("%s %s %d %s", name, k, s["starts"], s["middle"]["20"]["fss33"])


if __name__ == "__main__":
    main()
