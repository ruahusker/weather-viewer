"""Issue the existing three-hour chances at independent gauge coordinates.

Read station metadata alone from the first line of each annual file. All
hourly labels and verification remain on the other host.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import domain
from pipeline.plains.archive import ROOT
from scripts.fart_agent import files as f
from scripts.fart_moisture import points
from scripts.fart_windows import extract as ex
from scripts.fart_windows import fit, gauges, verify

LOG = logging.getLogger(__name__)


def inventory() -> list:
    seen = []
    for p in sorted((ROOT / "crn_archive").glob("CRNH0203-2026-*.txt")):
        with p.open("rb") as stream:
            station, _, _, _, _, _, lon, lat, *_ = stream.readline().split()
        pos = domain.pixel(float(lat), float(lon))
        if pos is not None:
            seen.append(
                {
                    "name": p.name,
                    "wban": station.decode().zfill(5),
                    "lat": float(lat),
                    "lon": float(lon),
                    "row": int(pos[0]),
                    "col": int(pos[1]),
                }
            )
    if len(seen) < 80 or len({v["wban"] for v in seen}) != len(seen):
        raise ValueError("Check ground reference network")
    return seen


def run(root: Path) -> str:
    w = ex.home(root)
    rule = f.check(w / "issued.json", verify.ISSUE)
    if rule["code"] != f.hash_file(Path(fit.__file__)):
        raise ValueError("Changed fit")
    prior = f.check(w / "2026/forecasts.json", gauges.LABEL_PINS[2026])
    if prior["source"] != f.hash_file(Path(ex.__file__)) or prior[
        "grid"
    ] != f.hash_file(Path(points.__file__)):
        raise ValueError("Forecast source changed")
    folder = w / "independent"
    folder.mkdir(exist_ok=True)
    roster = inventory()
    dates = ex.dates(2026, ex.sites(root))
    grid = points.SiteGrid(
        points.Weights(),
        {"rows": [p["row"] for p in roster], "cols": [p["col"] for p in roster]},
    )
    hourly = []
    for j in dates:
        t = int(j)
        src = prior["clocks"][str(t)]
        if f.hash_file(ex.drivers.archive(root, t)) != src["driver"] or (
            src["bridge"] and f.hash_file(root / "bridge" / f"{t}.npy") != src["bridge"]
        ):
            raise ValueError("Different reference")
        fields, _, _ = ex.predict(root, t, grid)
        hourly.append(fields[:, 0])
    p = np.stack(hourly).astype("f")
    low, high = fit.endpoints(p, 3)
    weights = rule["weights"]["3"]
    out = np.zeros_like(low)
    for a, b in fit.PARTS:
        coef = weights[fit.key(a, b)]["weight"]
        sl = np.s_[:, a // 3 : b // 3]
        out[sl] = low[sl] + coef * (high[sl] - low[sl])
    if out.shape != (30, 20, len(roster)) or not np.isfinite(out).all():
        raise ValueError("Bad coverage")
    pin = f.arrays(
        folder / "forecast.npz", {"issued": dates, "hourly": p, "chance": out}
    )
    return f.record(
        folder / "forecast.json",
        {
            "instruments": roster,
            "data": pin,
            "fit": verify.ISSUE,
            "drivers": gauges.LABEL_PINS[2026],
            "source": f.hash_file(Path(__file__)),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    LOG.info("Independent instruments %s", run(**vars(p.parse_args())))
