"""A single correction at the first eligible balloon time, with linear shoulders.

Use only observations received by the issue time. The one selected ATMS
correction is fixed for the entire issue, with no switching among swaths
between frames. Keep F00 unchanged, preserve the exact validating lead and
end the contribution by the next sounding time or F17, whichever comes first.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains.grids import Reader
from scripts.fart_moisture import humidity_pilot as pilot
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.national import archive

LOG = logging.getLogger(__name__)


def timing(issue: int) -> int:
    return int((-issue - 2) % 12 + 2)


def scale(lead: int) -> np.ndarray:
    if not 2 <= lead <= 13:
        raise ValueError("Invalid first flight")
    begin = max(0, lead - 12)
    end = min(17, lead + 12)
    h = np.arange(18, dtype="f")
    return np.minimum((h - begin) / (lead - begin), (end - h) / (end - lead)).clip(
        0.0, 1.0
    )


def adjust(delta: np.ndarray, lead: int) -> np.ndarray:
    if (
        delta.shape != (16, 88, 2)
        or not np.isfinite(delta).all()
        or np.max(abs(delta)) > 5.001
    ):
        raise ValueError("Unknown correction")
    ramp = scale(lead)
    return delta[lead - 1] * ramp[1:-1, None, None]


def run(root: Path, stamp: str) -> None:
    saved = root / "humidity/live"
    station = saved / "projected" / (stamp + ".npz")
    dest = saved / "curve" / (stamp + ".npz")
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with (
        np.load(station, allow_pickle=False) as p,
        np.load(saved / station.name, allow_pickle=False) as d,
    ):
        lead = int(p["lead"])
        if (
            str(p["source"]) != sha(saved / station.name)
            or str(p["code"]) != sha(Path(pilot.__file__))
            or lead != timing(int(d["issue"]))
            or str(p["stamp"]) != stamp
        ):
            raise ValueError("Unknown flight")
        sites = pilot.live.sites()
        pixels = pilot.live.grid.indices()[sites["rows"], sites["cols"]]
        rd = Reader(root / "issued", stamp)
        g, u, w = pilot.station_profiles(rd, pixels)
        corrected = adjust(d["delta"], lead)
        hum, dew, eligible = pilot.change(g, u, w, corrected)
        for name, x in (("humidity", hum), ("dew", dew)):
            np.testing.assert_array_equal(x[lead], p[name][lead])
            np.testing.assert_array_equal(x[..., 0], p[name][..., 0])
            for h in (0, 17):
                np.testing.assert_array_equal(x[h, :, 0], x[h, :, 2])
        np.testing.assert_array_equal(eligible, p["eligible"])
        archive(
            dest,
            stamp=stamp,
            source=sha(station),
            lead=lead,
            code=sha(Path(__file__)),
            humidity=hum,
            dew=dew,
            eligible=eligible,
        )
    LOG.info(
        "%s F%02d matched, largest hourly adjustment %.2f C",
        stamp,
        lead,
        abs(np.diff(dew[..., 2] - dew[..., 0], axis=0)).max(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamps", nargs="+")
    a = p.parse_args()
    for stamp in a.stamps:
        run(a.root, stamp)
