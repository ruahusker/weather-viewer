"""Render visual references for the replay page, separate from FART experiments.

Download only the composite reflectivity message, verify the run, forecast
lead and valid time, and emit display PNGs. No forecast, training, verification
or calibration code reads these files. Never save external GRIBs or values.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import eccodes as grib
import numpy as np
import requests
from scipy.spatial import cKDTree

from scripts.r38_loop import BBOX, Panel

LOG = logging.getLogger(__name__)
START = datetime(2027, 1, 1, 8, tzinfo=UTC)
SOURCES = {
    "hrrr": (
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{h:02}.grib2",
        1,
    ),
    "rrfs": (
        "https://noaa-rrfs-ops-pds.s3.amazonaws.com/rrfs.{run:%Y%m%d}/{run:%H}/rrfs.t{run:%H}z.2dfld.3km.f{h:03}.conus.grib2",
        6,
    ),
}


def image_bytes(client: requests.Session, url: str, run: datetime) -> bytes:
    ix = client.get(url + ".idx", timeout=(5, 12))
    ix.raise_for_status()
    first, second = ix.text.splitlines()[:2]
    if not first.startswith(f"1:0:d={run:%Y%m%d%H}:REFC:entire atmosphere"):
        raise ValueError("Unexpected reference index")
    size = int(second.split(":")[1])
    if not 50 < size < 10_000_000:
        raise ValueError("Invalid message length")
    with client.get(
        url, headers={"Range": f"bytes=0-{size - 1}"}, stream=True, timeout=(5, 20)
    ) as req:
        req.raise_for_status()
        if req.status_code != 206 or int(req.headers["Content-Length"]) != size:
            raise ValueError("Expected one byte range")
        raw = req.content
    if len(raw) != size or raw[:4] != b"GRIB" or raw[-4:] != b"7777":
        raise ValueError("Incomplete message")
    return raw


def check(msg, run: datetime, h: int) -> None:
    valid = run + timedelta(hours=h)
    controls = {
        "dataDate": int(run.strftime("%Y%m%d")),
        "dataTime": run.hour * 100,
        "validityDate": int(valid.strftime("%Y%m%d")),
        "validityTime": valid.hour * 100,
        "endStep": h,
    }
    if any(grib.codes_get_long(msg, key) != v for key, v in controls.items()):
        raise ValueError("Different forecast or valid time")
    if (
        grib.codes_get_long(msg, "discipline") != 0
        or grib.codes_get_long(msg, "parameterCategory") != 16
        # NCEP Table 4.2, discipline 0, category 16. RRFS uses the WMO
        # number and HRRR uses the local identifier for the same field.
        or grib.codes_get_long(msg, "parameterNumber") not in (5, 196)
    ):
        raise ValueError("Expected composite reflectivity")


def geometry(msg, panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    x = (grib.codes_get_array(msg, "longitudes") + 180) % 360 - 180
    y = grib.codes_get_array(msg, "latitudes")
    west, east, south, north = BBOX
    idx = np.flatnonzero(
        (x >= west - 0.2) & (x <= east + 0.2) & (y >= south - 0.2) & (y <= north + 0.2)
    )
    if len(idx) < 10000:
        raise ValueError("Insufficient reference coverage")
    r, i = cKDTree(np.c_[x[idx] * 91, y[idx] * 111]).query(
        np.c_[panel.lon.ravel() * 91, panel.lat.ravel() * 111]
    )
    return idx[i].reshape(panel.lon.shape), r.reshape(panel.lon.shape) < 2.6


def reference(
    model: str, start: datetime, h: int, *, previous: bool = False
) -> tuple[datetime, int, str]:
    """Choose an issue no later than FART's, then match valid time exactly."""
    if (
        start.utcoffset() != timedelta(0)
        or start.minute
        or start.second
        or start.microsecond
        or not 0 <= h <= 18
    ):
        raise ValueError("Expected an hourly UTC reference")
    base, interval = SOURCES[model]
    if previous and model != "rrfs":
        raise ValueError("Previous-cycle reference requires RRFS")
    offset = start.hour % interval
    if previous:
        offset += interval
    run = start - timedelta(hours=offset)
    return run, h + offset, base.format(run=run, h=h + offset)


def cached_picture(cache: Path, model: str, run: datetime, lead: int) -> bytes | None:
    """Read a matching visual reference from WX Viewer's separate GRIB cache."""
    folder = cache / model / run.strftime("%Y%m%d")
    pattern = {
        "hrrr": f"*hrrr.t{run:%H}z.wrfsfcf{lead:02}.grib2",
        "rrfs": f"rrfs_{run:%Y%m%d}_{run:%H}_f{lead:03}.grib2",
    }[model]
    for filename in sorted(folder.glob(pattern)):
        if filename.is_symlink() or not filename.is_file():
            continue
        try:
            with filename.open("rb") as stream:
                while (msg := grib.codes_grib_new_from_file(stream)) is not None:
                    try:
                        if grib.codes_get_long(msg, "parameterCategory") != 16:
                            continue
                        if grib.codes_get_long(msg, "parameterNumber") not in (5, 196):
                            continue
                        check(msg, run, lead)
                        return grib.codes_get_message(msg)
                    finally:
                        grib.codes_release(msg)
        except (FileNotFoundError, EOFError, grib.CodesInternalError):
            LOG.info("Visual reference still arriving or expired at %s", filename)
    return None


def render(
    dest: Path,
    model: str,
    last: int,
    *,
    start: datetime = START,
    cache: Path | None = None,
    previous: bool = False,
) -> None:
    if start != START:
        dest = dest / start.strftime("%Y%m%d%H")
    panel = Panel()
    signature = None
    dest.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        for h in range(last + 1):
            label = model + ("-previous" if previous else "")
            name = dest / f"{label}-{h:02}.png"
            if name.is_file():
                continue
            run, lead, url = reference(model, start, h, previous=previous)
            picture = cached_picture(cache, model, run, lead) if cache else None
            msg = grib.codes_new_from_message(picture or image_bytes(session, url, run))
            try:
                check(msg, run, lead)
                key = grib.codes_get_string(msg, "md5Section3")
                if signature != key:
                    coords, ok = geometry(msg, panel)
                    signature = key
                z = grib.codes_get_values(msg)[coords]
                good = ok & np.isfinite(z) & (z < 100) & (z >= -100)
                if grib.codes_get_long(msg, "bitmapPresent"):
                    good &= z != grib.codes_get_double(msg, "missingValue")
                picture = panel.reflectivity(z, good)
                tmp = name.with_suffix(".part.png")
                picture.save(tmp, compress_level=3)
                tmp.replace(name)
                LOG.info("%s F%02d valid %s", model, lead, start + timedelta(hours=h))
            finally:
                grib.codes_release(msg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--last", type=int, choices=range(19), default=18)
    p.add_argument("--models", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    p.add_argument("--stamp", default=START.strftime("%Y%m%d%H"))
    p.add_argument("--render-cache", type=Path, help="WX Viewer visual comparison only")
    p.add_argument(
        "--previous", action="store_true", help="Previous RRFS reference cycle"
    )
    args = p.parse_args()
    if args.previous and args.models != ["rrfs"]:
        p.error("Use --previous only with --models rrfs")
    logging.basicConfig(level=logging.INFO)
    for name in args.models:
        render(
            args.dest,
            name,
            args.last,
            start=datetime.strptime(args.stamp, "%Y%m%d%H").replace(tzinfo=UTC),
            cache=args.render_cache,
            previous=args.previous,
        )


if __name__ == "__main__":
    main()
