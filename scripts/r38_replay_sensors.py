"""Observed GOES-West and ATMS beside the California forecast replay.

Only observational files are opened. These pictures show measured brightness
temperatures. They are never read by the forecast or by the radar score.
A gray pixel represents absent or rejected observations. No carry-forward,
interpolation across passes, retrieval products or external forecasts.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from pipeline import atms
from pipeline.plains import pacific_imagery as geo
from scripts.r38_case_microwave import START
from scripts.r38_loop import BBOX, LAND, NODATA, Panel, rgb

LOG = logging.getLogger(__name__)
# Two window observations and a separate humidity channel. Channel 16 has
# a coarser antenna beam than 17–22. Every channel also gets its own flags.
CHANNELS = (16, 17, 18)
WIDTH_KM = (32, 16, 16)
GOES = {"ir": (0, 13, 15, -65), "wv": (1, 10, 0, -65)}
MICRO = {"mw88": (0, 200, 280), "mw165": (1, 185, 280), "mw183": (2, 205, 275)}
COLORS = [
    "#0c1a31",
    "#2e4473",
    "#477c98",
    "#70bfbc",
    "#d0ead3",
    "#feefb4",
    "#faac60",
    "#ef727f",
    "#f8f1fc",
]


def decode_channels(
    raw: np.ndarray, factors: np.ndarray, quality: list[np.ndarray]
) -> np.ndarray:
    """Keep independent SDR quality and fill masks for the registered beams."""
    if (
        raw.shape != (12, 96, 22)
        or factors.shape != (2,)
        or len(quality) != 3
        or any(f.shape != (12, 22) for f in quality)
    ):
        raise ValueError("Unexpected SDR layout")
    use = np.array(CHANNELS) - 1
    pixels = raw[:, :, use]
    t = pixels.astype("f") * factors[0] + factors[1]
    clean = np.logical_and.reduce([a[:, use] == 0 for a in quality])
    return np.where(
        (pixels < 65528) & (t > 65) & (t < 330) & clean[:, None, :], t, np.nan
    )


def beams(path: Path, source: atms.Source) -> np.ndarray | None:
    """Return observation time, location, angle and the three channels in K."""
    with h5py.File(path, "r") as f:
        geo_file = path.parent / Path(atms.file_string(f, "N_GEO_Ref")).name
        if not geo_file.is_file():
            return None
        pts = atms.decode(path, geo_file, source)
        l, r, b, t = BBOX
        ix = (pts[:, 2] >= b) & (pts[:, 2] <= t) & (pts[:, 3] >= l) & (pts[:, 3] <= r)
        if not ix.any():
            return None
        group = f["All_Data/ATMS-SDR_All"]
        quality = [group[f"QF{i}_ATMSSDR"][...] for i in (20, 21, 22)]
        values = decode_channels(
            group["BrightnessTemperature"][...],
            group["BrightnessTemperatureFactors"][...],
            quality,
        )
        js, ks = pts[ix, :2].astype(int).T
        np.testing.assert_allclose(values[js, ks, 2], pts[ix, 5], atol=0.001)
        # Granule start is UTC, rounded to tenths. Use beam clock differences
        # only, avoiding mission-specific epochs and TAI leap adjustments.
        ticks = group["BeamTime"][...].astype(np.int64)
        if ticks.shape != (12, 96) or np.any(np.diff(ticks.ravel()) <= 0):
            raise ValueError("Bad ATMS beam time")
        epoch = source.start.timestamp() + (ticks[js, ks] - ticks[0, 0]) * 1e-6
        if epoch.max() > source.end.timestamp() + 0.2:
            raise ValueError("Beam after granule")
        return np.column_stack([epoch, pts[ix, 2:5], values[js, ks]])


def collect(cache: Path, archive: Path) -> None:
    """Save the measured footprints separately from the rotating live cache."""
    archive.mkdir(exist_ok=True, parents=True)
    for day in (START, START + timedelta(days=1)):
        for sat in ("n20", "n21"):
            inventory = cache / f"{sat}-ATMS-SDR-{day:%Y%m%d}.json"
            if not inventory.exists():
                continue
            for record in json.loads(inventory.read_bytes()):
                source = atms.parse(sat, record)
                if not START < source.start < START + timedelta(hours=18, minutes=31):
                    continue
                file = cache / Path(source.path).name
                name = archive / (
                    sat + "-" + source.start.strftime("%Y%m%d%H%M%S") + ".npz"
                )
                if (
                    name.exists()
                    or not file.is_file()
                    or file.stat().st_size != source.size
                ):
                    continue
                points = beams(file, source)
                if points is None:
                    continue
                np.savez_compressed(
                    name,
                    satellite=sat,
                    key=source.path,
                    etag=source.etag,
                    available=source.available.timestamp(),
                    data=points,
                )
                LOG.info("%s %d measured beams", name.name, len(points))


def by_hour(archive: Path) -> dict:
    """Select the most complete swath within 30 minutes. Never blend or repeat."""
    groups = defaultdict(list)
    for p in sorted(archive.glob("n2?-*.npz")):
        with np.load(p) as f:
            a = f["data"]
            sat = str(f["satellite"])
            h = np.floor((a[:, 0] - START.timestamp()) / 3600 + 0.5).astype(int)
            for lead in np.unique(h):
                if 1 <= lead <= 18:
                    groups[(int(lead), sat)].append(a[h == lead])
    chosen = {}
    for (lead, sat), rows in groups.items():
        a = np.concatenate(rows)
        if np.ptp(a[:, 0]) > 480:
            raise ValueError("Two passes cannot be superimposed")
        if lead not in chosen or len(chosen[lead][1]) < len(a):
            chosen[lead] = (sat, a)
    return chosen


def color(x: np.ndarray, start: float, stop: float, land: np.ndarray) -> np.ndarray:
    """Darker colors represent warm GOES clouds or low microwave radiances."""
    pos = np.linspace(0, 1, len(COLORS))
    palette = np.array([rgb(c) for c in COLORS])
    frac = (x - start) / (stop - start)
    arr = np.stack(
        [np.interp(np.nan_to_num(frac), pos, tab) for tab in palette.T], axis=2
    ).astype("u1")
    arr[~np.isfinite(x)] = rgb(NODATA)
    arr[land] = rgb(LAND)
    return arr


def goes_frame(
    file: Path,
    tick: datetime,
    index: int,
    channel: int,
    row: np.ndarray,
    col: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Match the actual end of a complete, quality-screened scan before target."""
    with np.load(file) as f:
        end, ready = f["clocks"][index]
        if (
            not tick.timestamp() - 720 <= end <= ready <= tick.timestamp()
            or f["hours"].item() * 3600 != tick.timestamp()
            or f"C{channel:02}_G18_" not in str(f["keys"][index])
        ):
            raise ValueError("GOES observation time or band mismatch")
        raw = f["data"][index, row, col]
    t = geo.CODES[0] + (raw.astype("f") - 1) * geo.CODES[1] - 273.15
    return np.where(raw > 0, t, np.nan), end


def microwave(panel: Panel, rows: np.ndarray, channel: int) -> np.ndarray:
    """Plot beam-center observations with bounded nearest-neighbor footprints.

    Nadir half-power beam radius is increased with scan angle. A conservative
    ocean buffer excludes likely land contamination. Footprints are approximate.
    """

    def km(x, y):
        return np.c_[x.ravel() * 91, y.ravel() * 111]

    lat, lon, angle, bt = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4 + channel]
    width = WIDTH_KM[channel] / 2
    radius = width / np.cos(np.radians(angle))
    h, w = panel.land.shape
    l, r, b, t = BBOX
    spacing = (111 * (t - b) / (h - 1), 91 * (r - l) / (w - 1))
    land_km = distance_transform_edt(~panel.land, sampling=spacing)
    ix = np.rint((lon - l) * 91 / spacing[1]).astype(int)
    iy = np.rint((t - lat) * 111 / spacing[0]).astype(int)
    # Keep the nearest measured pixel fixed even if it failed quality checks.
    # This prevents a missing pixel from widening the neighbor's footprint.
    ok = np.isfinite(bt) & (land_km[iy, ix] > radius)
    d, j = cKDTree(km(lon, lat)).query(km(panel.lon, panel.lat))
    return np.where((d <= radius[j]) & ok[j], bt[j], np.nan).reshape(h, w)


def clock(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).strftime("%H:%M")


def build(source: Path, archive: Path, out: Path, last: int) -> None:
    if not 1 <= last <= 18:
        raise ValueError("Invalid last observed hour")
    out.mkdir(parents=True, exist_ok=True)
    panel = Panel()
    x, y = Transformer.from_crs(4326, 5070, always_xy=True).transform(
        panel.lon, panel.lat
    )
    col = np.floor((x - geo.X0) / geo.STEP).astype(int) - geo.WEST
    row = np.floor((geo.Y0 - y) / geo.STEP).astype(int) - geo.NORTH
    if (
        row.min() < 0
        or row.max() >= geo.HEIGHT
        or col.min() < 0
        or col.max() >= geo.WIDTH
    ):
        raise ValueError("Viewer exceeds scan")
    passes = by_hour(archive)
    meta = {"issue": START.isoformat(), "last": last, "colors": COLORS, "frames": {}}
    empty = np.full(row.shape, np.nan, "f")
    panel.paint(color(empty, 0, 1, panel.land)).save(out / "missing.png")
    for lead in range(last + 1):
        tick = START + timedelta(hours=lead)
        file = source / f"{tick:%Y%m%d%H}.npz"
        frames = meta["frames"][str(lead)] = {}

        def save(
            key: str,
            values: np.ndarray,
            first: float,
            end: float,
            info: dict,
            *,
            lead: int = lead,
            frames: dict = frames,
        ) -> None:
            valid = (~panel.land) & np.isfinite(values)
            if not valid.any():
                return
            panel.paint(color(values, first, end, panel.land)).save(
                out / f"{key}-{lead:02}.png"
            )
            frames[key] = {
                **info,
                "range": [first, end],
                "water": round(float(valid.sum() / (~panel.land).sum()), 4),
            }

        if file.is_file():
            for key, (i, ch, start, stop) in GOES.items():
                values, sec = goes_frame(file, tick, i, ch, row, col)
                save(
                    key,
                    values,
                    start,
                    stop,
                    {"platform": "GOES-18", "time": clock(sec), "channel": ch},
                )
        if lead in passes:
            sat, a = passes[lead]
            for key, (j, low, high) in MICRO.items():
                save(
                    key,
                    microwave(panel, a, j),
                    low,
                    high,
                    {
                        "platform": "NOAA-" + sat[1:],
                        "time": clock(a[:, 0].min()) + "–" + clock(a[:, 0].max()),
                        "channel": CHANNELS[j],
                        "km": WIDTH_KM[j],
                    },
                )
        LOG.info(
            "F%02d observed ocean fractions %s",
            lead,
            {k: v["water"] for k, v in frames.items()},
        )
    (out / "index.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--last", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    archive = args.root / "verification" / "atms-beams"
    if args.cache:
        collect(args.cache, archive)
    build(args.root / "archive/goes", archive, args.root / "motion/sensors", args.last)


if __name__ == "__main__":
    main()
