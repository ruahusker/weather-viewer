"""Build a local, observation-only NEXRAD / GOES motion-analysis archive.

Read only base moments from the first Level II sweep and measured ABI
brightness temperatures. No mosaic, external precipitation type, retrieval
product, model-assisted clutter filtering, or forecast file is accepted.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import struct
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .archive import ROOT
from .coverage import BASE, EXTENDED, NATIONAL
from .domain import grid, mask

LOG = logging.getLogger(__name__)
SENSOR_DIR = ROOT / ("sensors-extended" if EXTENDED else "sensors")
RADARS = [
    "KABR",
    "KAMA",
    "KARX",
    "KDDC",
    "KDMX",
    "KDVN",
    "KEAX",
    "KFDR",
    "KFSD",
    "KFTG",
    "KGLD",
    "KICT",
    "KILX",
    "KINX",
    "KLNX",
    "KLOT",
    "KLSX",
    "KLZK",
    "KMKX",
    "KOAX",
    "KPUX",
    "KSGF",
    "KSRX",
    "KTLX",
    "KTWX",
    "KUDX",
    "KUEX",
    "KDYX",
    "KFWS",
]
RADAR_CACHE = BASE.parent / "radar_cache" / "level2"
ABI_CACHE = BASE.parent / "satellite_cache" / "goes19" / "comp_mcmip"
if NATIONAL:
    # The publisher can only see the local raw Level II directory.
    RADARS = sorted(p.name for p in RADAR_CACHE.glob("K[A-Z0-9][A-Z0-9][A-Z0-9]") if p.is_dir())
PAD = 96
CORE = (slice(PAD, -PAD), slice(PAD, -PAD))


def radar_files(site: str, when: datetime) -> list[Path]:
    options = []
    for path in (RADAR_CACHE / site).glob(f"Level2_{site}_*.ar2v"):
        try:
            t = datetime.strptime(path.stem[-13:], "%Y%m%d_%H%M").replace(tzinfo=UTC)
        except ValueError:
            continue
        if 0 < (when - t).total_seconds() <= 1200:
            options.append(path)
    return sorted(options, reverse=True)


def first_sweep(path: Path, when: datetime) -> tuple | None:
    """Read just the metadata and first six 120-ray blocks of Archive II."""
    from pyart.io.nexrad_level2 import NEXRADLevel2File

    partial = BytesIO()
    with path.open("rb") as stream:
        partial.write(stream.read(24))
        for _ in range(7):
            header = stream.read(4)
            block = abs(struct.unpack(">i", header)[0])
            if not 1 <= block <= 4000000:
                raise ValueError("Not a compressed Archive II data block")
            partial.write(header + stream.read(block))
    partial.seek(0)
    radar = NEXRADLevel2File(partial)
    try:
        begin, times = radar.get_times([0])
        begin = begin.replace(tzinfo=UTC)
        end = begin + timedelta(seconds=float(np.max(times)))
        if end > when or (when - begin).total_seconds() > 1200:
            return None
        meta = radar.scan_info([0])[0]
        az = radar.get_azimuth_angles([0])
        if len(az) < 355 or "REF" not in meta["moments"]:
            return None
        ranges = radar.get_range(0, "REF").astype(np.float32)
        dbz = radar.get_data("REF", len(ranges), [0]).filled(-32.0)
        if "RHO" in meta["moments"]:
            rho = radar.get_data("RHO", len(ranges), [0]).filled(1.0)
            dbz[(rho < 0.78) & (dbz < 50)] = -32
        # Peak over a short range interval, after rejecting isolated gates.
        dbz = ndi.maximum_filter1d(dbz, 5, axis=1)
        lat, lon, _ = radar.location()
        return lat, lon, az, ranges, dbz, end
    finally:
        radar.close()


def base_radar(when: datetime, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mosaic by greatest usable echo with range limits and sweep timestamps."""
    field = np.full(lat.shape, np.nan, np.float32)
    contributors = {}
    lonr, latr = np.radians(lon), np.radians(lat)
    for site in RADARS:
        for path in radar_files(site, when):
            try:
                sweep = first_sweep(path, when)
                if sweep is None:
                    continue
                y0, x0, angles, ranges, dbz, end = sweep
                center = np.radians(y0)
                r0, c0 = 0, 0
                sub_lon, sub_lat = lonr, latr
                if NATIONAL:
                    from .domain import PROJECTED

                    x, y = PROJECTED.transform().transform(x0, y0)
                    r = PAD + int((PROJECTED.TOP - y) / PROJECTED.SPACING)
                    c = PAD + int((x - PROJECTED.LEFT) / PROJECTED.SPACING)
                    # Allow for projection scale and station location rounding.
                    r0, c0 = max(0, r - 88), max(0, c - 88)
                    if r + 89 < 0 or c + 89 < 0 or r0 >= len(lonr) or c0 >= lonr.shape[1]:
                        break
                    sub_lon = lonr[r0 : r + 89, c0 : c + 89]
                    sub_lat = latr[r0 : r + 89, c0 : c + 89]
                dlon = sub_lon - np.radians(x0)
                a = (
                    np.sin(0.5 * (sub_lat - center)) ** 2
                    + np.cos(center) * np.cos(sub_lat) * np.sin(0.5 * dlon) ** 2
                )
                idx = np.where(a < np.sin(225 / 12742) ** 2)
                if not idx[0].size:
                    break
                distance = 12742000 * np.arcsin(np.sqrt(a[idx]))
                bearing = (
                    np.degrees(
                        np.arctan2(
                            np.sin(dlon[idx]) * np.cos(sub_lat[idx]),
                            np.cos(center) * np.sin(sub_lat[idx])
                            - np.sin(center) * np.cos(sub_lat[idx]) * np.cos(dlon[idx]),
                        )
                    )
                    % 360
                )
                order = np.argsort(angles)
                bins = angles[order]
                next_ray = np.searchsorted(bins, bearing) % len(bins)
                left = np.abs((bins[next_ray - 1] - bearing + 180) % 360 - 180)
                right = np.abs((bins[next_ray] - bearing + 180) % 360 - 180)
                nearest = np.where(right < left, next_ray, next_ray - 1)
                gate = np.rint((distance - ranges[0]) / (ranges[1] - ranges[0])).astype(int)
                good = (gate >= 0) & (gate < len(ranges)) & (np.minimum(left, right) < 1.5)
                echo = dbz[order[nearest], np.clip(gate, 0, len(ranges) - 1)]
                absolute = idx[0] + r0, idx[1] + c0
                field[absolute] = np.fmax(field[absolute], np.where(good, echo, np.nan))
                contributors[site] = {
                    "end": end.isoformat(),
                    "file": path.name,
                    "lat": round(float(y0), 5),
                    "lon": round(float(x0), 5),
                }
                break
            except (OSError, ValueError, EOFError, IndexError, KeyError, TypeError, struct.error) as exc:
                LOG.warning("Skipped %s: %s", path.name, exc)
    # Separate missing coverage from measured no-echo. Despeckle before flow.
    hit = (field > 5).astype(np.float32)
    field[(ndi.uniform_filter(hit, 3) < 0.30) & (field < 38)] = -32
    return field, contributors


def brightness(ds, lon: np.ndarray, lat: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
    """Project only ABI measured channels, with per-channel quality flags."""
    from pyproj import Proj

    proj = ds["goes_imager_projection"]
    h = proj.perspective_point_height
    projection = Proj(
        proj="geos",
        h=h,
        lon_0=proj.longitude_of_projection_origin,
        sweep=proj.sweep_angle_axis,
        a=proj.semi_major_axis,
        b=proj.semi_minor_axis,
    )
    x, y = projection(lon, lat)
    sx, sy = (np.asarray(ds[k][:], dtype=float) * h for k in ("x", "y"))
    col = (x - sx[0]) * (len(sx) - 1) / (sx[-1] - sx[0])
    row = (y - sy[0]) * (len(sy) - 1) / (sy[-1] - sy[0])
    images = []
    for ch in channels:
        if ch not in {"09", "13"}:
            raise ValueError("Unsupported ABI channel")
        suffix = f"_C{ch}" if f"CMI_C{ch}" in ds.variables else ""
        if not suffix and str(int(ds["band_id"][0])).zfill(2) != ch:
            raise ValueError("Unexpected single-band ABI file")
        field = ds["CMI" + suffix]
        if field.units != "K":
            raise ValueError("Expected ABI brightness temperature")
        temp = field[:].astype(np.float32).filled(np.nan) - 273.15
        temp[ds["DQF" + suffix][:].filled(3) > 1] = np.nan
        images.append(ndi.map_coordinates(temp, (row, col), order=1, cval=np.nan))
    return np.stack(images)


def infrared(when: datetime, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, dict]:
    """Read the observed 10.3 µm IR window and 6.9 µm water vapor channels."""
    from netCDF4 import Dataset

    for path in sorted(ABI_CACHE.glob("OR_ABI-L2-MCMIPC-*_G19_*.nc"), reverse=True):
        match = re.search(r"_e(\d{13})", path.name)
        if not match:
            continue
        end = datetime.strptime(match[1], "%Y%j%H%M%S").replace(tzinfo=UTC)
        if not 0 <= (when - end).total_seconds() <= 1200:
            continue
        try:
            with Dataset(str(path)) as ds:
                last = datetime.fromisoformat(ds.time_coverage_end)
                if ds.platform_ID != "G19" or not 0 <= (when - last).total_seconds() <= 1200:
                    continue
                images = brightness(ds, lon, lat, ("13", "09"))
                return images, {"file": path.name, "end": last.isoformat()}
        except (ValueError, OSError, RuntimeError, KeyError, TypeError, AttributeError) as exc:
            LOG.warning("Skipped %s: %s", path.name, exc)
    return np.full((2, *lon.shape), np.nan, np.float32), {}


def domestic_coverage(values: np.ndarray) -> float:
    """Evaluate the sensor gate over the original area served by US radars."""
    if EXTENDED:
        from .extended_grid import domestic_cells

        values = values[domestic_cells()]
    return float(np.isfinite(values).mean())


def snapshot(when: datetime, *, rebuild: bool = False) -> Path:
    path = SENSOR_DIR / when.strftime("%Y%m%d%H%M.npz")
    if path.is_file() and not rebuild:
        return path
    path.parent.mkdir(exist_ok=True, parents=True)
    lon, lat = grid(PAD)
    radar, sites = base_radar(when, lon, lat)
    abi, satellite = infrared(when, lon, lat)
    cover = float(np.isfinite(radar[CORE][mask()]).mean())
    info = {"time": when.isoformat(), "radar": sites, "goes": satellite, "coverage": round(cover, 5)}
    if EXTENDED:
        info["domestic_coverage"] = round(domestic_coverage(radar[CORE][mask()]), 5)
    LOG.info(
        "Observed %s: %d radars (%.1f%% area), GOES %s", when, len(sites), 100 * cover, satellite.get("end")
    )
    if not sites and not satellite:
        raise RuntimeError("No contemporaneous radar or ABI observations")
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(
            file, dbz=radar.astype(np.float16), abi=abi.astype(np.float16), metadata=json.dumps(info)
        )
    tmp.replace(path)
    return path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("time", nargs="+", type=int)
    for stamp in ap.parse_args().time:
        snapshot(datetime.strptime(str(stamp), "%Y%m%d%H%M").replace(tzinfo=UTC))
