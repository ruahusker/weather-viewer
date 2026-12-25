"""Consistent, causal report decoding for FART training and operations.

Surface hour H means the *last* routine report in (H-1,H], never the
nearest report from either side. Balloon cycles become usable after 2 h.
All missing variables remain NaN, including precipitation at untrusted gauges.
"""

from __future__ import annotations

import argparse
import io
import logging
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .archive import ROOT, batches, catalog

LOG = logging.getLogger(__name__)
PROCESSED = ROOT / "observations"
KT_MPH = 1.150779448
LEVELS = (925, 850, 700, 500, 400, 300, 250, 200)
BALLOON_LAG = 2
SURFACE = (
    "t",
    "td",
    "u",
    "v",
    "speed",
    "peak",
    "mslp",
    "alt",
    "inch",
    "sky",
    "vis",
    "ceil",
    "wet",
    "snow",
    "ice",
    "thunder",
)
UPPER = ("tc", "tdc", "u", "v", "z")
COVER = {
    "CLR": 0,
    "SKC": 0,
    "NSC": 0,
    "CAVOK": 0,
    "FEW": 18.75,
    "SCT": 43.75,
    "BKN": 75,
    "OVC": 100,
    "VV": 100,
}
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def hour(when: datetime) -> int:
    return int((when - EPOCH).total_seconds() // 3600)


def instant(h: int) -> datetime:
    return datetime.fromtimestamp(int(h) * 3600, UTC)


def bounded(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.where((values >= low) & (values <= high), values, np.nan)


def surface_rows(source: Path | io.BytesIO, sites: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return parallel vectors of hour and station indices and a raw data matrix.

    Temperatures in F, winds mph, pressures as hPa minus 1000, visibility
    in statute miles (10+ censored at 10), ceiling in kft (clear censored
    at 12), liquid precipitation in inches. METAR sky is an amount category.
    """
    frame = pd.read_csv(
        source,
        keep_default_na=False,
        na_values=["M", ""],
        low_memory=False,
        dtype={"station": str, "wxcodes": str, "p01i": str},
    )
    idx = {s["id"]: i for i, s in enumerate(sites)}
    frame = frame[frame["station"].isin(idx)].copy()
    times = pd.to_datetime(frame["valid"], format="%Y-%m-%d %H:%M", utc=True, errors="coerce")
    frame["hour"] = times.dt.ceil("h")
    frame = frame.dropna(subset=["hour"]).sort_values("valid", kind="stable")
    frame = frame.drop_duplicates(["hour", "station"], keep="last")
    hours = frame["hour"].to_numpy(dtype="datetime64[h]").astype(np.int64)
    indices = frame["station"].map(idx).to_numpy(dtype=np.int32)

    def num(col: str, low: float, high: float) -> np.ndarray:
        a = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float32)
        return bounded(a, low, high)

    temp = num("tmpf", -90, 135)
    dew = num("dwpf", -110, 98)
    dew = np.where(dew > temp + 3, np.nan, np.where(dew > temp, temp, dew))
    direction = np.deg2rad(num("drct", 0, 360))
    speed = num("sknt", 0, 115) * KT_MPH
    direction = np.where(speed == 0, 0, direction)
    u = -np.sin(direction) * speed
    v = -np.cos(direction) * speed
    peak = np.fmax(speed, num("gust", 1, 140) * KT_MPH)
    pressure = num("mslp", 915, 1080) - 1000
    altimeter = num("alti", 26, 32.2) * 33.8638867 - 1000
    sky = np.full(len(frame), np.nan, dtype=np.float32)
    ceil = np.full(len(frame), 12, dtype=np.float32)
    for layer in (1, 2, 3):
        amount = frame[f"skyc{layer}"].map(COVER).to_numpy(dtype=np.float32)
        sky = np.fmax(sky, amount)
        height = num(f"skyl{layer}", 0, 90000) / 1000
        ceil = np.where((amount >= 75) & (ceil == 12), np.minimum(height, 12), ceil)
    ceil[np.isnan(sky)] = np.nan
    vis = np.minimum(num("vsby", 0, 150), 10)
    # Trace is present weather but does not meet the >=0.01 in event.
    trace = frame["p01i"].eq("T").to_numpy()
    precip = np.where(trace, 0.0, num("p01i", 0, 8))
    trusted = np.array([s["asos"] and s["gauge"] for s in sites])[indices]
    precip[~trusted | ~np.isfinite(temp)] = np.nan
    codes = frame["wxcodes"].fillna("")

    def reported(pattern: str) -> np.ndarray:
        flag = codes.str.contains(pattern, regex=True).to_numpy(dtype=bool)
        return np.where(flag, 1, np.where(np.isfinite(vis), 0, np.nan))

    wet = np.where((trace & trusted) | (precip > 0), 1, reported("RA|DZ|SN|PL|SG|GR|GS|UP"))
    values = np.column_stack(
        (
            temp,
            dew,
            u,
            v,
            speed,
            peak,
            pressure,
            altimeter,
            precip,
            sky,
            vis,
            ceil,
            wet,
            reported("SN|SG"),
            reported("FZRA|FZDZ|PL"),
            reported("TS"),
        )
    )
    return hours, indices, values.astype(np.float32)


def upper_values(
    tc: np.ndarray, dew: np.ndarray, direction: np.ndarray, knots: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Common balloon units are Celsius, knots, and geopotential meters."""
    td = np.where((dew < -120) | (dew > tc + 2), np.nan, np.minimum(tc, dew))
    angle = np.where(knots == 0, 0, np.deg2rad(bounded(direction, 0, 360)))
    kts = bounded(knots, 0, 250)
    return np.stack(
        (bounded(tc, -105, 55), td, -np.sin(angle) * kts, -np.cos(angle) * kts, bounded(z, -100, 14000)),
        axis=-1,
    ).astype(np.float32)


def balloon_json(payload: dict, sites: list[dict], cycle: int) -> np.ndarray:
    """Decode only reported pressure levels at the requested UTC nominal time."""
    ids = {site["id"]: j for j, site in enumerate(sites)}
    out = np.full((len(ids), len(LEVELS), len(UPPER)), np.nan, np.float32)
    for sounding in payload["profiles"]:
        key = sounding["station"]
        if key not in ids or datetime.fromisoformat(sounding["valid"]) != instant(cycle):
            continue
        for level in sounding["profile"]:
            if level["pres"] not in LEVELS:
                continue
            row = np.array([level.get(k) for k in ("tmpc", "dwpc", "drct", "sknt", "hght")], np.float32)
            cell = out[ids[key], LEVELS.index(level["pres"])]
            new = upper_values(*row)
            cell[:] = np.where(np.isfinite(new), new, cell)
    return out


def igra_rows(path: Path, first: int = 2005) -> tuple[np.ndarray, np.ndarray]:
    """Extract IGRA v2.2 standard pressure levels from the sounding records.

    Only raw sounding files are used. Ignore significant-level, interpolated
    surface pressure extensions and off-cycle launches for train/live parity.
    """
    start = hour(datetime(first, 1, 1, tzinfo=UTC))
    times, values = [], []
    targets = {str(p * 100).encode(): i for i, p in enumerate(LEVELS)}
    with ZipFile(path) as package, package.open(path.stem + "-data.txt") as file:
        keep = False
        for line in file:
            if line.startswith(b"#"):
                keep = line[24:26] in (b"00", b"12") and int(line[13:17]) >= first
                if keep:
                    cycle = hour(
                        datetime(
                            int(line[13:17]),
                            int(line[18:20]),
                            int(line[21:23]),
                            int(line[24:26]),
                            tzinfo=UTC,
                        )
                    )
                    times.append(cycle)
                    sounding = np.full((len(LEVELS), 5), np.nan, np.float32)
                    values.append(sounding)
                continue
            if not keep or not line.startswith(b"1"):
                continue
            j = targets.get(line[9:15].strip())
            if j is None:
                continue
            z, temp, dep, direction, spd = (int(line[k : k + 5]) for k in (16, 22, 34, 40, 46))
            if temp <= -8888:
                continue
            sounding[j] = [
                temp * 0.1,
                (temp - dep) * 0.1 if dep >= 0 else np.nan,
                direction,
                spd * 0.1 / 0.514444444,
                z,
            ]
    if not times or min(times) < start:
        raise ValueError(f"Unavailable IGRA history in {path}")
    return np.array(times), upper_values(*np.moveaxis(np.stack(values), -1, 0))


def pack_surface(year: int, sites: list[dict]) -> None:
    """Stream the downloaded year to a compact time-major observation tensor."""
    path = PROCESSED / f"surface-{year}.npy"
    if path.exists():
        return
    source = ROOT / "archive" / str(year)
    paths = [source / f"{i:03d}.csv.gz" for i, _ in enumerate(batches(sites))]
    if not all(p.exists() for p in paths):
        LOG.info("Year %d still downloading", year)
        return
    base = hour(datetime(year, 1, 1, tzinfo=UTC))
    end = hour(datetime(year + 1, 1, 1, tzinfo=UTC))
    # Include the hour ending at 00 UTC next Jan 1. The loader merges the
    # two midnight records, retaining stations reporting on the hour.
    data = np.full((end - base + 1, len(sites), len(SURFACE)), np.nan, np.float16)
    for batch in paths:
        t, stations, values = surface_rows(batch, sites)
        if np.any((t < base) | (t > end)):
            raise ValueError(f"Bad timestamp in {batch}")
        data[t - base, stations] = values
        LOG.info("%s %d hourly reports, %s", batch, len(t), instant(t.max()))
    dest = path.with_suffix(".tmp")
    with dest.open("wb") as file:
        np.save(file, data)
    dest.replace(path)
    LOG.info("Wrote %s, %d valid temperatures", path, np.isfinite(data[:, :, 0]).sum())


def pack_upper(sites: list[dict], first: int) -> None:
    for site in sites:
        source = ROOT / "archive" / (site["igra"] + ".zip")
        path = PROCESSED / f"{site['id']}.npz"
        if path.is_file() or not source.is_file():
            continue
        times, values = igra_rows(source, first)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as file:
            np.savez(file, hours=times, values=values)
        tmp.replace(path)
        LOG.info(
            "%s %d soundings to %s, %.1f%% valid T500",
            site["id"],
            len(times),
            instant(times[-1]),
            100 * np.isfinite(values[:, LEVELS.index(500), 0]).mean(),
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oldest", type=int, default=2005)
    ap.add_argument("--newest", type=int, default=datetime.now(UTC).year)
    args = ap.parse_args()
    PROCESSED.mkdir(exist_ok=True, parents=True)
    inventory = catalog()
    pack_upper(inventory["balloons"], args.oldest)
    for y in range(args.newest, args.oldest - 1, -1):
        pack_surface(y, inventory["surface"])
