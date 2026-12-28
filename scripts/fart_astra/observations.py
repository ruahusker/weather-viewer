"""Copy only measured fields, their time receipts and static geography into a clean case."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from scripts.fart_agent import files as f

LOG = logging.getLogger(__name__)
SIZE = (1077, 1805)
N = 1867520
LEX = "%Y%m%d%H"
COUNTDOWN = (-120, -80, -60, -20, 0)


def read(
    path: Path, deadline: datetime, logs: dict, *, required: bool = True
) -> dict | np.ndarray | None:
    """Never silently use a refresh received after the replay deadline."""
    if (
        not path.is_file()
        or datetime.fromtimestamp(path.stat().st_mtime, UTC) > deadline
    ):
        if not required:
            return None
        raise ValueError(f"File missing or revised too late {path}")
    if path.is_symlink():
        raise ValueError("No input links")
    digest = f.hash_file(path)
    if path.suffix == ".npy":
        value = np.load(path, allow_pickle=False)
    else:
        with np.load(path, allow_pickle=False) as z:
            value = dict(z)
    if (
        f.hash_file(path) != digest
        or datetime.fromtimestamp(path.stat().st_mtime, UTC) > deadline
    ):
        raise ValueError("Issue file changed during read")
    logs[str(path.relative_to(path.parents[2]))] = {
        "sha256": digest,
        "mtime": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
    }
    return value


def instant(t: datetime) -> int:
    return int(t.timestamp())


def sensors(raw: dict, t: datetime) -> tuple:
    info = json.loads(str(raw["metadata"]))
    g = info["goes"]
    if datetime.fromisoformat(info["time"]) != t:
        raise ValueError("Bad sensor snapshot time")
    records = [datetime.fromisoformat(s["end"]) for s in info["radar"].values()]
    if g:
        records.append(datetime.fromisoformat(g["end"]))
        if "_G19_" not in g["file"]:
            raise ValueError("Unexpected platform")
    elif np.isfinite(raw["abi"]).any():
        raise ValueError("No ABI time")
    if not records or any(not 0 <= (t - e).total_seconds() <= 1200 for e in records):
        raise ValueError("Sensor timing")
    crop = np.s_[96:-96, 96:-96]
    base = raw["dbz"][crop]
    channels = raw["abi"][(slice(None), *crop)]
    if (
        base.shape != SIZE
        or channels.shape != (2, *SIZE)
        or any(np.isinf(x).any() for x in (base, channels))
    ):
        raise ValueError("Sensor geometry")
    return (
        base,
        channels,
        {
            "sites": len(info["radar"]),
            "satellite": g.get("end"),
            "latest": max(records).isoformat(),
        },
    )


def radar(path: Path, t: datetime, mask: np.ndarray, logs: dict) -> np.ndarray:
    """Center observations on nominal UTC hour. No scans ending more than ten minutes late."""
    name = t.strftime(LEX)
    src = path / f"radar-{name}.npz"
    sig = f.hash_file(src)
    with np.load(src, allow_pickle=False) as z:
        sites = json.loads(str(z["sites"]))
        if str(z["stamp"]) != name or len(sites) < 65:
            raise ValueError("Radar catalog")
        records = []
        for site in sites.values():
            a, b = (datetime.fromisoformat(site[k]) for k in ("start", "end"))
            if not t - timedelta(minutes=10) <= a < b <= t + timedelta(minutes=10):
                raise ValueError("Radar cutoff")
            records.append(b)
        arr = np.full((2, *mask.shape), np.nan, np.float16)
        for field, key in enumerate(("composite", "km")):
            vals = z[key]
            if vals.shape != (int(mask.sum()),) or np.isinf(vals).any():
                raise ValueError("Bad measurement")
            arr[field, mask] = vals
    if f.hash_file(src) != sig:
        raise ValueError("Radar changed during read")
    logs[src.name] = {
        "sha256": sig,
        "latest": max(records).isoformat(),
        "sites": len(records),
    }
    return arr


def geography(root: Path, book: dict, receipts: dict) -> dict:
    import shapefile
    from shapely.geometry import shape
    from shapely.ops import transform

    from pipeline.plains import extended_grid as grid

    def geo(items: list) -> np.ndarray:
        return np.array([[s["lon"], s["lat"], s["z"]] for s in items], np.float32)

    active = grid.mask()
    if active.shape != SIZE or active.sum() != N:
        raise ValueError("Different footprint")
    dem = grid.terrain()
    lines = []
    path = root / "cb_2024_us_state_500k.zip"
    xy = grid.transform().transform
    with shapefile.Reader(str(path)) as reader:
        for state in reader.iterShapeRecords():
            if state.record.STUSPS in {"AK", "HI", "PR", "AS", "GU", "MP", "VI"}:
                continue
            obj = transform(xy, shape(state.shape.__geo_interface__)).simplify(3000)
            for piece in getattr(obj, "geoms", [obj]):
                if piece.area < 9e6:
                    continue
                x, y = piece.exterior.xy
                pix = np.array(
                    [
                        (np.array(x) - grid.LEFT) / 3000 - 0.5,
                        (grid.TOP - np.array(y)) / 3000 - 0.5,
                    ],
                    np.float32,
                ).T
                lines.extend([pix, np.full((1, 2), np.nan, "f")])
    receipts["terrain"] = f.hash_file(grid.ELEVATION)
    receipts["states"] = f.hash_file(path)
    return {
        "active": active,
        "elev": np.where(active, dem, np.nan),
        "states": np.concatenate(lines),
        "sites": geo(book["surface"]),
        "upper_sites": geo(book["balloons"]),
    }


def make(
    home: Path, stamp: str, radars: Path | None = None, root: Path = Path("data/plains")
) -> str:
    from pipeline.plains.cwop import validate

    t = datetime.strptime(stamp, LEX).replace(tzinfo=UTC)
    if stamp != t.strftime(LEX):
        raise ValueError("Malformed issue")
    deadline = t + timedelta(minutes=25)
    if datetime.now(UTC) < deadline:
        raise ValueError("Incomplete issue window")
    home.mkdir(exist_ok=True, parents=True)
    if list(home.iterdir()):
        raise ValueError("Use a fresh private input directory")
    base = root / "conus"
    catalog = base / "sites.json"
    book = json.loads(catalog.read_bytes())
    src = {"catalog": f.hash_file(catalog)}
    values = geography(root, book, src)
    values["epoch"] = np.int64(instant(t))
    reports = []
    for k in range(-24, 1):
        at = t + timedelta(hours=k)
        x = read(
            base / "live/surface" / (at.strftime(LEX) + ".npy"),
            deadline,
            src,
            required=k >= -2,
        )
        if x is None:
            x = np.full((len(book["surface"]), 16), np.nan, "f")
        if x.shape != (len(book["surface"]), 16):
            raise ValueError("Surface catalog mismatch")
        # Preserve the ASOS reporting convention and mask unreliable gauges.
        x[[not r["asos"] for r in book["surface"]]] = np.nan
        x[[not r["gauge"] for r in book["surface"]], 8] = np.nan
        reports.append(x)
    values["asos"] = np.stack(reports)
    if min(np.isfinite(values["asos"][-3:, :, 0]).sum(1)) < 400:
        raise ValueError("Insufficient surface observations")
    newest = (t - timedelta(hours=2)).replace(minute=0)
    newest -= timedelta(hours=newest.hour % 12)
    levels = []
    for k in (-12, 0):
        at = newest + timedelta(hours=k)
        x = read(base / "live/balloons" / (at.strftime(LEX) + ".npy"), deadline, src)
        if x.shape != (len(book["balloons"]), 8, 5):
            raise ValueError("Sonde catalog mismatch")
        x[~(x[:, :, 4] > values["upper_sites"][:, 2, None])] = np.nan
        levels.append(x)
    values["upper"] = np.stack(levels)
    values["upper_t"] = np.array([instant(newest) - 43200, instant(newest)])
    scans = []
    timing = []
    for m in COUNTDOWN:
        at = t + timedelta(minutes=m)
        z = read(
            base / "sensors-extended" / (at.strftime(LEX + "%M") + ".npz"),
            deadline,
            src,
        )
        b, c, s = sensors(z, at)
        scans.append((b, c))
        timing.append(s)
    values["base"] = np.stack([s[0] for s in scans])
    values["abi"] = np.stack([s[1] for s in scans])
    values["minutes"] = np.array(COUNTDOWN)
    for k in (-2, -1, 0):
        at = t + timedelta(hours=k)
        name = at.strftime(LEX)
        raw = read(base / "flash_live" / (name + ".npz"), deadline, src, required=False)
        if raw is not None:
            pt = raw["points"]
            if (
                int(raw["valid"]) != instant(at)
                or int(raw["lag"]) != 0
                or pt.ndim != 2
                or pt.shape[1] != 3
                or not np.isfinite(pt).all()
                or not ((pt[:, 2] <= 0) & (pt[:, 2] > -600)).all()
            ):
                raise ValueError("Lightning cutoff")
            values["glm" + str(-k)] = pt
        a = read(base / "live/cwop" / (name + ".npy"), deadline, src, required=False)
        if a is not None:
            validate(a, instant(at) // 3600)
            values["pws" + str(-k)] = np.stack(
                [
                    a[x]
                    for x in ("lon", "lat", "height", "temp", "rh", "altimeter", "wind")
                ],
                axis=1,
            )
    if radars:
        values["volume"] = np.stack(
            [
                radar(radars, t + timedelta(hours=k), values["active"], src)
                for k in (-2, -1, 0)
            ]
        )
    if any(np.isinf(v).any() for v in values.values()):
        raise ValueError("Nonfinite values other than missing")
    sig = f.arrays(home / "weather.npz", values)
    return f.record(
        home / "receipt.json",
        {
            "stamp": stamp,
            "cutoff": deadline.isoformat(),
            "sources": src,
            "scan_info": timing,
            "packet": sig,
            "fields": {k: list(v.shape) for k, v in values.items()},
            "reports": np.isfinite(values["asos"][:, :, 0]).sum(1).tolist(),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("home", type=Path)
    p.add_argument("stamp")
    p.add_argument("--radars", type=Path)
    LOG.info("Observation receipt %s", make(**vars(p.parse_args())))
