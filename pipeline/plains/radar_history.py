"""Sample unblended, single-site base reflectivity from Unidata on AWS.

One radar per UTC day, rotated independently of the observed weather. Keep
compact 3-km tiles and exact keys for reproducing the binary training labels.
No national mosaics, QPE, hydrometeor or model products are queried.
"""

from __future__ import annotations

import argparse
import logging
import struct
import time
from datetime import UTC, date, datetime, timedelta
from io import BytesIO
from xml.etree import ElementTree

import numpy as np
import requests

from .archive import AGENT, ROOT
from .coverage import NATIONAL

BUCKET = "https://unidata-nexrad-level3.s3.amazonaws.com"
TILES = ROOT / "radar_archive"
OVERNIGHT = ROOT / "radar_overnight"
SITES = ["OAX", "LNX", "UEX", "GLD", "DDC", "ICT", "TWX", "EAX", "SGF", "LSX", "DVN", "DMX", "FSD"]
# Freeze the site order so missing radar volumes cannot change the sample.
if NATIONAL:
    SITES = [
        "ABR",
        "ABX",
        "AKQ",
        "AMA",
        "AMX",
        "APX",
        "ARX",
        "ATX",
        "BBX",
        "BGM",
        "BHX",
        "BIS",
        "BLX",
        "BMX",
        "BOX",
        "CAE",
        "CBX",
        "CCX",
        "CLE",
        "CLX",
        "DDC",
        "DGX",
        "DIX",
        "DMX",
        "DOX",
        "DTX",
        "DVN",
        "DYX",
        "EAX",
        "EMX",
        "ENX",
        "EOX",
        "ESX",
        "EVX",
        "FCX",
        "FDR",
        "FDX",
        "FFC",
        "FSD",
        "FSX",
        "FTG",
        "FWS",
        "GGW",
        "GJX",
        "GLD",
        "GRK",
        "GRR",
        "GSP",
        "GWX",
        "HDC",
        "HDX",
        "HGX",
        "HTX",
        "ICT",
        "ILN",
        "ILX",
        "IND",
        "INX",
        "IWA",
        "IWX",
        "JAX",
        "JGX",
        "LBB",
        "LCH",
        "LGX",
        "LNX",
        "LOT",
        "LSX",
        "LWX",
        "LZK",
        "MAF",
        "MAX",
        "MBX",
        "MHX",
        "MKX",
        "MLB",
        "MRX",
        "MSX",
        "MUX",
        "MVX",
        "MXX",
        "NKX",
        "OAX",
        "OKX",
        "OTX",
        "PBZ",
        "POE",
        "PUX",
        "RAX",
        "RGX",
        "RTX",
        "SGF",
        "SHV",
        "SJT",
        "SRX",
        "TBW",
        "TFX",
        "TLH",
        "TLX",
        "TWX",
        "TYX",
        "UDX",
        "UEX",
        "VAX",
        "VBX",
        "YUX",
    ]
DAY0 = date(2020, 4, 1)
LOG = logging.getLogger(__name__)
HALF = 72
STEP = 3


def chosen_site(day: date) -> str:
    """Stratify across radars and seasons. No selection on rainfall or outages."""
    seq, n = divmod((day - DAY0).days, len(SITES))
    return str(np.random.default_rng(seq + 5251).permutation(SITES)[n])


def fetch(session: requests.Session, name: str | None = None, prefix: str | None = None) -> bytes:
    """Respect the public feed with serial, rate-limited, bounded retries."""
    for attempt in range(4):
        try:
            started = time.monotonic()
            r = session.get(
                BUCKET + "/" + (name or ""),
                params={"list-type": 2, "prefix": prefix} if prefix else None,
                timeout=(10, 30),
                headers=AGENT,
            )
            r.raise_for_status()
            time.sleep(max(0.0, 0.23 - (time.monotonic() - started)))
            return r.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(3 * 2**attempt)
    raise AssertionError


def geometry() -> tuple[np.ndarray, np.ndarray]:
    x, y = np.meshgrid(
        np.arange(-HALF * STEP, HALF * STEP) + 0.5, np.arange(HALF * STEP, -HALF * STEP, -1) - 0.5
    )
    return np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360


def decode(payload: bytes, valid: datetime, distance: np.ndarray, bearing: np.ndarray) -> tuple:
    from metpy.io import Level3File

    radar = Level3File(BytesIO(payload))
    end = radar.metadata["prod_time"].replace(tzinfo=UTC)
    start = radar.metadata["vol_time"].replace(tzinfo=UTC)
    if end > valid or start > end or (valid - start).total_seconds() > 900:
        raise ValueError("Sweep outside the allowed observation window")
    if radar.metadata.get("el_angle", 2.0) > 0.9 or "Reflectivity Data Array" not in radar.product_name:
        raise ValueError("Not low elevation base reflectivity")
    data = radar.sym_block[0][0]
    rays = radar.map_data(data["data"])
    if rays.shape not in ((720, 1840), (360, 460)) or radar.max_range != 460.0:
        raise ValueError(f"Unexpected radial shape {rays.shape}")
    az = np.asarray(data["start_az"]) % 360
    order = np.argsort(az)
    idx = order[np.searchsorted(az[order], bearing, side="right") - 1]
    gate = (distance * rays.shape[1] / radar.max_range).astype(np.int32)
    # Robust 3x3 median of samples at 1 km. Quantize to single dBZ.
    arr = rays[idx, gate]
    arr[~np.isfinite(arr)] = -32
    cells = (
        arr.reshape(2 * HALF, STEP, 2 * HALF, STEP).transpose(0, 2, 1, 3).reshape(2 * HALF, 2 * HALF, -1)
    )
    block = np.partition(cells, 4, axis=2)[..., 4]
    return (
        np.rint(block).astype(np.int8),
        [radar.lon, radar.lat],
        int(start.timestamp()),
        int(end.timestamp()),
    )


def sample_day(
    day: date, session: requests.Session, geom: tuple[np.ndarray, np.ndarray], overnight: bool = False
) -> None:
    """Extend the same site's record past midnight for six-scan targets."""
    site = chosen_site(day)
    path = (OVERNIGHT if overnight else TILES) / f"{day:%Y%m%d}_{site}.npz"
    if overnight:
        # The file name matches the preceding day in TILES. Continue at the
        # same radar through 05 UTC, so evening storms are represented.
        day += timedelta(days=1)
    if path.exists():
        return
    product = "N0Q" if day < date(2022, 4, 1) else "N0B"
    prefix = f"{site}_{product}_{day:%Y_%m_%d}_"
    root = ElementTree.fromstring(fetch(session, prefix=prefix))
    keys = [i.text for i in root.findall(".//{*}Key") if i.text.startswith(prefix)]
    if root.findtext("{*}IsTruncated") == "true":
        raise ValueError("Unexpected incomplete radar listing")
    stamps = [(int(key[-5:-3]) * 60 + int(key[-2:]), key) for key in keys]
    rows, coords, actual, accepted = [], [np.nan, np.nan], [], []
    for i in range(5 if overnight else 24):
        valid = datetime(day.year, day.month, day.day, i, tzinfo=UTC)
        scans = [(s, k) for s, k in stamps if int(k[-8:-6]) == i]
        # Additional -20 min fields for independent motion tests.
        for minute in [40, 60] if not overnight and i % 4 == 3 else [60]:
            end = valid + timedelta(minutes=minute)
            candidates = [k for s, k in reversed(scans) if 20 <= minute * 60 - s <= 900]
            for key in candidates[:2]:
                try:
                    image, coords, begin, produced = decode(fetch(session, name=key), end, *geom)
                except (
                    ValueError,
                    IndexError,
                    KeyError,
                    EOFError,
                    OSError,
                    AssertionError,
                    struct.error,
                    AttributeError,
                    TypeError,
                ) as exc:
                    # MetPy rejects malformed Level III blocks with AssertionError.
                    # Try the preceding sweep without declaring the tile clear.
                    if "observation window" not in str(exc):
                        LOG.warning("%s: %s", key, exc)
                    continue
                actual.append([int(end.timestamp()), begin, produced])
                rows.append(image)
                accepted.append(key)
                break
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as out:
        np.savez_compressed(
            out,
            site=site,
            coords=coords,
            times=np.array(actual, np.int64).reshape(-1, 3),
            dbz=np.asarray(rows, np.int8),
            keys=accepted,
        )
    tmp.replace(path)
    LOG.info("%s %d/%d scans", path.name, len(rows), len(keys))


def collect(first: date, end: date, overnight: bool = False) -> None:
    (OVERNIGHT if overnight else TILES).mkdir(exist_ok=True, parents=True)
    geom = geometry()
    days = [first + timedelta(days=i) for i in range((end - first).days - int(overnight))]
    # Progressive coverage of every season, even during a partial download.
    np.random.default_rng(3518).shuffle(days)
    with requests.Session() as session:
        for day in days:
            try:
                sample_day(day, session, geom, overnight)
            except (ValueError, requests.RequestException, ElementTree.ParseError) as exc:
                LOG.error("Will retry %s on next pass: %s", day, exc)
                time.sleep(20)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", type=date.fromisoformat, default=DAY0)
    ap.add_argument("--end", type=date.fromisoformat, default=datetime.now(UTC).date())
    ap.add_argument(
        "--overnight", action="store_true", help="Also cover six hourly sweeps spanning UTC midnight"
    )
    args = ap.parse_args()
    collect(args.start, args.end, args.overnight)
