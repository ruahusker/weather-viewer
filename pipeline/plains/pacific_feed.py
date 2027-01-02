"""Causal GOES-West and single-radar inputs for FART Pacific reflectivity.

Read the same channels, categories, previous scans and issue clocks used
in the archive. No future hour is addressable by the live interface.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from io import BytesIO
from xml.etree import ElementTree

import cv2
import numpy as np
import requests
from pyproj import Transformer

from . import pacific_imagery as geo
from . import pacific_transport as tr

LOG = logging.getLogger(__name__)
RADAR_URL = "https://unidata-nexrad-level3.s3.amazonaws.com/"
LAGS = (3, 6)
CENTERS = {
    "LGX": (113, 235),
    "BHX": (347, 159),
    "MUX": (486, 189),
    "VBX": (581, 210),
    "NKX": (675, 293),
}
SIZE = 160
MISSING = -128


def decode(
    payload: bytes, cutoff: int
) -> tuple[np.ndarray, tuple[float, float], int, int, int]:
    """Decode only product 37, validating the complete volume before use."""
    from metpy.io import Level3File

    radar = Level3File(BytesIO(payload))
    meta = radar.metadata
    start = int(meta["vol_time"].replace(tzinfo=UTC).timestamp())
    end = int(meta["prod_time"].replace(tzinfo=UTC).timestamp())
    if not cutoff - 1200 <= start <= end <= cutoff:
        raise ValueError("Invalid sweep clocks")
    if (
        radar.header.code != 37
        or radar.max_range != 230
        or radar.product_name != "Composite Reflectivity"
    ):
        raise ValueError("Expected single-station NCR")
    raw = np.asarray(radar.sym_block[0][0]["data"])
    if raw.shape != (464, 464):
        raise ValueError("Invalid grid")
    table = radar.map_data(np.arange(16))
    if not (
        np.isnan(table[0]) and np.any(table == 20) and np.isin(table[-1], (28, 75))
    ):
        raise ValueError("Unexpected radar level table")
    # Raster 1 km bins, row zero north, antenna at the center. Map the native
    # categorical levels before pooling. Use a 3x3 median to reject speckles.
    cut = np.nan_to_num(table[raw[40:-40, 40:-40]], nan=-32.0)
    bins = cut.reshape(128, 3, 128, 3).transpose(0, 2, 1, 3).reshape(128, 128, 9)
    pixels = np.partition(bins, 4, axis=2)[:, :, 4].astype(np.int8)
    return pixels, (radar.lon, radar.lat), start, end, int(table[-1])


def georeference(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float) -> tuple:
    """The radar grid origin and coverage are identical in training and deployment."""
    to_sensor = Transformer.from_crs(
        4326, f"+proj=aeqd +lon_0={lon0} +lat_0={lat0} +datum=WGS84", always_xy=True
    )
    x, y = to_sensor.transform(lon, lat)
    radius = np.hypot(x, y) / 1000
    if radius[80, 80] > 10:
        raise ValueError("Incorrect antenna coordinates")
    # Rows point south in both NCR and the FART map. Retain native categories.
    cc = np.floor(64 + x / 3000).astype(int)
    rr = np.floor(64 - y / 3000).astype(int)
    ok = (rr >= 0) & (rr < 128) & (cc >= 0) & (cc < 128) & (radius <= 186)
    return rr.clip(0, 127), cc.clip(0, 127), radius.astype("f"), ok


@dataclass(frozen=True)
class Samples:
    current: dict
    history: dict
    radar: tr.LaunchRadar
    keys: tuple
    elapsed: float

    def check(self, issue: int) -> None:
        """Require a complete pair of launch frames at a majority of sites."""
        if int(self.current["hours"]) != issue or int(self.history["issue"]) != issue:
            raise ValueError("Wrong Pacific issue")
        old = np.asarray(self.history["data"])
        now = np.asarray(self.current["data"])
        if (
            tuple(self.history["lags"]) != LAGS
            or old.shape != (len(LAGS), 2, geo.HEIGHT // 2, geo.WIDTH // 2)
            or old.dtype != np.uint8
            or now.shape != (len(geo.OFFSETS), geo.HEIGHT, geo.WIDTH)
            or now.dtype != np.uint8
            or (now[:, 220:1010, 410:735] > 0).mean((1, 2)).min() < 0.8
        ):
            raise ValueError("Missing Pacific thermal observations")
        for j, (band, minutes, key) in enumerate(
            zip(geo.SENSOR_ORDER, geo.OFFSETS, self.current["keys"], strict=True)
        ):
            when = datetime.fromtimestamp(issue * 3600, UTC)
            geo.causal_key([key], when, band, minutes)
            if not np.array_equal(
                [d.timestamp() for d in geo.times(key)], self.current["clocks"][j]
            ):
                raise ValueError("Inconsistent Pacific observation time")
        for i, lag in enumerate(LAGS):
            when = datetime.fromtimestamp((issue - lag) * 3600, UTC)
            for j, band in enumerate((13, 10)):
                key = self.history["keys"][i, j]
                geo.causal_key([key], when, band, 0)
                if geo.times(key)[0].timestamp() != self.history["ends"][i, j]:
                    raise ValueError("Inconsistent Pacific thermal history")
        self.radar.validate(issue)
        origins = np.array(list(CENTERS.values())) - SIZE // 2
        if (
            self.radar.frames.shape != (2, len(CENTERS), SIZE, SIZE)
            or not np.array_equal(self.radar.positions, origins)
            or not np.array_equal(
                (self.radar.frames != MISSING).any((-2, -1)), self.radar.seconds > 0
            )
        ):
            raise ValueError("Inconsistent Pacific radar coverage")
        if int((self.radar.seconds > 0).all(axis=0).sum()) < 3:
            raise ValueError("Insufficient Pacific radar pairs")
        if not np.isfinite(self.elapsed) or self.elapsed < 0:
            raise ValueError("Invalid observation timing")


def past(issue: datetime, pool: ThreadPoolExecutor) -> dict:
    """Reproduce the 6 km prior-picture analysis. Retain missing masks."""
    shape = len(LAGS), 2, geo.HEIGHT // 2, geo.WIDTH // 2
    data = np.zeros(shape, np.uint8)
    ends = np.zeros((len(LAGS), 2))
    keys = np.full((len(LAGS), 2), "", "U150")
    for i, lag in enumerate(LAGS):
        when = issue - timedelta(hours=lag)
        a = geo.channels(when, (13, 10), (0, 0), pool, retries=0)
        for j, x in enumerate(a["data"]):
            size = shape[-1:-3:-1]
            good = cv2.resize((x > 0).astype("f"), size, interpolation=cv2.INTER_AREA)
            m = cv2.resize(x.astype("f"), size, interpolation=cv2.INTER_AREA)
            data[i, j] = np.where(good >= 0.75, np.rint(m / good.clip(0.1)), 0).astype(
                "u1"
            )
        ends[i], keys[i] = a["clocks"][:, 0], a["keys"]
    return {
        "issue": int(issue.timestamp() // 3600),
        "data": data,
        "ends": ends,
        "lags": LAGS,
        "keys": keys,
    }


def spectrum(site: str, issue: datetime) -> list:
    """Return only the latest completed F−1 and F00 volumes for one antenna."""
    if site not in CENTERS:
        raise ValueError("Unexpected site")
    cutoffs = [issue - timedelta(hours=1), issue]
    days = sorted({(t - timedelta(seconds=1)).date() for t in cutoffs})
    names = []
    for day in days:
        prefix = f"{site}_NCR_{day:%Y_%m_%d}_"
        listing = geo.request(RADAR_URL, {"list-type": 2, "prefix": prefix}, timeout=6)
        tree = ElementTree.fromstring(listing)
        if tree.findtext("{*}IsTruncated") != "false":
            raise ValueError("Incomplete scan listing")
        for item in tree.findall(".//{*}Key"):
            s = item.text or ""
            if s.startswith(prefix) and len(s) == len(prefix) + 8:
                t = datetime.strptime(s[len(prefix) :], "%H_%M_%S").time()
                names.append((datetime.combine(day, t, tzinfo=UTC), s))
    out = []
    for t0 in cutoffs:
        keys = [
            s
            for t, s in sorted(names, reverse=True)
            if 300 <= (t0 - t).total_seconds() <= 1200
        ]
        found = None
        for key in keys[:3]:
            try:
                a = decode(geo.request(RADAR_URL + key, timeout=6), int(t0.timestamp()))
                found = (key, a)
                break
            except (
                ValueError,
                KeyError,
                IndexError,
                EOFError,
                OSError,
                requests.RequestException,
            ) as e:
                LOG.debug("%s ignored %s", key, str(e)[:80])
        out.append(found)
    return out


def mosaic(issue: int, observations: dict) -> tuple[tr.LaunchRadar, tuple]:
    lon, lat = geo.coordinates()
    times = np.zeros((2, len(CENTERS)), dtype="i8")
    frames = np.full((*times.shape, SIZE, SIZE), MISSING, "i1")
    keys = np.full(times.shape, "", "U40")
    origins = []
    for i, (site, (r, c)) in enumerate(CENTERS.items()):
        j, k = r - SIZE // 2, c - SIZE // 2
        origins.append((j, k))
        row, col = j - geo.NORTH, k - geo.WEST
        region = np.s_[row : row + SIZE, col : col + SIZE]
        for h, found in enumerate(observations.get(site, ())):
            if found is None:
                continue
            key, (a, location, start, end, _) = found
            cutoff = (issue - 1 + h) * 3600
            if not cutoff - 1200 <= start <= end <= cutoff or not key.startswith(
                site + "_NCR_"
            ):
                raise ValueError("Wrong antenna or issue")
            rr, cc, _, valid = georeference(lon[region], lat[region], *location)
            frames[h, i] = np.where(valid, a[rr, cc], MISSING)
            keys[h, i], times[h, i] = key, start
    radar = tr.LaunchRadar(frames, times, np.array(origins))
    radar.validate(issue)
    return radar, tuple(map(tuple, keys.tolist()))


def observe(issue: int) -> Samples:
    """Use bounded independent pools, joined before rendering or forking."""
    start = time.monotonic()
    when = datetime.fromtimestamp(issue * 3600, UTC)
    if when > datetime.now(UTC):
        raise ValueError("Future Pacific launch")
    with (
        ThreadPoolExecutor(3, thread_name_prefix="pacrad") as scans,
        ThreadPoolExecutor(3, thread_name_prefix="pacabi") as pool,
    ):
        jobs = {s: scans.submit(spectrum, s, when) for s in CENTERS}
        now = geo.fetch(when, pool, retries=0)
        history = past(when, pool)
        results = {}
        for site, job in jobs.items():
            try:
                results[site] = job.result()
            except (
                requests.RequestException,
                ValueError,
                ElementTree.ParseError,
                OSError,
            ) as e:
                LOG.warning("No Pacific launch radar %s (%s)", site, type(e).__name__)
    radar, keys = mosaic(issue, results)
    sample = Samples(now, history, radar, keys, round(time.monotonic() - start, 3))
    sample.check(issue)
    return sample
