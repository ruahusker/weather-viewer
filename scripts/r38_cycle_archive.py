"""Fresh observations for three preceding Pacific analysis cycles.

Redownload only the missing hours. Intervening steps have surface/upper
stations, lagged moorings, West ABI and a previous IEM radar composite.
Unavailable microwave swaths and the east side of the disk are missing.
An observed launch retains its complete original sensor packet.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
import requests

from pipeline.plains import f00_refl_v2_live as radar
from pipeline.plains import goes_flow_v1 as flow
from pipeline.plains import goes_v2_live as abi
from pipeline.plains import pacific_imagery as geo

LOG = logging.getLogger(__name__)
PRIOR = 3


def packet(when: datetime, pool: ThreadPoolExecutor, *, east: bool = False) -> tuple:
    hour = when - timedelta(hours=1)
    sat = 17 if hour < geo.SWITCH else 18
    if east:
        sat = 16 if hour < abi.EAST_SWITCH else 19
    url = f"https://noaa-goes{sat}.s3.amazonaws.com/"
    prefix = f"ABI-L2-CMIPC/{hour.year}/{hour.timetuple().tm_yday:03d}/{hour.hour:02d}/"
    xml = ElementTree.fromstring(geo.request(url, {"list-type": 2, "prefix": prefix}))
    if xml.findtext("{*}IsTruncated") != "false":
        raise ValueError("Incomplete ABI inventory")
    entries = [
        v.text for v in xml.findall(".//{*}Key") if v.text and v.text.startswith(prefix)
    ]
    keys = [geo.causal_key(entries, when, int(b), 0) for b in abi.BANDS]
    clocks = np.array([[d.timestamp() for d in geo.times(k)] for k in keys])
    data = []
    for k, raw in zip(
        keys, pool.map(geo.request, [url + k for k in keys]), strict=True
    ):
        value = abi._decode_and_project(k, raw)
        if value is None or np.isfinite(value).sum() < 9000:
            raise ValueError(f"Insufficient GOES-{sat} radiances")
        data.append(value)
    return np.stack(data), clocks, keys


def collect(stamp: str, dest: Path, pool: ThreadPoolExecutor) -> bool:
    t = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    if (t - timedelta(hours=4)).year != t.year or t > datetime.now(UTC):
        raise ValueError("Insufficient observation history")
    data = []
    clocks = []
    keys = []
    radar_frames = []
    flows = []
    for i in range(PRIOR + 1):
        when = t - timedelta(hours=PRIOR + 1 - i)
        x, times, source = packet(when, pool)
        data.append(x)
        clocks.append(times)
        keys.append(source)
        if i == 0:
            continue
        # Always lag the radar observation. No later data can enter an earlier cycle.
        f, _ = radar.fetch_live_f00_refl_u8(when - timedelta(minutes=5), timeout_s=10.0)
        if f is None:
            f = np.zeros((2, *x.shape[-2:]), np.uint8)
        radar_frames.append(f)
        v = {}
        for b in flow.FLOW_BANDS:
            j = abi.BANDS.index(b)
            dt = times[j, 0] - clocks[-2][j, 0]
            v[b] = flow.compute_band_flow(data[-2][j], x[j], dt)
        flows.append(flow.pack_cycle_flow_u8(v))
    out = dest / f"{stamp}.npz"
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=int(t.timestamp() // 3600),
        clocks=clocks,
        keys=keys,
        ir=abi.encode_bt_u8(np.stack(data[1:])),
        motion=flows,
        radar=radar_frames,
    )
    tmp.replace(out)
    return bool(np.stack(radar_frames).any(axis=(1, 2, 3)).all())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--year", type=int, choices=(2025, 2026), default=2025)
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    dest = opt.root / "sequence"
    dest.mkdir(exist_ok=True)
    rows = json.loads((opt.root / "obs" / f"origins-{opt.year}.json").read_text())
    random.Random(3809).shuffle(rows)
    clock = time.monotonic()
    n = complete = 0
    with ThreadPoolExecutor(3) as pool:
        for row in rows:
            stamp = row["stamp"]
            if (dest / f"{stamp}.npz").exists() or not (
                opt.root / "marine" / f"{stamp}.npz"
            ).exists():
                continue
            try:
                complete += int(collect(stamp, dest, pool))
            except (
                OSError,
                ValueError,
                requests.RequestException,
                ElementTree.ParseError,
            ) as exc:
                LOG.warning("No complete cycle %s %s", stamp, str(exc)[:110])
                continue
            n += 1
            if n <= 2 or n % 10 == 0:
                LOG.info(
                    "%s %d sequences %d all radar %.1fs",
                    stamp,
                    n,
                    complete,
                    time.monotonic() - clock,
                )
            if opt.limit and n >= opt.limit:
                break
    LOG.info(
        "Complete %d sequences %d all radar %.1fs",
        n,
        complete,
        time.monotonic() - clock,
    )


if __name__ == "__main__":
    main()
