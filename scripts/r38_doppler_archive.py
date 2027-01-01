"""Read completed launch-time NEXRAD Level II scans and retain only wind data."""

from __future__ import annotations

import argparse
import json
import logging
import random
import struct
import time
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import requests

from pipeline.plains import pacific_doppler as pd
from pipeline.plains.storm_archive import BUCKET, keys
from scripts.r38_windows import CENTERS

LOG = logging.getLogger(__name__)


def fetch(
    client: requests.Session, issue: datetime, site: str
) -> tuple[str, pd.Volume] | None:
    listed = keys(client, site, issue - timedelta(hours=1))
    for start, key in sorted(listed, reverse=True):
        if not 320 <= (issue - start).total_seconds() <= 1200:
            continue
        with client.get(BUCKET + "/" + key, stream=True, timeout=(8, 45)) as response:
            response.raise_for_status()
            length = int(response.headers.get("Content-Length", "0"))
            if not 0 < length <= 35_000_000:
                continue
            b = response.content
        if len(b) != length or b[:4] not in (b"ARCH", b"AR2V"):
            continue
        try:
            scan = pd.observe(BytesIO(b), issue)
        except (ValueError, IndexError, KeyError, struct.error, EOFError, OSError):
            continue
        if abs(scan.start - start.timestamp()) > 15:
            continue
        return key, scan
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--stamps", nargs="+", default=[])
    p.add_argument("--years", nargs="+", type=int, default=[])
    p.add_argument("--delay", type=float, default=0.25)
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    calendar = []
    for year in opt.years:
        rows = json.loads((opt.root / "obs" / f"origins-{year}.json").read_text())
        calendar.extend(row["stamp"] for row in rows)
    random.Random(3808).shuffle(calendar)
    total = 0
    good = 0
    clock = time.monotonic()
    with requests.Session() as client:
        for stamp in opt.stamps + calendar:
            issue = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
            if issue > datetime.now(UTC):
                raise ValueError("Future initialization")
            folder = opt.root / "doppler" / stamp
            folder.mkdir(exist_ok=True, parents=True)
            for site in CENTERS:
                path = folder / f"{site}.npz"
                if path.exists():
                    continue
                try:
                    time.sleep(max(0.2, opt.delay))
                    pair = fetch(client, issue, "K" + site)
                except (
                    requests.RequestException,
                    ElementTree.ParseError,
                    ValueError,
                    OSError,
                ) as exc:
                    LOG.warning("%s %s %s", stamp, site, str(exc)[:120])
                    continue
                total += 1
                if pair is None:
                    LOG.info("Missing %s %s", stamp, site)
                    continue
                key, data = pair
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(
                    tmp,
                    issue=int(issue.timestamp() // 3600),
                    key=key,
                    version=pd.VERSION,
                    **vars(data),
                )
                tmp.replace(path)
                good += 1
                if good <= 5 or total % 10 == 0:
                    LOG.info(
                        "%s %s %d/%d usable %d bins %.1fs",
                        stamp,
                        site,
                        good,
                        total,
                        len(data.radial),
                        time.monotonic() - clock,
                    )
    LOG.info("Complete %d/%d volumes %.1fs", good, total, time.monotonic() - clock)


if __name__ == "__main__":
    main()
