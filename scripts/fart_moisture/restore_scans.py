"""Recover an hour of verification from the primary NEXRAD Archive II store.

This only fills a missing verification time. The publisher's live observation
directory is never modified. Download source measurements to a temporary path,
retain source checksums, and use the same decoder as the live verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import requests

from pipeline.plains import doppler, sensors
from pipeline.plains.archive import AGENT
from pipeline.plains.doppler_data import BUCKET
from scripts.fart_moisture import truth

LOG = logging.getLogger(__name__)


def archive_start(key: str, site: str, valid: datetime) -> datetime | None:
    name = key.split("/")[-1]
    if len(name) != 23 or not name.startswith(site) or not name.endswith("_V06"):
        return None
    try:
        t = datetime.strptime(name[4:19], "%Y%m%d_%H%M%S").replace(tzinfo=UTC)
    except ValueError:
        return None
    if key != f"{t:%Y/%m/%d}/{site}/{site}{t:%Y%m%d_%H%M%S}_V06":
        return None
    dt = (t - valid).total_seconds()
    return t if -600 <= dt <= 150 else None


def get(folder: Path, site: str, valid: datetime) -> dict:
    if site not in doppler.SITES:
        raise ValueError("Unknown radar")
    with requests.Session() as session:
        session.headers.update(AGENT)
        available = []
        for time in (valid - timedelta(hours=1), valid):
            prefix = f"{time:%Y/%m/%d}/{site}/{site}{time:%Y%m%d_%H}"
            response = session.get(
                BUCKET + "/",
                params={"list-type": "2", "prefix": prefix},
                timeout=(8, 30),
            )
            response.raise_for_status()
            for row in ET.fromstring(response.content).findall("{*}Contents"):
                key = row.findtext("{*}Key", "")
                t = archive_start(key, site, valid)
                if t is not None:
                    available.append((t, key, int(row.findtext("{*}Size", "0"))))
        for t, key, size in sorted(available, reverse=True):
            if not 1000 < size < 80 * 2**20:
                continue
            r = session.get(BUCKET + "/" + key, timeout=(8, 60))
            r.raise_for_status()
            raw = r.content
            if (
                len(raw) != size
                or not raw.startswith(b"AR2V")
                or raw[20:24] != site.encode()
            ):
                continue
            dest = folder / site / f"Level2_{site}_{t:%Y%m%d_%H%M}.ar2v"
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(raw)
            return {
                "key": key,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
    return {"missing": True}


def recover(output: Path, stamp: str, workers: int) -> None:
    valid = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
    dest = output / f"radar-{stamp}.npz"
    if (
        dest.exists()
        or valid + timedelta(hours=2) > datetime.now(UTC)
        or not 1 <= workers <= 4
    ):
        raise ValueError("Already available, too recent or excessive load")
    log = {}
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {k: pool.submit(get, folder, k, valid) for k in doppler.SITES}
            for site, p in tasks.items():
                try:
                    log[site] = p.result()
                except (requests.RequestException, ET.ParseError) as e:
                    log[site] = {"failure": type(e).__name__}
                if len(log) % 20 == 0:
                    LOG.info("%d sites checked", len(log))
        count = sum("sha256" in v for v in log.values())
        LOG.info("%d archives available", count)
        if count < 65:
            raise ValueError("Insufficient available scans")
        with patch.object(sensors, "RADAR_CACHE", folder):
            truth.radar(output, stamp)
        (output / f"archive-{stamp}.json").write_text(
            json.dumps(
                {"sha256": truth.digest(dest), "sources": log}, sort_keys=True, indent=1
            )
            + "\n"
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("stamp")
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    recover(a.output, a.stamp, a.workers)
