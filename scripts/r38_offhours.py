"""Secondary development sample at 06 and 18 UTC, selected before reading radar.

The ordinary 2025 origins are all at 12 UTC. Test naturally missing and stale
ATMS observations at other hours, with contemporaneous ABI scans on both
satellites. Never add these dates to the ordinary test calendar or fit on them.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from xml.etree.ElementTree import ParseError

import cv2
import numpy as np
import requests

from pipeline.plains import goes_flow_v1 as flow
from pipeline.plains import goes_v2_live as abi
from pipeline.plains import pacific_imagery as geo
from scripts.r38_cycle_archive import packet
from scripts.r38_past_scans import pack
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def calendar(root: Path) -> list[dict]:
    """Alternate 06Z/18Z near the midpoint of successive systematic intervals."""
    prior = json.loads((root / "obs/origins-2025.json").read_text())
    used = np.array([issue_hour(row["stamp"]) for row in prior])
    regular = [issue_hour(row["stamp"]) for row in prior if row["calendar"]]
    with np.load(root / "obs/moorings-2025.npz") as a:
        start = int(a["first"])
        p = a["obs"][:, :, 0]
    out = []
    for i, hour in enumerate(regular[:-1]):
        h = hour + (42 if i % 2 == 0 else 54)
        if np.abs(used - h).min() < 24:
            continue
        idx = h - start
        if idx < 7 or idx + 18 >= len(p) or h % 24 not in (6, 18):
            raise ValueError("Incompatible 2025 calendar")
        now, previous = p[idx - 1], p[idx - 7]
        low = bool(np.any((now < 1005) | ((now < 1012) & (previous - now >= 4))))
        stamp = datetime.fromtimestamp(h * 3600, UTC)
        out.append({"stamp": f"{stamp:%Y%m%d%H}", "low": low, "calendar": True})
    return out


def prepare(root: Path) -> tuple[Path, list]:
    rows = calendar(root)
    dest = root / "offhours"
    for key in ("obs", "archive/history", "archive/goes", "offtime"):
        (dest / key).mkdir(parents=True, exist_ok=True)
    plan = dest / "obs/origins-2025.json"
    if plan.exists() and json.loads(plan.read_text()) != rows:
        raise ValueError("Off-hour calendar changed")
    plan.write_text(json.dumps(rows, indent=2))
    shutil.copyfile(root / "obs/moorings-2025.npz", dest / "obs/moorings-2025.npz")
    LOG.info(
        "Off-hour sample %d launches, %d at 06Z, %d low pressure",
        len(rows),
        sum(r["stamp"].endswith("06") for r in rows),
        sum(r["low"] for r in rows),
    )
    return dest, rows


def thermal(t: datetime, path: Path, pool: ThreadPoolExecutor) -> None:
    """Use separate observed east / west motion estimates, then merge."""
    if path.exists():
        return
    first = t - timedelta(hours=1)
    e0, a, ka = packet(first, pool, east=True)
    e1, b, kb = packet(t, pool, east=True)
    w0, c, kc = packet(first, pool)
    w1, d, kd = packet(t, pool)
    merged = np.where(
        abi._PREFER_WEST,
        np.where(np.isfinite(w1), w1, e1),
        np.where(np.isfinite(e1), e1, w1),
    )
    winds = {}
    for band in flow.FLOW_BANDS:
        i = abi.BANDS.index(band)
        winds[band] = flow.composite_side_flows(
            e0[i], e1[i], b[i, 0] - a[i, 0], w0[i], w1[i], d[i, 0] - c[i, 0]
        )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        issue=int(t.timestamp() // 3600),
        keys=[ka, kb, kc, kd],
        clocks=[a, b, c, d],
        ir=abi.encode_bt_u8(merged),
        motion=flow.pack_cycle_flow_u8(winds),
    )
    tmp.replace(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument(
        "--training",
        action="store_true",
        help="Use the separate 2021–24 training calendar",
    )
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    cv2.setNumThreads(1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if opt.training:
        dest = opt.root / "train06"
        for key in ("archive/history", "archive/goes", "offtime"):
            (dest / key).mkdir(exist_ok=True, parents=True)
        rows = []
        for year in (2024, 2023, 2022, 2021):
            data = json.loads((dest / "obs" / f"origins-{year}.json").read_text())
            if any(
                not a["stamp"].startswith(str(year))
                or a["stamp"][-2:] not in ("06", "18")
                for a in data
            ):
                raise ValueError("Outside the 06/18Z training split")
            rows.extend(data)
    else:
        dest, rows = prepare(opt.root)
    if opt.prepare:
        return
    start = time.monotonic()
    n = 0
    with ThreadPoolExecutor(3) as pool:
        for row in rows:
            stamp = row["stamp"]
            t = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)
            try:
                thermal(t, dest / "offtime" / f"{stamp}.npz", pool)
                geo.archive(dest / "archive/goes", t, pool)
                pack(stamp, dest / "archive/history", pool)
            except (
                OSError,
                ValueError,
                KeyError,
                ParseError,
                requests.RequestException,
            ) as exc:
                LOG.warning("%s %s", stamp, str(exc)[:130])
                continue
            n += 1
            LOG.info("%s %d in %.1fs", stamp, n, time.monotonic() - start)
            if opt.limit and n >= opt.limit:
                return
    LOG.info("Complete %d in %.1fs", n, time.monotonic() - start)


if __name__ == "__main__":
    main()
