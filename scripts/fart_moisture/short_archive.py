"""Pin finished, public forecast grids for a limited verification sample.

The snapshot shares files while they are in normal retention. Keep the few
selected parameters available after expiry without a second full model run.
Record the rendering times separately from the eventual full-run publication.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)
FIELDS = (
    "reflectivity",
    "base_echo",
    "refl_1km",
    "echo_20dbz",
    "echo_35dbz",
    "echo_45dbz",
    "pop_1h",
    "precip",
    "rain_ge010",
    "rain_ge050",
)
EDGE = ("reflectivity", "refl_1km")


def retain(root: Path, marker: str, base: Path) -> None:
    start = datetime.strptime(marker, "%Y%m%d%H").replace(tzinfo=UTC)
    if marker != start.strftime("%Y%m%d%H"):
        raise ValueError("Unexpected launch identifier")
    render = base / "rendered" / "plains" / marker
    source = base / "plains" / "grids" / marker
    folder = root / "short" / marker
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / "receipt.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    info = json.loads((render / "run_meta.json").read_bytes())
    if (
        info["run_id"] != marker
        or not info["is_complete"]
        or info["completed_fxx"] != list(range(85))
        or datetime.fromisoformat(info["init_time"]) != start
    ):
        raise ValueError("This is not a complete FART issue")
    record = {
        "issued": marker,
        "complete": info["published_at"],
        "grids": {},
        "rendered": {},
    }
    for key in EDGE:
        events = []
        for h in range(13):
            frame = render / key / f"f{h:02d}.webp"
            when = datetime.fromtimestamp(frame.stat().st_mtime, UTC)
            if when < start or when > datetime.fromisoformat(
                info["published_at"]
            ) + timedelta(minutes=1):
                raise ValueError("Unexpected rendering time")
            events.append(
                {
                    "render": when.isoformat(),
                    "sha256": sha(frame),
                    "before_valid": when < start + timedelta(hours=h),
                }
            )
        record["rendered"][key] = events
    selected = [
        source / "index.json",
        render / "run_meta.json",
        *[source / f"{key}.z16" for key in FIELDS],
    ]
    for f in selected:
        dest = folder / f.name
        if not dest.exists():
            dest.hardlink_to(f)
        if not dest.samefile(f):
            raise ValueError("Earlier private copy does not match the issue")
        record["grids"][f.name] = sha(f)
    tmp = receipt.with_suffix(".part")
    tmp.write_text(json.dumps(record, sort_keys=True, indent=1) + "\n")
    tmp.replace(receipt)
    LOG.info("Preserved %s %s", marker, sha(receipt))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamps", nargs="+")
    p.add_argument("--data", type=Path, default=Path("data"))
    a = p.parse_args()
    for stamp in a.stamps:
        retain(a.root, stamp, a.data)
