"""Build a content-addressed probability release without enabling it on the publisher."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.plains import companions, wet_release
from scripts.fart_moisture.forecasts import BASE

LOG = logging.getLogger(__name__)
VERSION = "fart-wet-day-v1"
DOCS = Path(__file__).resolve().parents[2] / "docs"


def prepare(folder: Path) -> dict:
    """Reproduce the three payloads directly from the checked-in records."""
    shutil.copyfile(DOCS / "fart-water-lock-20261227.json", folder / "fit.json")
    for source in wet_release.GAUGES:
        shutil.copyfile(
            DOCS / f"fart-wet-{source}-20261227.json", folder / f"{source}.json"
        )
    report = wet_release.verification()
    (folder / "verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    raw = {
        file: companions.digest(folder / file)
        for file in (*report["files"], "verification.json")
    }
    wet_release.validate(folder, report, companions.digest(BASE / "manifest.json"), raw)
    return raw


def package() -> str:
    """Stage the optional companion or verify that it is already present."""
    now = int(time.time() // 3600)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files = prepare(folder)
        target = BASE.parent / VERSION
        if target.exists():
            key = companions.digest(target / "manifest.json")
            info, _ = companions.check(target, "wet_day", BASE, key, now)
            if info["files"] != files:
                raise ValueError("Another release has this name")
        else:
            key = companions.package(folder, "wet_day", BASE, VERSION, now)
    LOG.info("Verified %s %s", VERSION, key)
    return key


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    package()
