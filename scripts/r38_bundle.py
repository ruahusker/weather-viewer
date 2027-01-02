"""Freeze an explicit set of Pacific network weights, without activating anything."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from pipeline.plains import pacific_confidence, pacific_survival
from pipeline.plains.pacific_echo import Settings
from pipeline.plains.pacific_regional import VERSION, Bundle, sha

LOG = logging.getLogger(__name__)


def package(
    root: Path,
    dest: Path,
    *,
    name: str,
    net: str,
    calibration: str,
    spectral: str,
    renewal: str | None,
    lifecycle: str | None = None,
    life_gain: float = 0.55,
    innovation: bool = False,
    graph: str | None = None,
    survival: Path | None = None,
    freeze: Path | None = None,
) -> str:
    if not all(
        s.isalnum()
        for s in [
            name,
            net,
            calibration,
            spectral,
            lifecycle or "none",
            graph or "none",
        ]
    ):
        raise ValueError("Expected release identifiers")
    source = root / "work"
    files = {
        "settings.json": root / "settings" / (calibration + ".json"),
        "cloud.pt": source / "cloud.pt",
        "steer.pt": source / "flowWater/steer.pt",
        "motion.pt": source / "rainA/motion.pt",
        "spectral.pt": source / spectral / "spectral.pt",
        "decoder.pt": source / net / "best.pt",
    }
    if graph:
        files["graph.pt"] = source / graph / "graph.pt"
    if lifecycle:
        files["lifecycle.pt"] = source / lifecycle / "lifecycle.pt"
    if Settings.read(files["settings.json"]).lifetime is not None:
        if lifecycle != "seedChange" or not innovation:
            raise ValueError("Expected the paired radar increment")
        files["lifetime.pt"] = source / "seedDrift" / "lifecycle.pt"
    cfg = {
        "version": VERSION,
        "candidate": name,
        "net": net,
        "settings": calibration,
        "renewal": renewal,
        "life_gain": life_gain,
        "innovation": innovation,
        "lifecycle": lifecycle,
        "graph": graph,
        "spectral": spectral,
        "files": {k: sha(v) for k, v in files.items()},
    }
    if (survival is None) != (freeze is None):
        raise ValueError("Specify both the survival weights and frozen settings")
    if survival is not None:
        if calibration != "harbor" or not innovation or graph or renewal != "phase":
            raise ValueError("Unexpected survival precursor")
        frozen = json.loads(freeze.read_text())
        if (
            sha(survival) != frozen["net"]
            or frozen["version"] != pacific_survival.VERSION
        ):
            raise ValueError("Different survival checkpoint")
        pacific_survival.load(survival)
        files["survival.pt"] = survival
        cfg["files"]["survival.pt"] = frozen["net"]
        cfg["survival"] = {
            "point": frozen["point"],
            "version": frozen["version"],
            "features": pacific_confidence.VERSION,
            "freeze": sha(freeze),
        }
    dest.mkdir(parents=True, exist_ok=False)
    for leaf, path in files.items():
        shutil.copyfile(path, dest / leaf)
    manifest = dest / "release.json"
    manifest.write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n")
    pin = sha(manifest)
    Bundle.open(dest, pin)
    return pin


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("name")
    p.add_argument("--net", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--spectral", default="sigFour")
    p.add_argument("--renewal", choices=["phase", "source", "fade", "both"])
    p.add_argument("--lifecycle")
    p.add_argument("--innovation", action="store_true")
    p.add_argument("--life-gain", type=float, default=0.55)
    p.add_argument("--graph")
    p.add_argument("--survival", type=Path)
    p.add_argument("--freeze", type=Path)
    arg = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    pin = package(**vars(arg))
    LOG.info("Bundle %s SHA256 %s", arg.dest, pin)


if __name__ == "__main__":
    main()
