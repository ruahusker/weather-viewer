"""Pair existing 2025 fine forecasts with their causal rain-phase tracers.

The phase and source ablations have an identical Structure.support path.
Reuse that output without re-running atmospheric initialization. This reads
no later radar and does not simulate the source model's echo probabilities.
Use direct native-grid replays for final scoring.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_renewal as renewal
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def prepare(root: Path, network: str, tracer: str, dest: str) -> None:
    folder = root / "probability"
    base = folder / network
    out = folder / dest
    source = root / tracer
    meta = json.loads((base / "models.json").read_text())
    if (
        not meta.get("distribution")
        or not meta.get("native")
        or meta.get("renewal")
        or not meta.get("gradient")
    ):
        raise ValueError("Expected the original 3 km rain forecast")
    out.mkdir(parents=True, exist_ok=True)
    definition = {**meta, "renewal": ["phase", renewal.VERSION], "tracer": tracer}
    manifest = out / "models.json"
    if manifest.exists() and json.loads(manifest.read_text()) != definition:
        raise ValueError("Conflicting phase settings")
    manifest.write_text(json.dumps(definition, indent=2))
    launches = sorted(base.glob("2025??????.npz"))
    for i, path in enumerate(launches):
        stamp = path.stem
        saved = out / path.name
        if saved.exists():
            continue
        scene = json.loads((source / f"{stamp}.json").read_text())
        if (
            scene["issue"] != issue_hour(stamp)
            or scene["source"] != renewal.SOURCE_VERSION
            or scene["renewal"] != ["source", renewal.VERSION]
            or any(
                meta.get(key) != value
                for key, value in scene.items()
                if key not in {"version", "issue", "start", "source", "renewal"}
            )
        ):
            raise ValueError(f"Different circulation for {stamp}")
        with np.load(path) as f:
            if int(f["issue"]) != scene["issue"] or not np.array_equal(
                scene["start"], f["start"]
            ):
                raise ValueError(f"Different launch times for {stamp}")
            support = np.load(source / "evidence" / f"{stamp}.npy")
            if support.shape != f["evidence"].shape or support.dtype != np.int8:
                raise ValueError("Invalid transported texture")
            tmp = saved.with_suffix(".partial.npz")
            np.savez_compressed(
                tmp,
                issue=f["issue"],
                start=f["start"],
                prob=f["prob"],
                evidence=support,
            )
            tmp.replace(saved)
        if i % 20 == 0:
            LOG.info("Transferred %d/%d", i + 1, len(launches))
    if not launches:
        raise ValueError("Missing calibration forecasts")
    LOG.info("Complete %d", len(launches))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("network")
    parser.add_argument("tracer")
    parser.add_argument("dest")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare(**vars(parser.parse_args()))
