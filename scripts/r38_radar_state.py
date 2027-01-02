"""Build issue-time observations independently of the radar verification packets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import pacific_radar_state as radar
from scripts.r38_examples import initial
from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)


def build(root: Path) -> None:
    folder = root / "seeds"
    folder.mkdir(parents=True, exist_ok=True)
    for sub in (root, root / "storms", root / "train06"):
        count = 0
        for scene in sorted((sub / "ncr").glob("202[1-5]??????")):
            if not scene.is_dir():
                continue
            tick = issue_hour(scene.name)
            name = folder / f"{scene.name}.npz"
            packet = initial(sub, scene.name)
            x = np.rint(255 * radar.state(packet, tick)).astype("u1")
            if name.exists():
                with np.load(name) as old:
                    if (
                        old["version"].item() != radar.VERSION
                        or old["issue"].item() != tick
                        or not np.array_equal(x, old["observed"])
                    ):
                        raise ValueError("Conflicting archived analyses")
            else:
                np.savez_compressed(name, issue=tick, version=radar.VERSION, observed=x)
            count += 1
        LOG.info("Prepared %s launch pairs from %s", count, sub)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO)
    build(parser.parse_args().root)
