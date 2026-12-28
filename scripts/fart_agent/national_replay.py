"""Check a second machine against the sealed M5 fields, without changing them."""

from __future__ import annotations

import argparse
import logging
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import cost, issue, replay
from scripts.fart_agent import files as f
from scripts.fart_agent import national_evaluate as check
from scripts.fart_agent import national_issue as trial
from scripts.fart_agent import national_water as w

LOG = logging.getLogger(__name__)


def repeat(home: Path, proof: str, host: str) -> str:
    if host not in ("m1", "m5", "vibe"):
        raise ValueError("Unexpected test host")
    path = home / f"repeat-{host}.json"
    if path.exists() or path.is_symlink():
        raise ValueError("Repeat already recorded")
    cv2.setNumThreads(1)
    seal = check.sealed(home, proof)
    z, bands = trial.launch(home, check.PLAN, seal["packet"], seal["action"])
    before = time.monotonic()
    inputs = w.setup(z)
    setup = time.monotonic() - before
    timing = {}
    differences = {}
    for name in reversed(issue.ARMS):
        start = time.monotonic()
        fields, stats = w.advance(z["active"], inputs, bands if name == "agent" else [])
        trial.validate(stats)
        timing[name] = time.monotonic() - start
        with np.load(
            home / "forecast" / (name + ".npz"), allow_pickle=False
        ) as expected:
            differences[name] = replay.delta(expected, fields)
        del fields
    return f.record(
        path,
        {
            "host": host,
            "seal": proof,
            "source": f.hash_file(Path(__file__)),
            "architecture": platform.machine(),
            "numpy": np.__version__,
            "cv2": cv2.__version__,
            "setup_seconds": setup,
            "solve_seconds": timing,
            "deltas": differences,
            "peak_mib": cost.usage(),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    parser.add_argument("proof")
    parser.add_argument("host", choices=("m1", "m5", "vibe"))
    LOG.info("Repeat %s", repeat(**vars(parser.parse_args())))
