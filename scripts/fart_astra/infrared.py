"""Accept incomplete earlier ABI coverage as measured, retaining missing data.

For each current issue the full paired IR and WV receipt is mandatory.
Do not shift any observation forward or backward to close an archive gap.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_astra import archive

LOG = logging.getLogger(__name__)


def collect(root: Path, cache: Path) -> str:
    index = archive.inventory(root)
    out = {}
    for t in archive.CALENDAR:
        for tick in (t, t - 1, t - 2):
            src = archive.choose(root, cache, t, tick, index[str(t)], "abi")
            if tick != t and not src.exists():
                with patch.object(archive.abi, "MIN_COVERAGE", 0.2):
                    _, status = archive.abi.fetch((tick, tick, 0), folder=cache / "abi")
                if status not in ("missing", "saved", "exists"):
                    raise ValueError(status)
                LOG.info("Partial sensor %d, %s", tick, status)
            if tick != t and not src.exists():
                out[str(tick)] = None
                continue
            with np.load(src, allow_pickle=False) as z:
                archive.satellite.check(z, tick)
            out[str(tick)] = f.hash_file(src)
    return f.record(
        cache / "abi-history.json", {"source": archive.HISTORY, "inventory": out}
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("cache", type=Path)
    LOG.info("Archived satellite receipt %s", collect(**vars(p.parse_args())))
