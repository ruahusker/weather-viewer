"""Sample polar-orbit microwave passes alongside normal GOES processing.

A single low-priority child has a separate HDF5 runtime. Slow JPSS downloads
cannot hold a GOES worker, consume a render context or accumulate a backlog.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

LOG = logging.getLogger(__name__)
INTERVAL = 600
DEADLINE = 300


class MicrowaveTask:
    """Run one observation refresh at a time from the existing satellite loop."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.next_check = 0.0
        self.started = 0.0
        self.process: subprocess.Popen | None = None
        self.enabled = os.getenv("WX_ATMS_ENABLED", "1").lower() not in {
            "0",
            "false",
            "off",
        }

    def advance(self, now: float) -> None:
        if not self.enabled:
            return
        if self.process is not None:
            result = self.process.poll()
            if result is None:
                if now - self.started >= DEADLINE:
                    LOG.warning("ATMS refresh timed out. Releasing the satellite child")
                    try:
                        self.process.kill()
                    except ProcessLookupError:
                        pass
                return
            if result:
                LOG.warning(
                    "ATMS refresh returned %s. Next attempt at the usual interval",
                    result,
                )
            self.process = None
        if now < self.next_check:
            return
        self.next_check = now + INTERVAL
        self.started = now
        try:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "pipeline.atms_feed",
                    "--data",
                    str(self.data_dir),
                ],
                stdin=subprocess.DEVNULL,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
            )
        except OSError:
            LOG.exception("Could not start ATMS refresh")
