"""Low-priority hourly publisher. Run each cycle in a short-lived process."""

from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .coverage import HORIZON, NATIONAL
from .streaming import LEASE, recover_idle

LOG = logging.getLogger(__name__)
PUBLISHED = Path(__file__).resolve().parents[2] / "data" / "rendered" / "plains"
PRIVATE = PUBLISHED.parents[1] / "plains"
MINUTES = (16, 29, 43)
HEARTBEAT = 20
# The next collection starts at :16. Reserve two minutes for cleanup and
# never start a previous cycle once its observation hour has passed.
NATIONAL_WINDOW = timedelta(minutes=60 + MINUTES[0] - 2)


def record(path: Path, **fields: object) -> None:
    """Publish a tiny atomic monitor snapshot. Telemetry must not interrupt a forecast."""
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(dict(fields, updated=time.time()), allow_nan=False))
        tmp.replace(path)
    except OSError as exc:
        LOG.warning("Could not update %s: %s", path.name, exc)


def slot(now: datetime) -> tuple[str, int] | None:
    """Give observation feeds time to arrive and never backdate a late run."""
    if now.minute < MINUTES[0] or now.minute >= 52:
        return None
    opportunity = max(t for t in MINUTES if t <= now.minute)
    return now.strftime("%Y%m%d%H"), opportunity


def budget(now: datetime) -> int:
    """Bound each attempt by the next collection, including late retries."""
    elapsed = now.minute * 60 + now.second
    if NATIONAL:
        # Let the final grid checks use the entire publication window.
        # Still reserve one heartbeat and two minutes before the next issue.
        return int(NATIONAL_WINDOW.total_seconds()) - HEARTBEAT - elapsed
    return min(600, 3580 - elapsed)


def publication_window(
    cutoff: datetime, started: datetime, published: datetime, *, national: bool
) -> bool:
    """Only an on-time national launch may finish in the next UTC hour."""
    window = NATIONAL_WINDOW if national else timedelta(hours=1)
    return (
        cutoff <= started < cutoff + timedelta(hours=1)
        and started <= published < cutoff + window
    )


def supervise(command: list[str], seconds: float, heartbeat: Callable[[], None]) -> None:
    """Limit the whole render group, including children of a failed publisher."""
    deadline = time.monotonic() + seconds
    with subprocess.Popen(command, start_new_session=True) as job:
        try:
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(command, seconds)
                try:
                    code = job.wait(timeout=min(HEARTBEAT, left))
                except subprocess.TimeoutExpired:
                    heartbeat()
                    continue
                if code:
                    raise subprocess.CalledProcessError(code, command)
                return
        except BaseException:
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


def serve() -> None:
    attempted = None
    horizon = 84 if NATIONAL and os.getenv("WX_PLAINS_LONG_VERSION") else HORIZON
    last = {"horizon": horizon}
    LOG.info("Waiting for eligible FART observation cycles")
    while True:
        # A previous render child can still hold the publication lock during
        # a restart. Try again at every idle heartbeat, including outside a
        # launch window. A busy writer must not consume our retry slot.
        recover_idle(PRIVATE, PUBLISHED)
        now = datetime.now(UTC)
        ready = slot(now)
        if ready and ready != attempted and not (PRIVATE / LEASE).exists():
            attempted = ready
            stamp = ready[0]
            if not (PUBLISHED / stamp / "run_meta.json").exists():
                seconds = budget(now)
                LOG.info("Starting %s, opportunity +%dm", stamp, ready[1])
                last = {
                    "stamp": stamp,
                    "slot": ready[1],
                    "started": time.time(),
                    "state": "running",
                    "horizon": horizon,
                    "budget": seconds,
                }
                record(PRIVATE / "publisher.json", **last)
                try:
                    supervise(
                        [sys.executable, "-um", "pipeline.plains.publish"],
                        seconds,
                        lambda fields=last: record(PRIVATE / "publisher.json", **fields),
                    )
                    last["state"] = "complete"
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    recover_idle(PRIVATE, PUBLISHED)
                    last["state"] = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
                    LOG.error("FART %s did not finish: %s", stamp, exc)
                last["finished"] = time.time()
        record(PRIVATE / "publisher.json", **last)
        time.sleep(HEARTBEAT)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    serve()
