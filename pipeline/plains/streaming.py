"""Commit checked hours of an in-progress FART forecast in order.

Only the publisher writes the two manifests. The numerical files support
concurrent append to different time slots. Public image links refer only to
closed, validated render files. A single private lease identifies an interrupted
run, including a publisher killed by its wall-clock or memory limit.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .cities import CityValues
    from .grids import Writer

LOG = logging.getLogger(__name__)
LEASE = "updating.json"


def released_observations(stats: dict, through: int) -> dict:
    """Keep per-hour diagnostics in sync with maps even if workers are ahead."""
    result = dict(stats)
    for name in ("echo_changes", "echo_simulation", "volume_coverage", "phase_radar_cells"):
        if name in stats:
            result[name] = {h: values for h, values in stats[name].items() if int(h) <= through}
    return result


def _remove(folder: Path, staging: Path) -> None:
    if not folder.exists():
        return
    if not folder.is_dir() or folder.is_symlink():
        raise OSError("Refusing to detach an unexpected FART path")
    staging.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=staging, prefix="build-interrupted-") as tmp:
        folder.rename(Path(tmp) / folder.name)


def recover(private: Path, public: Path) -> None:
    """With the publication lock held, retire only our interrupted update."""
    lease = private / LEASE
    if not lease.is_file():
        return
    cycle = json.loads(lease.read_bytes())["run_id"]
    if not re.fullmatch(r"[0-9]{10}", cycle):
        raise ValueError("Invalid FART update lease")
    dest = public / cycle
    meta = dest / "run_meta.json"
    if meta.exists():
        fields = json.loads(meta.read_bytes())
        if fields.get("run_id") != cycle or fields.get("model") != "plains":
            raise ValueError("Unexpected publication record")
        if fields.get("is_complete") is True:
            lease.unlink()
            return
        if fields.get("updating") is not True:
            raise ValueError("Unrecognized incomplete forecast")
    LOG.warning("Withdrawing interrupted FART update %s", cycle)
    _remove(dest, public / ".staging")
    _remove(private / "grids" / cycle, private / "staging")
    lease.unlink()


def recover_idle(private: Path, public: Path) -> None:
    """Used by the supervisor after an abrupt exit. Never race an active writer."""
    if not (private / LEASE).is_file():
        return
    try:
        with (private / ".publish.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            recover(private, public)
    except BlockingIOError:
        return
    except (OSError, ValueError, KeyError):
        LOG.exception("Could not recover the interrupted FART update")


def assets(folder: Path, name: str, h: int) -> list[Path]:
    """List all the finished artifacts of this field, including optional vectors."""
    from .products import METERS, SHADED, WINDS

    path = folder / name / f"f{h:02d}.webp"
    result = [path]
    if name in WINDS:
        result.append(path.with_suffix(".wind.svg"))
    if name in SHADED:
        result.append(path.with_suffix(".level.svg"))
    if name in METERS or name == "mslp":
        result.append(path.with_suffix(".contours.json"))
    for file in result:
        if not file.is_file() or file.is_symlink() or file.stat().st_size < 20:
            raise ValueError(f"Missing or truncated map asset {file}")
    return result


class Updating:
    """Expose finished frames without copying rasters or private source observations."""

    def __init__(self, private: Path, public: Path, stamp: str) -> None:
        self.stamp = stamp
        self.dest = public / stamp
        self.grid = private / "grids" / stamp
        self.lease = private / LEASE
        if (
            not re.fullmatch(r"[0-9]{10}", stamp)
            or os.path.lexists(self.dest)
            or os.path.lexists(self.grid)
            or os.path.lexists(self.lease)
        ):
            raise ValueError("Run or publication lease already exists")
        tmp = self.lease.with_suffix(".tmp")
        tmp.write_text(json.dumps({"run_id": stamp}))
        tmp.replace(self.lease)
        self.through = -1

    def next_ready(self, writer: Writer) -> int:
        """Check for an unbroken prefix even when workers return out of order."""
        leads = set(writer.hours.get("temp_2m", ()))
        end = self.through
        # Release the final hour together with the full-cycle checks.
        while end + 1 in leads and end + 1 < writer.horizon:
            end += 1
        return end

    def _attach(self, source: Path, dest: Path) -> None:
        if dest.exists() and source.samefile(dest):
            return
        tmp = dest.with_name("." + dest.name + ".next")
        tmp.hardlink_to(source)
        tmp.replace(dest)

    def commit(
        self, source: Path, writer: Writer, cities: CityValues, report: dict, through: int
    ) -> None:
        """Link immutable frames, then publish the index and the run record last."""
        from . import phase
        from .products import PARAMETERS, WINDS
        from .profiles import SURFACE

        complete = through == writer.horizon
        if (
            through <= self.through or through > writer.horizon
            or writer.folder != self.grid or writer.storage is None
            or report["run_id"] != self.stamp
            or report["completed_fxx"] != list(range(through + 1))
            or report["is_complete"] != complete
        ):
            raise ValueError("Unaligned FART release")
        links = []
        for h in range(self.through + 1, through + 1):
            if report["plains"]["profiles"] and (
                (self.grid / SURFACE).stat().st_size < (h + 1) * writer.cells * 24
            ):
                raise ValueError("Incomplete surface anchors")
            for key, leads in writer.hours.items():
                if h not in leads:
                    continue
                if not complete:
                    writer.storage.check_row(key, h)
                if key in WINDS and h not in writer.hours.get(key + "_dir", ()):
                    raise ValueError("Missing wind direction")
                if key == "precip_phase" and (self.grid / phase.FILE).stat().st_size < h * writer.cells * 6:
                    raise ValueError("Missing phase probabilities")
                if key in PARAMETERS:
                    links.extend(assets(source, key, h))
        self.dest.mkdir(exist_ok=True)
        for path in links:
            dest = self.dest / path.relative_to(source)
            dest.parent.mkdir(exist_ok=True)
            dest.hardlink_to(path)
        for key in (
            ".kuchera-v1", "bounds.json", "observations.json", "verification.json",
            "extension.json", "growth.json", "simulation.json",
        ):
            if (source / key).is_file():
                self._attach(source / key, self.dest / key)
        cities.write(self.dest, self.stamp, through=through)
        writer.index(None if complete else through)
        self._attach(source / "run_meta.json", self.dest / "run_meta.json")
        self.through = through
        if complete:
            self.lease.unlink()
