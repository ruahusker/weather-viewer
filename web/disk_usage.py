"""WX Monitor storage totals, giving shared files to their live category first."""

from __future__ import annotations

import os
from pathlib import Path

FileID = tuple[int, int]


def tree_bytes(
    path: Path,
    skip_prefixes: tuple[Path, ...] = (),
    *,
    counted: set[FileID] | None = None,
    allocated: bool = False,
) -> int:
    """Count regular files once per snapshot. Ignore symlinks and expiring paths."""
    seen = counted if counted is not None else set()
    skip = {os.path.normpath(item) for item in skip_prefixes}
    root = os.path.normpath(path)
    if root in skip or path.is_symlink():
        return 0
    total = 0
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as entries:
                for entry in entries:
                    try:
                        if entry.path in skip:
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            info = entry.stat(follow_symlinks=False)
                            # Only files with multiple names need space in the set.
                            # A link can also disappear during a rotating publication.
                            identity = (info.st_dev, info.st_ino)
                            if identity in seen:
                                continue
                            if info.st_nlink > 1:
                                seen.add(identity)
                            if allocated and hasattr(info, "st_blocks"):
                                total += info.st_blocks * 512
                            else:
                                total += info.st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def breakdown(
    data: Path,
    rendered: Path,
    grib: Path,
    satellite_maps: Path,
    satellite_cache: Path,
    radar_maps: Path,
    radar_cache: Path,
    logs: Path,
) -> dict[str, int]:
    """Measure allocated file bytes across disjoint categories in a single scan."""
    counted: set[FileID] = set()

    def size(path: Path, *skip: Path) -> int:
        return tree_bytes(path, skip, counted=counted, allocated=True)

    plains = data / "plains"
    grids = plains / "grids"
    plains_maps = rendered / "plains"
    studies = data / "performance"
    regrid = data / "regrid_cache"
    quarantine = data / "quarantine"
    # Operational data takes precedence over experimental snapshots. If a run
    # expires while still pinned by an experiment, its bytes move to that row
    # on the next scan, with no special knowledge of retention dates.
    items = {
        "plains_forecasts": size(grids) + size(plains_maps),
        "model_rendered": size(rendered, plains_maps, satellite_maps, radar_maps),
        "satellite_rendered": size(satellite_maps),
        "radar_rendered": size(radar_maps),
        "grib_cache": size(grib),
        "satellite_cache": size(satellite_cache),
        "radar_cache": size(radar_cache),
        "regrid_cache": size(regrid),
        "quarantine": size(quarantine),
        "plains_work": size(plains, grids),
    }
    try:
        experiments = (
            tuple(
                path
                for path in studies.iterdir()
                if path.name.startswith(("fart-", "plains-"))
                and path.is_dir()
                and not path.is_symlink()
            )
            if not studies.is_symlink()
            else ()
        )
    except OSError:
        experiments = ()
    items["plains_research"] = sum(size(folder) for folder in experiments)
    items["benchmarks"] = size(studies, *experiments)
    items["other_data"] = size(
        data,
        rendered,
        grib,
        satellite_cache,
        radar_cache,
        regrid,
        quarantine,
        plains,
        studies,
        logs,
    )
    items["logs"] = size(logs)
    items["tracked_total"] = sum(items.values())
    return items
