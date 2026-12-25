"""Small, strided point reads from the national maps."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


def random_access(fd: int) -> None:
    """Prevent speculative multi-megabyte reads on a single request's descriptor."""
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            # Advisory only. Some filesystems do not implement this hint.
            pass


def point_rows(
    path: Path, cells: int, index: int, hours: range, count: int, dtype: str
) -> np.ndarray:
    """Copy one cell per hour from an append-only (time, cell, channel) file."""
    if not 0 <= index < cells or count <= 0 or hours.start < 0 or hours.step != 1:
        raise ValueError("Invalid point series")
    width = np.dtype(dtype).itemsize * count
    with path.open("rb", buffering=0) as file:
        fd = file.fileno()
        random_access(fd)
        if os.fstat(fd).st_size < hours.stop * cells * width:
            raise ValueError("Incomplete point series")
        raw = b"".join(os.pread(fd, width, (h * cells + index) * width) for h in hours)
    if len(raw) != len(hours) * width:
        raise ValueError("Truncated point series")
    return np.frombuffer(raw, dtype=dtype).reshape(len(hours), count).copy()
