"""Bound the memory occupied by rolling, full-precision national inputs."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryFile

import numpy as np


class HistoryBuffer:
    """File-backed ring shared across render forks, removed on the last close.

    The publisher writes one row at a time. Readers can keep a row only until
    the next wrap. TemporaryFile leaves no named scratch files on a crash.
    """

    def __init__(self, directory: Path, length: int) -> None:
        if length < 1:
            raise ValueError("Empty history buffer")
        self.directory = directory
        self.length = length
        self.rows: np.memmap | None = None
        self.next_slot = 0

    def put(self, values: np.ndarray) -> np.ndarray:
        if self.rows is None:
            with TemporaryFile(dir=self.directory) as file:
                self.rows = np.memmap(
                    file, dtype=values.dtype, mode="w+", shape=(self.length, *values.shape)
                )
        if self.rows.shape[1:] != values.shape or self.rows.dtype != values.dtype:
            raise ValueError("Inconsistent forecast history")
        row = self.rows[self.next_slot]
        np.copyto(row, values)
        self.next_slot = (self.next_slot + 1) % self.length
        return np.asarray(row)
