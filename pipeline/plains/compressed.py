"""Lossless, random-access storage for continental forecast grids.

Each field has one file. The fixed table maps (forecast hour, cell block)
to a checksummed Zstandard frame. Within each block, store signed 16-bit
differences modulo 65536, separating the low and high bytes. This preserves
the missing sentinel and every valid code exactly. During publication a reader
uses only finished rows listed in the atomic grid index. The final repack
replaces a whole file while existing readers retain their original handle.
"""

from __future__ import annotations

import fcntl
import mmap
import os
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np
import zstandard as zstd

from .pointio import random_access

FORMAT = "delta16-zstd-v1"
BLOCK = 8192
HEADER = struct.Struct("<8sIII")
MAGIC = b"WXGRID01"
INDEXED = b"WXGRID02"
CODE = np.dtype("<i2")
OFFSET = np.dtype("<u8")


class Storage:
    def __init__(self, folder: Path, cells: int, horizon: int) -> None:
        if cells < 1 or not 1 <= horizon <= 84:
            raise ValueError("Invalid numerical grid dimensions")
        self.folder, self.cells = folder, cells
        self.rows = horizon + 1
        self.blocks = (cells + BLOCK - 1) // BLOCK
        self.row_bytes = (self.blocks + 1) * OFFSET.itemsize
        self.first = HEADER.size + self.row_bytes * self.rows
        self.header = HEADER.pack(MAGIC, cells, self.rows, BLOCK)
        self.indexed = HEADER.pack(INDEXED, cells, self.rows, BLOCK)
        self.index_end = HEADER.size + self.blocks * (self.rows + 1) * OFFSET.itemsize

    def path(self, name: str) -> Path:
        if not name or not name.replace("_", "").isalnum():
            raise ValueError("Invalid field name")
        return self.folder / f"{name}.z16"

    def _row(self, h: int) -> int:
        if not 0 <= h < self.rows:
            raise ValueError("Invalid numerical grid hour")
        return HEADER.size + h * self.row_bytes

    def write(self, name: str, h: int, values: np.ndarray) -> None:
        if values.shape != (self.cells,) or values.dtype != CODE:
            raise ValueError("Unexpected grid encoding")
        pos = self._row(h)
        changes = np.empty_like(values)
        np.subtract(values[1:], values[:-1], out=changes[1:])
        changes[::BLOCK] = values[::BLOCK]
        streams = np.ascontiguousarray(changes.view(np.uint8).reshape(-1, 2).T)
        encoder = zstd.ZstdCompressor(level=1, write_checksum=True)
        frames = [
            encoder.compress(streams[:, i : i + BLOCK].tobytes()) for i in range(0, self.cells, BLOCK)
        ]
        ends = np.cumsum([0, *map(len, frames)], dtype=OFFSET)
        # Workers finish in arbitrary order. Lock only the short append and
        # index write for this field, never compression or a different field.
        fd = os.open(self.path(name), os.O_RDWR | os.O_CREAT, 0o644)
        with os.fdopen(fd, "r+b") as file:
            fcntl.flock(fd, fcntl.LOCK_EX)
            end = file.seek(0, os.SEEK_END)
            if not end:
                file.write(self.header)
                file.truncate(self.first)
            elif self._check(file):
                raise ValueError("Cannot append to a finalized grid")
            file.seek(pos)
            if file.read(self.row_bytes) != bytes(self.row_bytes):
                raise ValueError("Duplicate grid hour")
            ends += file.seek(0, os.SEEK_END)
            file.write(b"".join(frames))
            file.seek(pos)
            file.write(ends.tobytes())

    def _check(self, file: BinaryIO) -> bool:
        file.seek(0)
        header = file.read(HEADER.size)
        if header == self.indexed:
            return True
        if header != self.header:
            raise ValueError("Grid header does not match run")
        return False

    def check_row(self, name: str, h: int) -> None:
        """Check one immutable row while other workers can be appending later hours."""
        with self.path(name).open("rb") as file:
            if self._check(file):
                raise ValueError("Already packed grid")
            file.seek(self._row(h))
            offsets = np.frombuffer(file.read(self.row_bytes), OFFSET)
            if (
                len(offsets) != self.blocks + 1
                or offsets[0] < self.first
                or offsets[-1] > os.fstat(file.fileno()).st_size
                or np.any(offsets[1:] <= offsets[:-1])
            ):
                raise ValueError(f"Incomplete compressed row {name} F{h:02d}")

    def finalize(self, name: str, hours: list[int]) -> None:
        """Group the already compressed frames for one location into contiguous reads."""
        self.verify(name, hours)
        path = self.path(name)
        tmp = path.with_suffix(".packing")
        with path.open("rb") as original:
            if self._check(original):
                return
            table = np.frombuffer(original.read(self.row_bytes * self.rows), OFFSET).reshape(self.rows, -1)
            sizes = np.diff(table, axis=1).T
            index = np.empty((self.blocks, self.rows + 1), OFFSET)
            index[:, 1:] = self.index_end + np.cumsum(sizes.ravel()).reshape(sizes.shape)
            index[0, 0] = self.index_end
            index[1:, 0] = index[:-1, -1]
            # Read a field sequentially once instead of seeking between hours.
            payload = memoryview(original.read())
            with tmp.open("wb") as dest:
                dest.write(self.indexed)
                dest.write(index.tobytes())
                for b in range(self.blocks):
                    frames = [
                        payload[int(table[h, b]) - self.first : int(table[h, b + 1]) - self.first]
                        for h in hours
                    ]
                    dest.write(b"".join(frames))
                if dest.tell() != int(index[-1, -1]):
                    raise ValueError(f"Incomplete compressed field {name}")
        tmp.replace(path)
        self.verify(name, hours)

    def verify(self, name: str, hours: list[int]) -> None:
        """Check exact byte coverage and the full time index without inflating frames."""
        with self.path(name).open("rb") as file:
            if self._check(file):
                table = np.frombuffer(file.read(self.index_end - HEADER.size), OFFSET).reshape(
                    self.blocks, -1
                )
                active = np.zeros(self.rows, bool)
                active[hours] = True
                if (
                    not hours
                    or np.flatnonzero(active).tolist() != hours
                    or table[0, 0] != self.index_end
                    or table[-1, -1] != file.seek(0, os.SEEK_END)
                    or np.any(table[:, 1:] < table[:, :-1])
                    or np.any((table[:, 1:] > table[:, :-1]) != active)
                    or np.any(table[1:, 0] != table[:-1, -1])
                ):
                    raise ValueError(f"Invalid grid index for {name}")
                return
            table = np.frombuffer(file.read(self.row_bytes * self.rows), OFFSET).reshape(self.rows, -1)
            used = np.flatnonzero(table.any(axis=1))
            if not hours or hours != used.tolist():
                raise ValueError(f"Unexpected {name} coverage")
            rows = table[used]
            rows = rows[np.argsort(rows[:, 0])]
            if (
                rows[0, 0] != self.first
                or rows[-1, -1] != file.seek(0, os.SEEK_END)
                or np.any(rows[:, 1:] <= rows[:, :-1])
                or np.any(rows[1:, 0] != rows[:-1, -1])
            ):
                raise ValueError(f"Missing or overlapping data for {name}")

    def _block(self, source: mmap.mmap, decoder: zstd.ZstdDecompressor, h: int, block: int) -> np.ndarray:
        pos = self._row(h)
        if source[:8] == INDEXED:
            at = HEADER.size + ((self.rows + 1) * block + h) * OFFSET.itemsize
            first = self.index_end
        else:
            at = pos + block * OFFSET.itemsize
            first = self.first
        start, end = struct.unpack_from("<QQ", source, at)
        n = min(BLOCK, self.cells - block * BLOCK)
        if not first <= start < end <= len(source) or end - start > 2 * n + 256:
            raise ValueError("Missing or truncated compressed frame")
        return self._decode(decoder, source[start:end], n)

    @staticmethod
    def _decode(decoder: zstd.ZstdDecompressor, frame: bytes, n: int) -> np.ndarray:
        try:
            if zstd.frame_content_size(frame) != n * 2:
                raise ValueError("Invalid block dimensions")
            raw = decoder.decompress(frame, max_output_size=n * 2, allow_extra_data=False)
        except zstd.ZstdError as exc:
            raise ValueError("Corrupt numerical grid") from exc
        return np.frombuffer(raw, np.uint8).reshape(2, n)

    def read(self, name: str, h: int) -> np.ndarray:
        result = np.empty(self.cells, CODE)
        decoder = zstd.ZstdDecompressor()
        with self.path(name).open("rb") as file:
            indexed = self._check(file)
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as source:
                if indexed and hasattr(source, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                    # Each next block skips a whole time series on disk.
                    source.madvise(mmap.MADV_RANDOM)
                for b in range(self.blocks):
                    block = result[b * BLOCK : (b + 1) * BLOCK]
                    block.view(np.uint8).reshape(-1, 2)[:] = self._block(source, decoder, h, b).T
                    np.cumsum(block, dtype=CODE, out=block)
        return result

    def stripe(self, name: str, hours: list[int], first: int, stop: int) -> np.ndarray:
        """Decode a contiguous range of cell blocks for every requested hour.

        Used in the complete numerical audit. Read each frame once in physical
        order, bounding RAM independently of the national grid size.
        """
        if not 0 <= first < stop <= self.blocks:
            raise ValueError("Invalid grid block interval")
        width = min(self.cells, stop * BLOCK) - first * BLOCK
        result = np.empty((len(hours), width), CODE)
        decoder = zstd.ZstdDecompressor()
        with self.path(name).open("rb") as file:
            self._check(file)
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as source:
                for b in range(first, stop):
                    start = (b - first) * BLOCK
                    column = result[:, start : start + BLOCK]
                    for row, h in zip(column, hours, strict=True):
                        row.view(np.uint8).reshape(-1, 2)[:] = self._block(source, decoder, h, b).T
                    np.cumsum(column, axis=1, dtype=CODE, out=column)
        return result

    def series(self, name: str, hours: list[int], index: int) -> np.ndarray:
        """Read only the point's frames, allowing other requests to run during I/O.

        While a run grows, these frames are scattered across the field file.
        Mapping them causes speculative reads of unrelated cells on every hour.
        After final packing the whole time series is one bounded read. Opening
        the file once keeps its header and data on the same side of a repack.
        """
        if not 0 <= index < self.cells:
            raise ValueError("Invalid cell")
        b, relative = divmod(index, BLOCK)
        result = np.empty(len(hours), CODE)
        if not hours:
            return result
        n = min(BLOCK, self.cells - b * BLOCK)
        limit = 2 * n + 256
        decoder = zstd.ZstdDecompressor()
        with self.path(name).open("rb", buffering=0) as file:
            indexed = self._check(file)
            fd = file.fileno()
            random_access(fd)
            size = os.fstat(fd).st_size
            if indexed:
                width = (self.rows + 1) * OFFSET.itemsize
                start = HEADER.size + b * width
                table = os.pread(fd, width, start)
                if len(table) != width:
                    raise ValueError("Truncated point index")
                offsets = struct.unpack(f"<{self.rows + 1}Q", table)
            spans = []
            for h in hours:
                pos = self._row(h)
                if indexed:
                    left, right = offsets[h], offsets[h + 1]
                else:
                    pair = os.pread(fd, 16, pos + b * OFFSET.itemsize)
                    if len(pair) != 16:
                        raise ValueError("Truncated point index")
                    left, right = struct.unpack("<QQ", pair)
                first = self.index_end if indexed else self.first
                if not first <= left < right <= size or right - left > limit:
                    raise ValueError("Missing or truncated compressed frame")
                spans.append((left, right))
            if indexed:
                start = min(left for left, _ in spans)
                length = max(right for _, right in spans) - start
                if length > limit * self.rows:
                    raise ValueError("Invalid point index")
                data = os.pread(fd, length, start)
            for j, (left, right) in enumerate(spans):
                frame = data[left - start : right - start] if indexed else os.pread(fd, right - left, left)
                if len(frame) != right - left:
                    raise ValueError("Truncated compressed frame")
                delta = self._decode(decoder, frame, n)
                low, high = delta[:, : relative + 1].sum(axis=1, dtype=np.int64)
                result[j] = ((low + 256 * high + 32768) % 65536) - 32768
        return result
