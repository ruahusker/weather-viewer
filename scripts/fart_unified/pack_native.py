"""Losslessly compress the private daily weather intermediates after map production.

This utility is confined to the per-launch native training or daily development
weather built by this study. It never handles reports, measurements, trained
weights, triplet inputs, map outputs, live forecasts, or shared artifacts.
Preserve the complete original NPZ bytes, including headers and NaN payloads.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import shutil
import struct
import zipfile
import zlib
from io import BytesIO
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import choices, native

LOG = logging.getLogger(__name__)
MAGIC = b"FART-native-delta-1\n"
MAX_BYTES = 96 * 2**20


def rearrange(raw: bytes, restore: bool) -> bytes:
    """Delta-code x-neighbors as unsigned words then store each byte lane together."""
    if not 0 < len(raw) <= MAX_BYTES:
        raise ValueError("Unexpected size")
    buf = bytearray(raw)
    stream = BytesIO(raw)
    with zipfile.ZipFile(stream) as z:
        names = {
            "weather.npy",
            "noise.npy",
            "mask.npy",
            "site.npy",
            "lead.npy",
            "issue.npy",
            "method.npy",
        }
        if set(z.namelist()) != names or len(z.infolist()) != len(names):
            raise ValueError("Not daily weather")
        for key in ("weather.npy", "noise.npy"):
            info = z.getinfo(key)
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError("Inputs must be uncompressed")
            i = info.header_offset
            start = i + 30 + sum(struct.unpack_from("<HH", raw, i + 26))
            stream.seek(start)
            if np.lib.format.read_magic(stream) != (1, 0):
                raise ValueError("Unexpected array version")
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
            fine = key == "weather.npy"
            width = 2 if fine else 4
            offset = stream.tell()
            words = np.dtype(f"<u{width}")
            if (
                fortran
                or dtype != np.dtype(f"<f{width}")
                or not shape
                or not 0 < shape[0] <= 128
                or shape[1:] != ((128, 128, 14) if fine else (128, 128))
                or offset + width * int(np.prod(shape)) != start + info.file_size
            ):
                raise ValueError("Incorrect array layout")
            view = np.ndarray(shape=shape, dtype=words, buffer=buf, offset=offset)
            if restore:
                a = view.view("u1").reshape(width, -1).T.copy().view(words)
                rows = a.reshape(shape[0], -1, 128, 128)
                u = np.cumsum(rows, axis=-1, dtype=words)
                view[:] = u.transpose(0, 2, 3, 1) if fine else u[:, 0]
            else:
                rows = view.transpose(0, 3, 1, 2) if fine else view
                delta = np.empty(rows.shape, dtype=words)
                delta[..., 0] = rows[..., 0]
                delta[..., 1:] = rows[..., 1:] - rows[..., :-1]
                view.view("u1").reshape(width, -1)[:] = (
                    delta.view("u1").reshape(-1, width).T
                )
    return bytes(buf)


def pack(data: bytes) -> bytes:
    return MAGIC + zlib.compress(rearrange(data, False), 1)


def unpack(data: bytes) -> bytes:
    if not data.startswith(MAGIC):
        raise ValueError("Unexpected file format")
    stream = zlib.decompressobj()
    raw = stream.decompress(data[len(MAGIC) :], MAX_BYTES + 1)
    if not stream.eof or stream.unused_data or len(raw) > MAX_BYTES:
        raise ValueError("Incorrect length")
    return rearrange(raw, True)


def swap(path: Path, expected: str, restore: bool) -> tuple[int, int]:
    packed = path.with_suffix(".npz.delta")
    if (
        path.is_symlink()
        or packed.is_symlink()
        or not path.stem.isdecimal()
        or len(expected) != 64
    ):
        raise ValueError("Unexpected weather file")
    original = unpack(packed.read_bytes()) if packed.exists() else path.read_bytes()
    if (
        hashlib.sha256(original).hexdigest() != expected
        or path.exists()
        and digest(path) != expected
    ):
        raise ValueError("Different original payload")
    if (
        restore
        and not path.exists()
        and shutil.disk_usage(path.parent).free < 25 * 2**30
    ):
        raise RuntimeError("Do not restore below storage reserve")
    source, dest = (packed, path) if restore else (path, packed)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        if tmp.is_symlink():
            raise ValueError("Temporary file is a link")
        with tmp.open("wb") as f:
            f.write(original if restore else pack(original))
            f.flush()
            os.fsync(f.fileno())
        if (tmp.read_bytes() if restore else unpack(tmp.read_bytes())) != original:
            raise ValueError("Verification failed before swap")
        tmp.replace(dest)
    if (dest.read_bytes() if restore else unpack(dest.read_bytes())) != original:
        raise ValueError("Round trip changed bytes")
    n = len(original)
    size = packed.stat().st_size if packed.exists() else 0
    if source.exists():
        source.unlink()
    return n, size


def run(root: Path, group: str, maps: str, restore: bool) -> None:
    ref = choices.Daily(root, group, maps)
    meta = archive.read(ref.folder / "method.json", ref.rec["method"])
    folder = ref.folder.parent / "native"
    if folder.is_symlink() or folder.resolve().relative_to(root.resolve()).parts != (
        "unified",
        group,
        "native",
    ):
        raise ValueError("Only current private weather folders are eligible")
    rec = archive.read(folder / "receipt.json", meta["origin"])
    src = archive.read(folder / "method.json", rec["method"])
    if (
        src["native"] != digest(Path(native.__file__))
        or src["group"] != group
        or set(rec["files"]) != set(ref.rec["files"])
    ):
        raise ValueError("Wrong forecast generation")
    for t in ref.issues:
        ref.get(t)
    original = compressed = 0
    files = {}
    for i, t in enumerate(ref.issues, 1):
        path = folder / f"{t}.npz"
        n, size = swap(path, rec["files"][str(t)], restore)
        original += n
        compressed += size
        if not restore:
            files[str(t)] = digest(path.with_suffix(".npz.delta"))
        if i % 250 == 0:
            LOG.info("Verified %d/%d", i, len(ref.issues))
    if not restore:
        freeze(
            folder / "compressed.json",
            {
                "original": meta["origin"],
                "maps": maps,
                "files": files,
                "code": digest(Path(__file__)),
                "packed_bytes": compressed,
                "original_bytes": original,
            },
        )
    LOG.info("Original %d compact %d restored %s", original, compressed, restore)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=native.GROUPS)
    ap.add_argument("--maps", required=True)
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    run(a.root, a.group, a.maps, a.restore)
