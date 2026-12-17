"""Lossless model rasters and compatibility with retained PNG forecast runs."""
from __future__ import annotations

import base64
from io import BytesIO
import os
from pathlib import Path
import re

from PIL import Image

from .raster import encode_webp

# Only canonical frame names count. In particular, never read old .loop.webp previews.
FRAME = re.compile(r"(f\d{2,3}(?:_\d{2}min)?)\.(png|webp)")
EMBEDDED_PNG = re.compile(rb'data:image/png;base64,\s*([A-Za-z0-9+/=\s]+)')


def wind_svg(svg: bytes) -> bytes:
    """Re-encode Matplotlib's inline fills in memory, preserving SVG geometry."""
    def replace(match: re.Match[bytes]) -> bytes:
        with Image.open(BytesIO(base64.b64decode(match[1])), formats=["PNG"]) as image:
            return b"data:image/webp;base64," + base64.b64encode(encode_webp(image))

    return EMBEDDED_PNG.sub(replace, svg)


def frame_path(directory: Path, stem: str) -> Path:
    """Prefer a current WebP. A newer PNG supersedes a legacy companion."""
    webp = directory / (stem + ".webp")
    png = directory / (stem + ".png")
    try:
        info = webp.stat()
    except FileNotFoundError:
        return png
    if not info.st_size:
        return png
    try:
        if png.stat().st_mtime_ns > info.st_mtime_ns:
            return png
    except FileNotFoundError:
        pass
    return webp


def frame_files(directory: Path) -> dict[str, Path]:
    """Index each published forecast hour only once, including mixed-format runs."""
    result = {}
    try:
        with os.scandir(directory) as entries:
            for entry in entries:
                match = FRAME.fullmatch(entry.name)
                if match and entry.is_file(follow_symlinks=False):
                    stem = match[1]
                    result[stem] = frame_path(directory, stem) if stem in result else Path(entry.path)
    except FileNotFoundError:
        pass
    return result


def available_copies(run: Path) -> dict[str, dict[str, str]]:
    """Map WebP hours and retained inline-WebP SVG companions for existing clients."""
    result = {}
    for directory in run.glob("*"):
        if not directory.is_dir() or directory.is_symlink():
            continue
        frames = {stem: "webp" for stem, path in frame_files(directory).items()
                  if path.suffix == ".webp"}
        if directory.name.startswith("wind_") or directory.name == "max_wind":
            for svg in directory.glob("f*.lossless.svg"):
                stem = svg.name.removesuffix(".lossless.svg")
                if not FRAME.fullmatch(stem + ".webp"):
                    continue
                try:
                    info = svg.stat()
                    source = directory / (stem + ".wind.svg")
                    if info.st_size and source.stat().st_mtime_ns == info.st_mtime_ns:
                        frames[stem] = "lossless.svg"
                except FileNotFoundError:
                    continue
        if frames:
            result[directory.name] = frames
    return result
