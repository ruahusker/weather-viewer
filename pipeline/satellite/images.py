"""Satellite image naming and lookup across retained GOES scan times."""
from pathlib import Path


def frame_filename(product: str, name: str) -> str:
    """Select the format by product, including when a caller supplied an old suffix."""
    suffix = ".png" if product == "fire" else ".webp"
    return name.removesuffix(".png").removesuffix(".webp") + suffix


def image_exists(path: Path) -> bool:
    """Retained PNGs cover the same scan, so avoid downloading or rendering it again."""
    return path.is_file() or (path.suffix == ".webp" and path.with_suffix(".png").is_file())
