"""Shared atomic output for full-resolution model and satellite imagery."""
from io import BytesIO
from pathlib import Path
import tempfile

from PIL import Image


def encode_webp(image: Image.Image) -> bytes:
    """Use the fastest lossless setting and verify all four channels before publishing."""
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    stream = BytesIO()
    rgba.save(stream, "WEBP", lossless=True, exact=True, method=0, quality=25)
    with Image.open(stream, formats=["WEBP"]) as decoded:
        if decoded.size != rgba.size or decoded.convert("RGBA").tobytes() != rgba.tobytes():
            raise ValueError("WebP failed pixel verification")
    return stream.getvalue()


def publish(path: Path, payload: bytes) -> None:
    """Publish a complete image atomically in its destination directory."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.",
                                         suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        temporary.chmod(0o644)
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def write_frame(image: Image.Image, path: Path) -> None:
    """Write one lossless raster in the format selected by the product."""
    if path.suffix == ".webp":
        publish(path, encode_webp(image))
    elif path.suffix == ".png":
        stream = BytesIO()
        image.save(stream, format="PNG", compress_level=1)
        publish(path, stream.getvalue())
    else:
        raise ValueError(f"Unsupported raster path: {path}")
