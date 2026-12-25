"""Shared atomic output for full-resolution model and satellite imagery."""
import fcntl
from io import BytesIO
import logging
import os
from pathlib import Path
import tempfile

from PIL import Image

logger = logging.getLogger(__name__)
_VERIFY_INTERVAL = 100
_counter_path: Path | None = None


def configure_webp_verification(data_dir: Path) -> None:
    """Enable production sampling. Tests and standalone calls default to full checks."""
    global _counter_path
    _counter_path = (None if os.environ.get("WX_WEBP_VERIFY_ALL") == "1"
                     else data_dir / ".webp-verification-count")


def _should_verify() -> bool:
    """Count successful encodes across threads, recycled workers and service restarts."""
    global _counter_path
    path = _counter_path
    if path is None:
        return True
    try:
        # Open separately per call so even threads and forked children take distinct locks.
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            count = (int.from_bytes(os.read(fd, 1)) + 1) % _VERIFY_INTERVAL
            if os.pwrite(fd, bytes([count]), 0) != 1:
                raise OSError("Incomplete WebP counter write")
            return count == 0
        finally:
            os.close(fd)
    except OSError:
        logger.exception("WebP sample counter unavailable, verifying all images in this worker")
        _counter_path = None
        return True


def encode_webp(image: Image.Image, *, method: int = 0) -> bytes:
    """Encode losslessly and check all four channels on selected images before publishing."""
    rgba = image if image.mode == "RGBA" else image.convert("RGBA")
    stream = BytesIO()
    rgba.save(stream, "WEBP", lossless=True, exact=True, method=method, quality=25)
    if _should_verify():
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


def write_frame(image: Image.Image, path: Path, *, webp_method: int = 0) -> None:
    """Write one lossless raster in the format selected by the product."""
    if path.suffix == ".webp":
        publish(path, encode_webp(image, method=webp_method))
    elif path.suffix == ".png":
        stream = BytesIO()
        image.save(stream, format="PNG", compress_level=1)
        publish(path, stream.getvalue())
    else:
        raise ValueError(f"Unsupported raster path: {path}")
