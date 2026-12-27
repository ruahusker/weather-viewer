"""Build the native moisture operator offline into an explicit working directory."""

from __future__ import annotations

import argparse
import hashlib
import logging
import subprocess
import sys
import tempfile
from pathlib import Path

LOG = logging.getLogger(__name__)


def build(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    source = (
        Path(__file__).resolve().parents[2]
        / "pipeline"
        / "plains"
        / "moisture_kernel.cpp"
    )
    flags = [
        "c++",
        "-std=c++17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fPIC",
        "-dynamiclib" if sys.platform == "darwin" else "-shared",
    ]
    dest = root / "moisture.so"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        output = Path(tmp) / dest.name
        subprocess.run([*flags, str(source), "-o", str(output)], check=True)
        output.replace(dest)
    LOG.info(
        "source %s, library %s",
        *(hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, dest)),
    )
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    build(p.parse_args().directory)
