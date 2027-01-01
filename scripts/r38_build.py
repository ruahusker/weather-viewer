"""Build only the private Pacific outflow trial, offline and outside the publisher."""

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
    source = Path(__file__).resolve().parents[1] / "pipeline/plains/pacific_outflow.cpp"
    root.mkdir(exist_ok=True, parents=True)
    lib = root / "outflow.so"
    with tempfile.TemporaryDirectory(dir=root) as dr:
        tmp = Path(dr) / lib.name
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-O3",
                "-fPIC",
                "-dynamiclib" if sys.platform == "darwin" else "-shared",
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(lib)
    LOG.info(
        "Built %s, source %s, library %s",
        lib,
        hashlib.sha256(source.read_bytes()).hexdigest(),
        hashlib.sha256(lib.read_bytes()).hexdigest(),
    )
    return lib


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    build(p.parse_args().root)
