"""Move development predictions or issued historical winds from the training Mac.

Transfer one launch at a time over an existing SSH pipe. The sender writes
no large files to its SSD. Validate every name, size, digest and issue time
before making a complete forecast visible to the local scoring scripts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np

from scripts.r38_windows import issue_hour

LOG = logging.getLogger(__name__)
MAX_BYTES = 20 * 1024 * 1024


def send(out: BinaryIO, name: str, data: bytes) -> None:
    header = json.dumps([name, len(data), hashlib.sha256(data).hexdigest()])
    out.write(header.encode() + b"\n")
    out.write(data)
    out.flush()


def receive(
    stream: BinaryIO, dest: Path, *, winds: bool = False, layers: bool = False
) -> int:
    if winds and layers:
        raise ValueError("Specify only one packet type")
    dest.mkdir(exist_ok=True, parents=True)
    seen = set()
    distribution = False
    while True:
        header = stream.readline(512)
        if not header.endswith(b"\n"):
            raise ValueError("Interrupted prediction transfer")
        name, n, digest = json.loads(header)
        if type(n) is not int or not 0 <= n <= MAX_BYTES or name in seen:
            raise ValueError("Duplicate or oversize packet")
        data = stream.read(n)
        if len(data) != n or hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Damaged packet")
        if not seen:
            if name != "models.json" or not json.loads(data).get("hashes"):
                raise ValueError("Missing model description")
            distribution = json.loads(data).get("distribution", False)
        elif name == "end":
            if len(seen) - 1 != int(data):
                raise ValueError("Transfer count mismatch")
            return len(seen) - 1
        else:
            pattern = (
                r"202[1-5][0-9]{6}\.npz" if winds or layers else r"2025[0-9]{6}\.npz"
            )
            if not re.fullmatch(pattern, name):
                raise ValueError("Expected a development launch")
            with np.load(io.BytesIO(data), allow_pickle=False) as a:
                if int(a["issue"]) != issue_hour(name[:10]):
                    raise ValueError("Misaligned launch")
                if layers:
                    profile = a["profile"]
                    if (
                        profile.shape != (19, 6, 2, 144, 112)
                        or profile.dtype != np.int8
                    ):
                        raise ValueError("Invalid layer velocities")
                elif winds:
                    field = a["wind"]
                    if field.shape != (19, 2, 144, 112) or field.dtype != np.int16:
                        raise ValueError("Invalid velocity")
                else:
                    p = a["prob"]
                    clocks = a["start"]
                    if (
                        p.shape != (18, 5, 4, 128, 128)
                        or p.dtype != np.float16
                        or not np.isfinite(p).all()
                        or clocks.shape != (2, 5)
                        or not np.issubdtype(clocks.dtype, np.integer)
                        or np.any(clocks > int(a["issue"]) * 3600)
                    ):
                        raise ValueError("Invalid prediction")
                    if distribution and (
                        np.any((p < 0) | (p > 1)) or np.any(p[:, :, 1:] > p[:, :, :-1])
                    ):
                        raise ValueError("Invalid survival probabilities")
                    if "evidence" in a:
                        e = a["evidence"]
                        if e.shape != (18, 5, 128, 128) or e.dtype != np.int8:
                            raise ValueError("Invalid spectral evidence")
        path = dest / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Destination contains a different experiment")
        seen.add(name)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        if len(seen) % 20 == 1:
            LOG.info("%d forecasts received", len(seen) - 1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--winds", action="store_true")
    p.add_argument("--layers", action="store_true")
    opt = p.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    LOG.info(
        "Complete %d",
        receive(sys.stdin.buffer, opt.directory, winds=opt.winds, layers=opt.layers),
    )


if __name__ == "__main__":
    main()
