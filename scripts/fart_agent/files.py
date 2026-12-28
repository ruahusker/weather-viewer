"""Time, geometry and integrity checks for the Northeast demonstration."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

DRESS = "2026122816"
ISSUE = "2026122817"
CENTER = (368, 1552)
PAD = 144
N = 192
SIZE = N + 2 * PAD
RES = 3.0
CORE = np.s_[PAD : PAD + N, PAD : PAD + N]
LEVELS = (925, 850, 700, 500)
END = datetime(2026, 12, 28, 17, 50, tzinfo=UTC)
HOURS = (1, 2, 3, 4)


def initial(stamp: str) -> datetime:
    if stamp not in (DRESS, ISSUE):
        raise ValueError("Outside the registered demonstration")
    return datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=UTC)


def window(side: int = SIZE) -> tuple[slice, slice]:
    y, x = CENTER
    return np.s_[y - side // 2 : y + side // 2, x - side // 2 : x + side // 2]


def hash_file(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("Linked evidence")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path: Path, item: dict) -> str:
    raw = json.dumps(item, sort_keys=True, allow_nan=False, indent=1) + "\n"
    if path.is_symlink():
        raise ValueError("Linked evidence")
    if not path.exists():
        with path.open("x") as f:
            f.write(raw)
    if path.read_text() != raw:
        raise ValueError("Cannot replace sealed evidence")
    return hash_file(path)


def check(path: Path, pin: str) -> dict:
    if len(pin) != 64 or hash_file(path) != pin:
        raise ValueError("Evidence changed")
    return json.loads(path.read_bytes())


def arrays(path: Path, fields: dict) -> str:
    if path.is_symlink():
        raise ValueError("Linked evidence")
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **fields)
    with np.load(path, allow_pickle=False) as z:
        if set(z) != set(fields) or any(
            not np.array_equal(z[k], x, equal_nan=True) or z[k].dtype != x.dtype
            for k, x in fields.items()
        ):
            raise ValueError("Arrays differ from sealed observation or forecast")
    return hash_file(path)


def packet(home: Path, stamp: str, pin: str) -> dict:
    initial(stamp)
    item = check(home / f"observed-{stamp}.json", pin)
    p = home / f"observed-{stamp}.npz"
    if (
        item["issue"] != stamp
        or item["data"] != hash_file(p)
        or item["center"] != list(CENTER)
    ):
        raise ValueError("Different observation packet")
    with np.load(p, allow_pickle=False) as z:
        return dict(z)
