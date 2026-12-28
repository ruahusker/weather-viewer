"""Recover the approved 2020–24 scan list from the private training volume mirror.

Use only as a stand-alone process. A machine with a partial local collection
will silently select fewer launches when enumerating available files. Match
the reference endpoint inventory and the existing signed training plan
before asking the original collector to fill gaps.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import calendar
from scripts.fart_unified import transition_archive as tr
from scripts.fart_unified.transition_inputs import PLAN

LOG = logging.getLogger(__name__)
PIN = "ed2e0ce0e636d2235f967765c3c7d82431f262409265f3e96e7d929cae191945"
FILE = "training-radar-2020-24.json"


def check(folder: Path, path: Path) -> str:
    rel = path.relative_to(folder).as_posix()
    if (
        not re.fullmatch(
            r"(?:v1|spatial-v1/train/site-[1-6]/volume)/202[0-4][0-9]{4}\.npz", rel
        )
        or not 20200101 <= int(path.stem) <= 20241231
        or path.is_symlink()
        or not path.is_file()
        or path.resolve() != folder.resolve() / rel
    ):
        raise ValueError("Unexpected training path")
    return rel


def fingerprint(root: Path) -> dict:
    folder = calendar.spatial.BASE.parent
    p = tr.read(root, PLAN)
    if len(tr.trio.requested(p)) != 19588 or sum(map(len, p.values())) != 24513:
        raise ValueError("Missing target cases")
    paths = {
        k.path() for a in calendar.proposals().values() for k in a if k.split == "train"
    }
    if len(paths) != 9795:
        raise ValueError("Missing forecast endpoints")
    table = {}
    for path in sorted(paths):
        rel = check(folder, path)
        table[rel] = [path.stat().st_size, digest(path)]
    return {"files": table, "plan": PLAN, "calendar": digest(Path(calendar.__file__))}


@contextmanager
def private_files(root: Path) -> Iterator[None]:
    folder = tr.base(root) / "calendar"
    if (
        not folder.is_dir()
        or folder.is_symlink()
        or not folder.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Private mirror required")
    original = calendar.spatial.BASE
    try:
        calendar.spatial.BASE = folder / "spatial-v1"
        yield
    finally:
        calendar.spatial.BASE = original


def run(root: Path, mode: str) -> None:
    proof = root / "unified" / "cache-check" / FILE
    if mode == "fingerprint":
        proof.parent.mkdir(exist_ok=True, parents=True)
        LOG.info("Source %s", freeze(proof, fingerprint(root)))
        return
    if mode not in ("verify", "gather"):
        raise ValueError("Unknown operation")
    source = archive.read(proof, PIN)
    with private_files(root):
        if fingerprint(root) != source:
            raise ValueError("Files do not match the source")
        LOG.info("Matched all %d training volumes and %s", len(source["files"]), PLAN)
        if mode == "gather":
            if shutil.disk_usage(root).free < 102 * 2**30:
                raise RuntimeError("Vibe research reserve")
            tr.gather(root, PLAN, 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("fingerprint", "verify", "gather"))
    args = parser.parse_args()
    run(args.root, args.mode)
