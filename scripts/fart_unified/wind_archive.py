"""Small transfer of the actual in-model 700–500 hPa column winds.

Keep the projected, unrounded float32 pairs. The 3 km forecast and the
original 12 km column grid are aligned at (2, 6, ..., 126). No radar reader.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import arrays, choices, features, region_preds, transport

LOG = logging.getLogger(__name__)
GROUPS = ("extra", "fit", "triplets")
START = 36


def folder(root: Path, g: str) -> Path:
    if g not in GROUPS:
        raise ValueError("Historical development only")
    return root / "unified" / "steering" / g / "pressure"


def recipe(g: str) -> dict:
    spec = region_preds.policy(g)
    return {
        "source": digest(Path(__file__)),
        "method": digest(Path(transport.__file__)),
        "columns": digest(Path(features.__file__)),
        "parent": spec["parent"],
        "inputs": spec["inputs"],
        "calendar": g,
        "start": START,
    }


def expand(v: np.ndarray, ok: np.ndarray) -> tuple:
    if (
        v.shape != (32, 32, 2)
        or ok.shape != (32, 32)
        or v.dtype != np.float32
        or ok.dtype != bool
        or not np.isfinite(v).all()
        or np.any(v[~ok] != 0)
    ):
        raise ValueError("Incomplete wind")
    cols = (transport.origin() - features.OFFSET) / features.STEP

    def resample(a: np.ndarray) -> np.ndarray:
        return cv2.remap(
            a, cols, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    mass = resample(ok.astype("f"))
    return resample(v) / mass.clip(min=0.2)[..., None], mass >= 0.5


def load(p: Path, row: choices.Pair, method: str) -> tuple:
    idx = np.flatnonzero(row.h >= START)
    with np.load(p, allow_pickle=False) as z:
        v, m = z["uv"], z["valid"]
        if (
            str(z["method"]) != method
            or int(z["issue"]) != row.t
            or v.shape != (len(idx), 32, 32, 2)
            or m.shape != v.shape[:-1]
            or not np.array_equal(z["site"], row.s[idx])
            or not np.array_equal(z["lead"], row.h[idx])
            or not np.array_equal(z["index"], idx)
            or v.dtype != np.float32
            or m.dtype != bool
            or not np.isfinite(v).all()
            or (v[~m] != 0).any()
        ):
            raise ValueError("Changed steering")
    return idx, v, m


def run(root: Path, g: str) -> None:
    home = folder(root, g)
    home.mkdir(exist_ok=True, parents=True)
    sig = freeze(home / "method.json", recipe(g))
    source = region_preds.parents(root, g)
    files = {}
    n = 0
    for j, t in enumerate(source.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Private storage reserve")
        row, wx = source.get(t)
        if arrays.training_split(t, row.h) != (2024 if g == "extra" else 2025):
            raise ValueError("Wrong calendar")
        ix = np.flatnonzero(row.h >= START)
        uv = np.empty((len(ix), 32, 32, 2), "f")
        valid = np.empty(uv.shape[:-1], bool)
        for a, b in enumerate(ix):
            site = str(row.s[b])
            uv[a], valid[a] = transport.steering(wx[b], features.tile(site).projection)
            if a == 0:
                test = expand(uv[a], valid[a])
                base = transport.wind(wx[b], site)
                if any(
                    not np.array_equal(x, y) for x, y in zip(test, base, strict=True)
                ):
                    raise ValueError("Wind changed after expansion")
        fp = home / f"{t}.npz"
        if not fp.exists():
            with fp.with_suffix(".part").open("wb") as stream:
                np.savez_compressed(
                    stream,
                    method=sig,
                    issue=t,
                    index=ix,
                    site=row.s[ix],
                    lead=row.h[ix],
                    uv=uv,
                    valid=valid,
                )
            fp.with_suffix(".part").replace(fp)
        if any(
            not np.array_equal(x, y)
            for x, y in zip(load(fp, row, sig), (ix, uv, valid), strict=True)
        ):
            raise ValueError("Changed winds")
        files[str(t)] = digest(fp)
        n += len(ix)
        if j == 1 or j % 20 == 0:
            LOG.info("%s %s/%s rows %s", g, j, len(source.issues), n)
    LOG.info(
        "Steering %s",
        freeze(home / "receipt.json", {"method": sig, "files": files, "n": n}),
    )


class Source:
    def __init__(self, root: Path, g: str, pin: str, issues: list):
        self.path = folder(root, g)
        rec = archive.read(self.path / "receipt.json", pin)
        self.files = rec["files"]
        self.sig = rec["method"]
        if archive.read(self.path / "method.json", self.sig) != recipe(g) or sorted(
            map(int, self.files)
        ) != sorted(issues):
            raise ValueError("Unregistered pressure winds")

    def get(self, row: choices.Pair) -> tuple:
        fp = self.path / f"{row.t}.npz"
        if digest(fp) != self.files[str(row.t)]:
            raise ValueError("Wind substitution")
        return load(fp, row, self.sig)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    run(args.root, args.group)
