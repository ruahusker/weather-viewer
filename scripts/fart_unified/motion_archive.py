"""Recover paired target-hour FART reflectivity and steering for the M1.

Only the original simulated echo and the FART pressure wind are serialized.
No truth, radar targeting, threshold selection or other forecast products.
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
from scripts.fart_unified import (
    arrays,
    choices,
    detail_archive,
    features,
    lagged,
    region_fit,
    risk_fit,
    transition_archive,
    transition_inputs,
    transport,
)

LOG = logging.getLogger(__name__)
GROUP = "train"
KEYS = ("issue", "lead", "site", "echo", "motion", "valid")
RESERVE = 24 * 2**30 + 24 * 2**20


def folder(root: Path) -> Path:
    return root / "unified" / "detail" / "motion"


def method() -> dict:
    return {
        "code": digest(Path(__file__)),
        "trajectory": arrays.INPUTS[GROUP],
        "reference": region_fit.PARENT,
        "excluded": risk_fit.EXCLUDED,
        "plan": transition_inputs.PLAN,
        "keys": list(KEYS),
        "batch": detail_archive.BATCH,
        "frames": detail_archive.TOTAL,
        "sources": {
            a.__name__: digest(Path(a.__file__))
            for a in [
                arrays,
                choices,
                detail_archive,
                features,
                lagged,
                transport,
                transition_archive,
            ]
        },
    }


def validate(
    t: np.ndarray,
    h: np.ndarray,
    s: np.ndarray,
    x: np.ndarray,
    v: np.ndarray,
    m: np.ndarray,
) -> None:
    n = len(t)
    if (
        n < 1
        or t.shape != (n,)
        or h.shape != t.shape
        or s.shape != t.shape
        or not np.issubdtype(t.dtype, np.integer)
        or not np.issubdtype(h.dtype, np.integer)
        or (np.diff(t) < 0).any()
        or len(set(zip(t, h, s, strict=True))) != n
        or not ((h >= 15) & (h <= 60)).all()
        or x.shape != (n, 128, 128)
        or x.dtype != np.uint8
        or np.any((x > 0) & (x < 20))
        or v.shape != (n, 32, 32, 2)
        or m.shape != v.shape[:-1]
        or v.dtype != np.float32
        or m.dtype != bool
        or not np.isfinite(v).all()
        or np.any(v[~m] != 0)
    ):
        raise ValueError("Invalid motion or FART archive")
    years = t.astype("datetime64[h]").astype("datetime64[Y]")
    end = (t + h).astype("datetime64[h]").astype("datetime64[Y]")
    if not np.all(
        (years >= np.datetime64("2020"))
        & (years <= np.datetime64("2024"))
        & (end == years)
    ):
        raise ValueError("Only 2020 to 2024 training frames")


def read(path: Path, sig: str) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(KEYS) | {"method"} or str(z["method"]) != sig:
            raise ValueError("Unregistered motion fields")
        a = tuple(z[k] for k in KEYS)
    validate(*a)
    return a


def pack(root: Path) -> None:
    cv2.setNumThreads(1)
    dest = folder(root)
    dest.mkdir(parents=True, exist_ok=True)
    plan = detail_archive.schedule(
        transition_archive.read(root, transition_inputs.PLAN)
    )
    issues = sorted(plan)
    old = choices.Daily(root, GROUP, region_fit.PARENT)
    spec = archive.read(old.folder / "method.json", old.rec["method"])
    if spec["guidance"] != risk_fit.EXCLUDED or old.rec["counts"][0] != 16865:
        raise ValueError("Require original launch archive")
    path = root / "unified" / GROUP / "inputs"
    source = arrays.receipt(root, GROUP, "inputs", arrays.INPUTS[GROUP])
    sig = freeze(dest / "method.json", method())
    checks = {}
    for i in range(0, len(issues), detail_archive.BATCH):
        times = issues[i : i + detail_archive.BATCH]
        fp = dest / f"{i:04d}.npz"
        if not fp.is_file():
            if shutil.disk_usage(dest).free < RESERVE:
                raise RuntimeError("M5 workspace headroom")
            stack = []
            for t in times:
                row = old.get(t)
                (sites, leads), a = arrays.read_file(path, source, t, "features")
                data = choices.aligned(arrays.Launch(t, sites, leads, a), row)
                keep = row.h >= 15
                h, s = row.h[keep], row.s[keep]
                x = lagged.encode(row.b[keep], row.mask[keep])
                v, m = zip(
                    *(
                        transport.steering(wx, features.tile(str(k)).projection)
                        for wx, k in zip(data[keep], s, strict=True)
                    ),
                    strict=True,
                )
                stack.append(
                    (np.full(len(h), t, "i8"), h, s, x, np.stack(v), np.stack(m))
                )
            contents = dict(
                zip(
                    KEYS,
                    [np.concatenate(a) for a in zip(*stack, strict=True)],
                    strict=True,
                )
            )
            with fp.with_suffix(".part").open("wb") as f:
                np.savez_compressed(f, method=sig, **contents)
            fp.with_suffix(".part").replace(fp)
        tt, hh, ss, *_ = read(fp, sig)
        if list(zip(tt, ss, hh, strict=True)) != [
            (t, k, h) for t in times for k, h in plan[t]
        ]:
            raise ValueError("Wrong sites or times")
        checks[fp.name] = digest(fp)
        LOG.info(
            "Recovered %d/%d launches, %d KiB",
            i + len(times),
            len(issues),
            fp.stat().st_size // 1024,
        )
    LOG.info(
        "Motion archive %s",
        freeze(dest / "receipt.json", {"method": sig, "files": checks}),
    )


def load(root: Path, pin: str, when: tuple) -> tuple:
    dest = folder(root)
    rec = archive.read(dest / "receipt.json", pin)
    if archive.read(dest / "method.json", rec["method"]) != method() or sorted(
        rec["files"]
    ) != [
        f"{i:04d}.npz" for i in range(0, detail_archive.STARTS, detail_archive.BATCH)
    ]:
        raise ValueError("Unexpected pressure archive")
    parts = []
    for name, key in sorted(rec["files"].items()):
        fp = dest / name
        if fp.is_symlink() or digest(fp) != key:
            raise ValueError("Changed motion")
        parts.append(read(fp, rec["method"]))
    a = tuple(np.concatenate(v) for v in zip(*parts, strict=True))
    if not all(np.array_equal(x, y) for x, y in zip(when, a[:3], strict=True)):
        raise ValueError("Unpaired motion forecast")
    return a[3:]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    pack(parser.parse_args().root)
