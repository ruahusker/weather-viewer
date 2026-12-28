"""Carry the two unmodified earlier r29a maps to a second host for verification.

Only the final hour of each 2025 three-hour scene is eligible. The target file
also holds the masks used to evaluate plausible changes in location. No future
measurement or current map enters the forecast history.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    daily,
    lagged,
    satellite,
    timing_paths,
    timing_skill,
    timing_stability,
    window_maps,
)

LOG = logging.getLogger(__name__)
COUNTS = {"fit": (24, 2688, 1392), "triplets": (357, 2835, 1693)}
PREDICT = ("issue", "lead", "site", "prior")
OBSERVE = ("radar", "eligible", "far")


def folder(root: Path, g: str) -> Path:
    if g not in COUNTS:
        raise ValueError("Only the two 2025 cohorts")
    return root / "unified" / "detail" / g


def recipe(g: str) -> dict:
    return {
        "source": digest(Path(__file__)),
        "collection": g,
        "prior": timing_paths.CENTER[g],
        "report": timing_stability.BASELINE[g],
        "reference": satellite.PLANS["fit"],
        "counts": list(COUNTS[g]),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (timing_paths, timing_skill, lagged, daily)
        },
    }


def validate(d: dict, full: bool) -> None:
    t, h, s, x = (d[k] for k in PREDICT)
    n = len(t)
    if (
        not n
        or t.shape != (n,)
        or h.shape != t.shape
        or s.shape != t.shape
        or not np.issubdtype(t.dtype, np.integer)
        or not np.issubdtype(h.dtype, np.integer)
        or (np.diff(t) < 0).any()
        or len(set(zip(t, h, s, strict=True))) != n
        or not ((h >= 15) & (h <= 60)).all()
        or x.dtype != np.uint8
        or x.shape != (n, 2, 128, 128)
        or not np.array_equal(x[:, 0] == lagged.UNKNOWN, x[:, 1] == lagged.UNKNOWN)
        or np.any((x > 0) & (x < 20))
    ):
        raise ValueError("Unmatched development history")
    for ticks in (t, t + h):
        if not (
            ticks.astype("datetime64[h]").astype("datetime64[Y]")
            == np.datetime64("2025")
        ).all():
            raise ValueError("Only 2025")
    if full:
        y, eligible, far = (d[k] for k in OBSERVE)
        if (
            y.shape != (n, 3, 128, 128)
            or y.dtype != np.uint8
            or (y > 2).any()
            or np.any((x[:, :1] == lagged.UNKNOWN) & (y > 0))
            or eligible.dtype != bool
            or eligible.shape != x[:, 0].shape
            or np.any(eligible & (x[:, 0] == lagged.UNKNOWN))
            or far.dtype != bool
            or far.shape != (n,)
        ):
            raise ValueError("Invalid scoring strata")


def group(
    t: int,
    h: np.ndarray,
    s: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    ref: np.ndarray,
) -> dict:
    n = len(h) // 3
    if (
        h.shape != (n * 3,)
        or (np.diff(h.reshape(n, 3), axis=1) != 1).any()
        or s.shape != h.shape
        or not np.array_equal(s, np.repeat(s[::3], 3))
        or b.shape != (3 * n, 128, 128)
        or b.shape != c.shape
        or b.shape != y.shape
        or mask.dtype != bool
        or mask.shape != (n, 128, 128)
        or np.isinf(y).any()
        or not np.isfinite(c).all()
    ):
        raise ValueError("Broken scene")
    obs = y.reshape(n, 3, 128, 128)
    x = lagged.encode(
        b.reshape(n, 3, 128, 128)[:, :2], np.repeat(mask[:, None], 2, axis=1)
    )
    data = {
        "issue": np.full(n, t, dtype="i8"),
        "lead": h[2::3].astype("i8"),
        "site": s[2::3],
        "prior": x,
        "radar": np.where(
            np.isfinite(obs) & mask[:, None], 1 + (obs >= 20).astype("u1"), 0
        ).astype("u1"),
        "eligible": mask & (c[2::3] >= 5) & (c[2::3] < 35),
        "far": daily.distant(t + h, ref).reshape(n, 3).all(1),
    }
    validate(data, True)
    return data


def check_counts(data: dict, g: str) -> None:
    counts = (
        len(np.unique(data["issue"])),
        len(data["lead"]),
        int((data["lead"] >= 36).sum()),
    )
    if COUNTS[g] != counts:
        raise ValueError("Calendar changed")


def store(path: Path, d: dict, keys: tuple, sig: str) -> str:
    if not path.exists():
        part = path.with_suffix(".part")
        with part.open("xb") as stream:
            np.savez_compressed(stream, method=sig, **{k: d[k] for k in keys})
        part.replace(path)
    with np.load(path, allow_pickle=False) as z:
        if (
            set(z.files) != {"method", *keys}
            or str(z["method"]) != sig
            or any(not np.array_equal(d[k], z[k]) for k in keys)
        ):
            raise ValueError("Portable copy differs")
    return digest(path)


def pack(root: Path, g: str) -> None:
    d = folder(root, g)
    d.mkdir(parents=True, exist_ok=True)
    sig = freeze(d / "method.json", recipe(g))
    ctrl = window_maps.folder(root, g, "centered")
    rec = archive.read(ctrl / "receipt.json", timing_paths.CENTER[g])
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    seq = []
    for t, h, y, b, c in timing_skill.read(root, g)[0]:
        path = ctrl / f"{t}.npz"
        if digest(path) != rec["files"][str(t)]:
            raise ValueError("Development map changed")
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["lead"], h):
                raise ValueError("Wrong hours")
            seq.append(group(t, h, z["site"], b, c, y, z["mask"], ref))
    data = {k: np.concatenate([s.pop(k) for s in seq]) for k in PREDICT + OBSERVE}
    check_counts(data, g)
    validate(data, True)
    report = {
        "method": sig,
        "predict": store(d / "history.npz", data, PREDICT, sig),
        "verify": store(d / "scoring.npz", data, OBSERVE, sig),
    }
    LOG.info("Development histories %s %s", g, freeze(d / "receipt.json", report))


def read(root: Path, g: str, pin: str, inputs: bool) -> dict:
    d = folder(root, g)
    r = archive.read(d / "receipt.json", pin)
    if archive.read(d / "method.json", r["method"]) != recipe(g):
        raise ValueError("Wrong sample or software")
    name, key, fields = (
        ("history", "predict", PREDICT) if inputs else ("scoring", "verify", OBSERVE)
    )
    p = d / f"{name}.npz"
    if p.is_symlink() or digest(p) != r[key]:
        raise ValueError("Different packaged map")
    with np.load(p, allow_pickle=False) as z:
        if str(z["method"]) != r["method"] or set(z.files) != {"method", *fields}:
            raise ValueError("Wrong archive fields")
        data = {k: z[k] for k in fields}
    if inputs:
        check_counts(data, g)
        validate(data, False)
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=COUNTS)
    a = p.parse_args()
    pack(a.root, a.group)
