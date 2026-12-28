"""Redistribute bounded reflectivity within existing rain, never into clear cells.

In arbitrary units relative to 20 dBZ, a conventional rain-rate proxy varies
as 10**((dBZ-20)/16). For each unordered pair of eligible pixels, the same
symmetric weight multiplies their contrast, once positive and once negative.
The total proxy is preserved to roundoff. This does not claim conservation of
actual precipitation, snow mass, or vertically integrated liquid water.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import render
from scripts.fart_unified import blend, compare, tendency, train, transfer, verification

LOG = logging.getLogger(__name__)
# Signed flux and sigma in 3 km cells. Reverse is an attribution control.
METHODS = {"outward": (0.80, 6.0), "reverse": (-0.80, 6.0), "near": (0.80, 3.0)}
MIN = 10.0 ** (-15 / 16)
MAX = 10.0 ** (15 / 16)


def blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)


def rate(x: np.ndarray) -> np.ndarray:
    return np.power(10.0, (x.astype("d") - 20.0) / 16.0)


def exchange(
    rate_field: np.ndarray,
    density: np.ndarray,
    eligible: np.ndarray,
    strength: float,
    radius: float,
) -> np.ndarray:
    if (
        rate_field.ndim != 2
        or not density.shape == eligible.shape == rate_field.shape
        or eligible.dtype != bool
        or abs(strength) > 1
        or not np.isfinite(strength)
        or not np.isfinite(radius)
        or radius <= 0
        or not np.isfinite(density).all()
        or not np.isfinite(rate_field).all()
        or np.ptp(density) > 1.000001
        or not np.all((rate_field[eligible] >= MIN) & (rate_field[eligible] <= MAX))
    ):
        raise ValueError("Invalid exchange fields")
    mobile = (
        np.clip(np.minimum(rate_field - MIN, MAX - rate_field), 0.0, 1.0) * eligible
    )
    moved = (
        strength
        * mobile
        * (blur(mobile * density, radius) - density * blur(mobile, radius))
    )
    out = rate_field + moved
    if (
        abs(moved.sum()) > 1.0e-8 * max(1.0, np.abs(moved).sum())
        or np.any(np.abs(moved) > mobile + 1.0e-7)
        or np.any(moved[~eligible] != 0)
    ):
        raise ValueError("Broken symmetric flux")
    return out


def occupancy(dbz: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Greater local concentration than in the broader storm favors outflow."""
    wet = render.smooth((dbz.astype("d") - 14) / 12) * mask

    def context(r: float) -> np.ndarray:
        return blur(wet, r) / np.maximum(0.01, blur(mask.astype("d"), r))

    return (context(1.35) - 0.5 * context(8.0)) / 1.5


def apply(m: np.ndarray, mask: np.ndarray, h: np.ndarray, methods: list[str]) -> dict:
    if (
        m.shape != mask.shape
        or m.ndim != 3
        or len(h) != len(m)
        or mask.dtype != bool
        or not np.isfinite(m).all()
        or m.dtype != np.float32
        or not methods
    ):
        raise ValueError("Unaligned experiment")
    out = {key: m.copy() for key in methods}
    for i, (x, ok, w) in enumerate(zip(m, mask, blend.ramp(h), strict=True)):
        active = ok & (x > 5) & (x < 35)
        if not w or not active.any():
            continue
        density = occupancy(x, ok)
        rain = rate(np.where(active, x, 20.0))
        for key in methods:
            strength, radius = METHODS[key]
            new = exchange(rain, density, active, strength * float(w), radius)
            z = 20.0 + 16.0 * np.log10(new[active])
            out[key][i, active] = np.clip(
                z, 5.0, np.nextafter(np.float32(35.0), np.float32(0.0))
            )
            residual = (rate(out[key][i, active]) - rain[active]).sum()
            if abs(residual) > 1.0e-6 * rain[active].sum():
                raise ValueError("Output conversion changes rate proxy")
    for v in out.values():
        if not np.array_equal(v >= 5, m >= 5) or not np.array_equal(v >= 35, m >= 35):
            raise ValueError("Protected footprint")
    return out


def policy(group: str, key: str) -> dict:
    return {
        "method": key,
        "settings": list(METHODS[key]),
        "group": group,
        "control": compare.CONTROLS[group],
        "source": digest(Path(__file__)),
        "parent_name": transfer.PARENT,
    }


def run(root: Path, group: str, pin: str, methods: list[str]) -> None:
    cv2.setNumThreads(1)
    parent = transfer.Fixed(root, group, pin)
    dests = {}
    files = {k: {} for k in methods}
    for k in methods:
        dest = parent.folder.parent / f"exchange-{k}"
        dest.mkdir(exist_ok=True)
        sig = freeze(dest / "method.json", {**policy(group, k), "parent": pin})
        dests[k] = dest, sig
    for i, t in enumerate(parent.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        s, h, b, m, mask = parent.get(t)
        fields = apply(m, mask, h, methods)
        for k, (dest, sig) in dests.items():
            files[k][str(t)] = tendency.store_file(
                dest / f"{t}.npz", t, sig, s, h, mask, b, fields[k]
            )
        if i == 1 or i % 4 == 0:
            LOG.info("%s %d/%d issued", group, i, len(parent.issues))
    for k, (dest, sig) in dests.items():
        LOG.info(
            "%s %s %s",
            group,
            k,
            freeze(dest / "receipt.json", {"files": files[k], "method": sig}),
        )


def score(
    root: Path, group: str, pins: list[str], methods: list[str], workers: int
) -> None:
    items = {}
    for k, pin in zip(methods, pins, strict=True):
        folder = train.folder(root, transfer.PARENT) / group / f"exchange-{k}"
        items[k] = verification.lock(root, group, folder, pin, policy(group, k))
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument(
        "--methods", choices=tuple(METHODS), nargs="+", default=list(METHODS)
    )
    args = ap.add_mutually_exclusive_group(required=True)
    args.add_argument("--parent")
    args.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.parent:
        run(a.root, a.group, a.parent, a.methods)
    else:
        score(a.root, a.group, a.verify, a.methods, a.workers)
