"""Limit storm generation to a local shortfall in the 3 km echo forecast.

The estimated domain is the weather grid, with no reference to verifying
coverage. A smooth density estimate avoids a hard boundary at existing cells.
The same release and alternate realization are used for all comparisons.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import product
from scripts.fart_unified import blend, compare, draft, verification

LOG = logging.getLogger(__name__)

# Base ramp, Gaussian sigma (native 3 km cells), fraction already accounted for.
METHODS = {
    "room": ("central", 5.0, 1.0),
    "half": ("central", 5.0, 0.5),
    "larger": ("central", 9.0, 1.0),
    "limited": ("tight", 5.0, 1.0),
    "fresh": ("lift", 5.0, 1.0),
}


def coverage(base: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    if mask.shape != base.shape or mask.dtype != bool or base.ndim != 3 or sigma <= 0:
        raise ValueError("Forecast area")
    result = np.zeros_like(base, dtype="f")
    for j, (b, m) in enumerate(zip(base, mask, strict=True)):
        if np.any((b >= 20) & m):
            numerator = cv2.GaussianBlur(
                ((b >= 20) & m).astype("f"),
                (0, 0),
                sigma,
                borderType=cv2.BORDER_CONSTANT,
            )
            denom = cv2.GaussianBlur(
                m.astype("f"), (0, 0), sigma, borderType=cv2.BORDER_CONSTANT
            )
            result[j] = np.where(m, numerator / np.maximum(denom, 0.01), 0.0)
    return np.clip(result, 0, 1)


def effective(q: np.ndarray, density: np.ndarray, scale: float) -> np.ndarray:
    """Account for existing rain before lift. Never increase attenuation."""
    if (
        q.shape != density.shape
        or not np.all((density >= 0) & (density <= 1))
        or not np.all((q >= 0) & (q <= 1))
        or scale < 0
    ):
        raise ValueError("Invalid probability")
    return np.maximum(np.minimum(q, 0.13), q - scale * density)


def policy(group: str, member: str, key: str) -> dict:
    return {
        "group": group,
        "member": member,
        "method": key,
        "parameters": list(METHODS[key]),
        "control": compare.CONTROLS[group],
        "source": digest(Path(__file__)),
        "blend": digest(Path(blend.__file__)),
    }


def directory(root: Path, trial: str, group: str, member: str, key: str) -> Path:
    if key not in METHODS:
        raise ValueError("Unknown local budget")
    return blend.directory(root, trial, group, member, "central").with_name(
        f"budget-{member}-{key}"
    )


def run(
    root: Path, trial: str, group: str, member: str, pin: str, keys: list[str]
) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    batch = blend.Issued(root, trial, group, member, pin)
    destinations = {}
    files = {k: {} for k in keys}
    for key in keys:
        dest = directory(root, trial, group, member, key)
        dest.mkdir(exist_ok=True)
        method = freeze(
            dest / "method.json",
            {
                **policy(group, member, key),
                "draft": pin,
                "probabilities": batch.probability_pin,
            },
        )
        destinations[key] = (dest, method)
    for i, t in enumerate(batch.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        s, h, b, alt, q, mask = batch.load(t)
        densities = {}
        for key, (dest, method) in destinations.items():
            recipe, sigma, scale = METHODS[key]
            if sigma not in densities:
                densities[sigma] = coverage(b, mask, sigma)
            guidance = effective(q, densities[sigma], scale)
            maps = blend.interpolate(b, alt, guidance, mask, h, recipe)
            product.protect(
                maps.reshape(-1, 3, 128, 128),
                b.reshape(-1, 3, 128, 128),
                mask[::3],
                h[::3],
            )
            path = dest / f"{t}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as z:
                    if (
                        int(z["issue"]) != t
                        or str(z["method"]) != method
                        or not all(
                            np.array_equal(z[k], v)
                            for k, v in (
                                ("site", s),
                                ("lead", h),
                                ("mask", mask[::3]),
                                ("maps", maps),
                            )
                        )
                    ):
                        raise ValueError("Stored forecast mismatch")
            else:
                with path.with_suffix(".part").open("wb") as f:
                    np.savez_compressed(
                        f,
                        issue=t,
                        method=method,
                        site=s,
                        lead=h,
                        mask=mask[::3],
                        maps=maps,
                    )
                path.with_suffix(".part").replace(path)
            files[key][str(t)] = digest(path)
        if i == 1 or i % 4 == 0:
            LOG.info("%s %d/%d issued", group, i, len(batch.issues))
    for key, (dest, method) in destinations.items():
        LOG.info(
            "%s %s %s",
            group,
            key,
            freeze(dest / "receipt.json", {"method": method, "files": files[key]}),
        )


def evaluate(
    root: Path,
    trial: str,
    group: str,
    member: str,
    pins: list[str],
    keys: list[str],
    workers: int,
) -> None:
    items = {}
    for key, pin in zip(keys, pins, strict=True):
        dest = directory(root, trial, group, member, key)
        items[key] = verification.lock(
            root, group, dest, pin, policy(group, member, key)
        )
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument("--member", choices=blend.MEMBERS, default=draft.PRIMARY)
    ap.add_argument("--methods", choices=tuple(METHODS), nargs="+", required=True)
    opts = ap.add_mutually_exclusive_group(required=True)
    opts.add_argument("--draft")
    opts.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if len(set(a.methods)) != len(a.methods):
        raise ValueError("Duplicate comparison")
    if a.draft:
        run(a.root, a.trial, a.group, a.member, a.draft, a.methods)
    else:
        evaluate(a.root, a.trial, a.group, a.member, a.verify, a.methods, a.workers)
