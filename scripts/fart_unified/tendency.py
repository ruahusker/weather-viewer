"""Use the evolution of FART weather to discriminate developing and dying echoes.

Only forecast fields available from one launch may enter this step. Never use
later observations, labels, or neighboring forecast maps. Standalone geographic
tiles can be processed in any order. Score separately after sealing the maps.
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
from scripts.fart_storm import product, render
from scripts.fart_unified import (
    arrays,
    blend,
    budget,
    compare,
    draft,
    features,
    verification,
)

LOG = logging.getLogger(__name__)
# Base occupancy discount, modulate new initiation as well as dissipation.
# Compare fixed geometry and then perturb the credit, not the echo thresholds.
VARIANTS = {
    "trend": (0.50, True),
    "decay": (0.50, False),
    "loose": (0.25, True),
    "strict": (1.0, True),
}
PRIMARY = "trend"
TERMS = ("pop", "rate", "dew", "rh850", "rh700", "omega700")
COLUMNS = tuple(features.WX.index("change_" + key) for key in TERMS)


def support(x: np.ndarray) -> np.ndarray:
    """Bound the scaled two-hour tendency of precipitation, moisture and lift."""
    if x.ndim != 4 or x.shape[1:3] != (32, 32) or x.shape[-1] < len(features.WX):
        raise ValueError("Incompatible weather state")
    # In features.forecast falling omega (stronger lift) is already positive.
    u = x[..., COLUMNS].astype("f")
    if not np.isfinite(u).all():
        raise ValueError("Unscreened tendencies")
    u = np.tanh(u / 0.15)
    rain = (u[..., 0] + u[..., 1]) / 2
    moisture = (u[..., 2] + u[..., 3] + u[..., 4]) / 3
    combined = (rain + moisture + u[..., 5]) / 3
    return np.stack([compare.enlarge(row) for row in combined])


def moderate(
    q: np.ndarray, density: np.ndarray, change: np.ndarray, key: str
) -> np.ndarray:
    scale, additional = VARIANTS[key]
    if change.shape != q.shape or not np.all(np.abs(change) <= 1.00001):
        raise ValueError("Invalid forecast tendency")
    # For low probabilities only fade weak returns where forecast support falls.
    # Away from a storm, density is zero and no existing rain is taken as credit.
    credit = scale * density
    if additional:
        credit = credit * (1 - 0.75 * np.tanh(3 * change))
    lift = np.maximum(0.13, q - credit)
    loss = render.smooth((0.15 - change) / 0.30)
    fade = 0.13 - (0.13 - q) * loss
    if (
        not np.all((density >= 0) & (density <= 1))
        or not np.all((q >= 0) & (q <= 1))
        or q.shape != density.shape
    ):
        raise ValueError("Invalid probability")
    return np.where(q >= 0.13, lift, fade).astype("f")


def render_field(
    b: np.ndarray,
    alt: np.ndarray,
    q: np.ndarray,
    density: np.ndarray,
    change: np.ndarray,
    mask: np.ndarray,
    h: np.ndarray,
    key: str,
) -> np.ndarray:
    return blend.interpolate(
        b, alt, moderate(q, density, change, key), mask, h, "central"
    )


def policy(group: str, member: str, key: str) -> dict:
    return {
        "group": group,
        "member": member,
        "method": key,
        "parameters": list(VARIANTS[key]),
        "control": compare.CONTROLS[group],
        "inputs": arrays.INPUTS[group],
        "source": digest(Path(__file__)),
        "blend": digest(Path(blend.__file__)),
        "budget": digest(Path(budget.__file__)),
    }


def directory(root: Path, trial: str, group: str, member: str, key: str) -> Path:
    if key not in VARIANTS:
        raise ValueError("Unknown tendency rule")
    return blend.directory(root, trial, group, member, "central").with_name(
        f"tendency-{member}-{key}"
    )


def store_file(
    path: Path,
    t: int,
    method: str,
    s: np.ndarray,
    h: np.ndarray,
    mask: np.ndarray,
    b: np.ndarray,
    maps: np.ndarray,
) -> str:
    product.protect(
        maps.reshape(-1, 3, 128, 128), b.reshape(-1, 3, 128, 128), mask[::3], h[::3]
    )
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
                raise ValueError("Stored map no longer matches method")
    else:
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(
                f, issue=t, method=method, site=s, lead=h, mask=mask[::3], maps=maps
            )
        path.with_suffix(".part").replace(path)
    return digest(path)


def run(
    root: Path, trial: str, group: str, member: str, pin: str, keys: list[str]
) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    batch = blend.Issued(root, trial, group, member, pin)
    weather = arrays.Forecasts(root, group)
    if batch.issues != weather.issues:
        raise ValueError("Different forecast origins")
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
        scene = weather.get(t)
        if not np.array_equal(scene.sites, s) or not np.array_equal(scene.leads, h):
            raise ValueError("Mismatched tendency geometry")
        change = support(scene.data)
        density = budget.coverage(b, mask, 5.0)
        for key, (dest, method) in destinations.items():
            maps = render_field(b, alt, q, density, change, mask, h, key)
            files[key][str(t)] = store_file(
                dest / f"{t}.npz", t, method, s, h, mask, b, maps
            )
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
    ap.add_argument("--methods", choices=tuple(VARIANTS), nargs="+", default=[PRIMARY])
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
