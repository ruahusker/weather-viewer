"""Limit new forecast area using only the issued weather grid.

The preliminary forecast is fixed before the adjustment. Allocation may
compare regions at a single issuance and lead. No future labels, verification
footprints or storm histories enter. Check both the local and regional rules
with the identical weather, baseline and full field of forecast increments.
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, render
from scripts.fart_unified import blend, compare, draft, tendency, verification

LOG = logging.getLogger(__name__)
FRACTION = 0.003
WIDTH = 0.06
SIGMA = 12.0
METHODS = {"regional": (0.30, True), "point": (0.0, True), "fixed": (0.30, False)}
SOURCE = "trend"


def regional(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Smooth over about 36 km in each direction with no zero-padding bias."""
    if (
        mask.dtype != bool
        or p.shape != mask.shape
        or p.ndim != 3
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Regional probabilities")
    result = np.zeros_like(p, dtype="f")
    for j, (v, m) in enumerate(zip(p, mask, strict=True)):
        denom = cv2.GaussianBlur(
            m.astype("f"), (0, 0), SIGMA, borderType=cv2.BORDER_CONSTANT
        )
        num = cv2.GaussianBlur(
            np.where(m, v, 0).astype("f"), (0, 0), SIGMA, borderType=cv2.BORDER_CONSTANT
        )
        result[j] = np.where(m, num / np.maximum(0.01, denom), 0)
    return np.clip(result, 0, 1)


def power(dbz: np.ndarray) -> np.ndarray:
    return np.where(dbz >= 5, 10.0 ** (dbz.astype("d") * 0.1), 0.0)


def minimum(x: np.ndarray) -> np.ndarray:
    """Inverse cubic smoothstep on the unit interval."""
    return 0.5 - np.sin(np.arcsin(np.clip(1.0 - 2.0 * x, -1.0, 1.0)) / 3.0)


def competition(
    score: np.ndarray, old: np.ndarray, new: np.ndarray, n: int, floor: float
) -> float:
    """One price for the whole lead. Equal scores at the boundary stay together.

    Rank by the largest center of the soft transition still producing a 20
    dBZ echo. In this way a pixel barely reaching 20 needs stronger support
    than a more confident intensity proposal. No truncation of a drawn field.
    """
    if (
        old.ndim != 1
        or old.shape != new.shape
        or old.shape != score.shape
        or np.any(old >= 20)
        or np.any(new < 20)
        or n < 0
        or not np.all((score >= 0) & (score <= 1))
        or not np.isfinite(old).all()
        or not np.isfinite(new).all()
    ):
        raise ValueError("Invalid allocation")
    if len(old) <= n:
        return floor
    a = power(old)
    need = minimum((100.0 - a) / (power(new) - a))
    rank = score - WIDTH * (need - 0.5)
    j = len(rank) - n - 1
    return max(float(floor), float(np.partition(rank, j)[j]) + 1.0e-5)


def resolve(
    b: np.ndarray,
    m: np.ndarray,
    p: np.ndarray,
    wide: np.ndarray,
    mask: np.ndarray,
    h: np.ndarray,
    key: str,
) -> tuple:
    if (
        b.ndim != 3
        or not b.shape == m.shape == p.shape == wide.shape == mask.shape
        or h.shape != (len(b),)
        or mask.dtype != bool
        or any(not np.isfinite(z).all() for z in (b, m, p, wide))
        or not np.all((p >= 0) & (p <= 1) & (wide >= 0) & (wide <= 1))
        or not np.array_equal(b >= 35, m >= 35)
    ):
        raise ValueError("Invalid competition")
    mix, limit = METHODS[key]
    score = (1 - mix) * p + mix * wide
    output = m.copy()
    stats = []
    for u in sorted(set(h.tolist())):
        ix = np.flatnonzero(h == u)
        old, new, valid, local = b[ix], m[ix], mask[ix], score[ix]
        floor = 0.20 + 0.05 * render.smooth((36.0 - u) / 15.0)
        active = valid & (old < 20) & (new >= 20)
        n = int(valid.sum() * FRACTION)
        cut = (
            competition(local[active], old[active], new[active], n, floor)
            if limit
            else floor
        )
        # Preserve the registered dissipation and untouched cores. Smooth the
        # positive power increment before applying the ordinary display floor.
        added = valid & (new > old) & (old < 35)
        gain = render.smooth((local[added].astype("d") - cut) / WIDTH + 0.5)
        za = power(old[added])
        zb = power(new[added])
        z = za + gain * (zb - za)
        dbz = 10.0 * np.log10(np.maximum(1.0, z))
        new[added] = np.where(z >= 10.0**0.5, np.maximum(old[added], dbz), old[added])
        count = int(np.count_nonzero(valid & (old < 20) & (new >= 20)))
        if limit and count > n:
            raise ValueError("Unmet weather area bound")
        stats.append([u, int(valid.sum()), int(active.sum()), n, cut, count])
        output[ix] = new
    return output, stats


def directory(root: Path, trial: str, group: str, member: str, key: str) -> Path:
    if key not in METHODS:
        raise ValueError("Unknown competition")
    return blend.directory(root, trial, group, member, "central").with_name(
        f"allocation-{member}-{key}"
    )


def policy(group: str, member: str, key: str) -> dict:
    return {
        "group": group,
        "member": member,
        "key": key,
        "parameters": list(METHODS[key]),
        "control": compare.CONTROLS[group],
        "program": digest(Path(__file__)),
        "tendency": digest(Path(tendency.__file__)),
        "fraction": FRACTION,
        "width": WIDTH,
        "sigma": SIGMA,
    }


class Forecast:
    def __init__(
        self, root: Path, trial: str, group: str, member: str, pin: str
    ) -> None:
        self.home = tendency.directory(root, trial, group, member, SOURCE)
        self.maps = archive.read(self.home / "receipt.json", pin)
        spec = archive.read(self.home / "method.json", self.maps["method"])
        if any(spec[k] != v for k, v in tendency.policy(group, member, SOURCE).items()):
            raise ValueError("Wrong trend forecast")
        self.pin = spec["probabilities"]
        self.probs, method = draft.check_forecasts(self.home.parent, self.pin, group)
        self.arm = method["arms"].index(member)
        self.control = compare.Reference(root, group)
        if (
            not self.control.meta["files"].keys()
            == self.maps["files"].keys()
            == self.probs["files"].keys()
        ):
            raise ValueError("Incomplete roster")
        self.issues = sorted(map(int, self.maps["files"]))

    def get(self, t: int) -> tuple:
        s, h, b, _ = self.control.load(t)
        source = []
        for folder, rec, name in (
            (self.home, self.maps, "maps"),
            (self.home.parent, self.probs, "p"),
        ):
            file = folder / f"{t}.npz"
            if digest(file) != rec["files"][str(t)]:
                raise ValueError("Changed input")
            with np.load(file, allow_pickle=False) as z:
                if (
                    int(z["issue"]) != t
                    or str(z["method"]) != rec["method"]
                    or not np.array_equal(z["site"], s)
                    or not np.array_equal(z["lead"], h)
                ):
                    raise ValueError("Different issue")
                if name == "maps":
                    source.extend([z[name], np.repeat(z["mask"], 3, axis=0)])
                else:
                    source.append(z[name][:, self.arm, ..., 1].astype("f"))
        m, mask, coarse = source
        # Area-normalized interpolation at geographic boundaries.
        area = mask.reshape(-1, 32, 4, 32, 4).mean((2, 4), dtype="f")
        p = np.stack(
            [
                compare.enlarge(row * support)
                / np.maximum(compare.enlarge(support), 0.01)
                for row, support in zip(coarse, area, strict=True)
            ]
        )
        return s, h, b, m, mask, np.where(mask, p, 0).clip(0, 1)


def run(
    root: Path, trial: str, group: str, member: str, pin: str, methods: list[str]
) -> None:
    cv2.setNumThreads(1)
    src = Forecast(root, trial, group, member, pin)
    dests = {}
    files = {k: {} for k in methods}
    budget = {k: {} for k in methods}
    for k in methods:
        dest = directory(root, trial, group, member, k)
        dest.mkdir(exist_ok=True)
        sig = freeze(
            dest / "method.json",
            {**policy(group, member, k), "parent": pin, "probabilities": src.pin},
        )
        dests[k] = dest, sig
    for i, t in enumerate(src.issues, 1):
        if shutil.disk_usage(root).free < 24 * 2**30:
            raise RuntimeError("Research storage budget")
        s, h, b, m, mask, p = src.get(t)
        wide = regional(p, mask)
        for k, (dest, sig) in dests.items():
            maps, stats = resolve(b, m, p, wide, mask, h, k)
            files[k][str(t)] = tendency.store_file(
                dest / f"{t}.npz", t, sig, s, h, mask, b, maps
            )
            budget[k][str(t)] = stats
        if i == 1 or i % 6 == 0:
            LOG.info("%s %d/%d issued", group, i, len(src.issues))
    for k, (dest, sig) in dests.items():
        record = freeze(dest / "budget.json", budget[k])
        LOG.info(
            "%s %s %s",
            group,
            k,
            freeze(
                dest / "receipt.json",
                {"files": files[k], "method": sig, "allocation": record},
            ),
        )


def evaluate(
    root: Path,
    trial: str,
    group: str,
    member: str,
    pins: list[str],
    methods: list[str],
    workers: int,
) -> None:
    items = {}
    for k, pin in zip(methods, pins, strict=True):
        dest = directory(root, trial, group, member, k)
        items[k] = verification.lock(root, group, dest, pin, policy(group, member, k))
        rec = items[k][1]
        archive.read(dest / "budget.json", rec["allocation"])
    verification.verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument("--member", choices=blend.MEMBERS, default=draft.PRIMARY)
    ap.add_argument(
        "--methods", choices=tuple(METHODS), nargs="+", default=["regional"]
    )
    opts = ap.add_mutually_exclusive_group(required=True)
    opts.add_argument("--parent")
    opts.add_argument("--verify", nargs="+")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if len(set(a.methods)) != len(a.methods):
        raise ValueError("Duplicate methods")
    if a.parent:
        run(a.root, a.trial, a.group, a.member, a.parent, a.methods)
    else:
        evaluate(a.root, a.trial, a.group, a.member, a.verify, a.methods, a.workers)
