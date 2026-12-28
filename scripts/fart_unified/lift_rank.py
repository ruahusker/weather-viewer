"""Diagnostic fixed-count placement from M1 physics probabilities.

Use 2025 only. Each issue-hour has exactly the same multiset of dBZ values.
Grouping the archived sites is a test of relative discrimination. A national
model would have to allocate on a single, unduplicated grid.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
from scipy.special import logit

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive
from scripts.fart_unified import (
    choices,
    compare,
    lift_data,
    lift_net,
    lift_verify,
    nearby_flow,
    transition_inputs,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
GROUP = "fit"
PARENT = "nearby-count"
PIN = "6eadba2da53d8fa41176cbf837ede12c7feedc6e7232b47ceb0e05af9692d09f"
PRODUCT = "521d65347688547b918213e0b8f0aff7f685dbc6a11e72bcbd6381e765c17f35"
TRAINED = "1eb073f02f2a29421b92b53229d83f466a25ba922db71917150ecaf47597a31f"
DATA = "5516353f7b853011ecaa4a41fd6627ee5b7519f3c2182688b2a8c5a6c4ad9421"
MODES = ("point", "tail", "lift", "rotated", "local", "likelihood", "slope", "dry")
MAX_ODDS = 2.0
PREFIX = "lift-"


def anomaly(p: np.ndarray, arm: str) -> np.ndarray:
    """Compare to equal dry support and time of day for the same question."""
    if (
        arm not in MODES
        or p.ndim != 4
        or p.shape != (32, 32, len(lift_net.LABELS), len(lift_net.MODES))
        or not np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Unknown member or malformed probabilities")
    target = lift_net.LABELS.index("unsupported" if arm == "dry" else "all")
    key = "lift" if arm in ("slope", "dry") else arm
    ref = "rotated" if arm == "slope" else "clock"

    def odds(k: str) -> np.ndarray:
        f = p[..., target, lift_net.MODES.index(k)].astype("f")
        return logit(f.clip(1e-4, 1 - 1e-4))

    return np.clip(odds(key) - odds(ref), -MAX_ODDS, MAX_ODDS)


def signal(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if (
        a.shape != (32, 32)
        or mask.shape != (128, 128)
        or mask.dtype != bool
        or not np.isfinite(a).all()
    ):
        raise ValueError("Incompatible geography")
    coverage = mask.reshape(32, 4, 32, 4).mean((1, 3), dtype="f")
    z = compare.enlarge(a * coverage) / np.maximum(compare.enlarge(coverage), 1e-4)
    return np.where(mask, z * nearby_flow.SOFT, 0).astype("f")


def order(x: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Redistribute the original intensities. Break score ties by original dBZ."""
    if (
        x.ndim != 1
        or x.shape != delta.shape
        or x.dtype != np.float32
        or not np.isfinite(delta).all()
        or not np.all((x >= 5) & (x < 35))
    ):
        raise ValueError("Invalid mobile echoes")
    if not len(x) or np.ptp(delta) == 0:
        return x.copy()
    key = x.astype("d") + delta
    ix = np.lexsort((x, key))
    sorted_x = np.sort(x)
    result = np.empty_like(x)
    result[ix] = sorted_x
    return result


def allocate(
    h: np.ndarray,
    x: np.ndarray,
    mask: np.ndarray,
    bump: np.ndarray,
    by_site: bool = False,
) -> np.ndarray:
    if (
        h.ndim != 1
        or x.ndim != 3
        or len(x) != len(h)
        or x.dtype != np.float32
        or mask.shape != x.shape
        or mask.dtype != bool
        or bump.shape != x.shape
        or not np.isfinite(x).all()
        or not np.isfinite(bump).all()
        or not np.all((h >= 13) & (h <= 60))
    ):
        raise ValueError("Invalid placement data")
    allowed = mask & (x >= 5) & (x < 35) & (h[:, None, None] > 15)
    out = x.copy()
    yy, r, c = np.nonzero(allowed)
    groups = yy if by_site else h[yy]
    for g in np.unique(groups):
        use = groups == g
        ix = yy[use], r[use], c[use]
        out[ix] = order(x[ix], bump[ix])
    if (
        not np.array_equal(out >= 5, x >= 5)
        or not np.array_equal(out[~allowed], x[~allowed])
        or not np.array_equal(
            np.bincount(h, weights=(out >= 20).sum((1, 2))),
            np.bincount(h, weights=(x >= 20).sum((1, 2))),
        )
    ):
        raise ValueError("Budget or protected region changed")
    return out


class Reader:
    def __init__(self, root: Path) -> None:
        self.src = lift_data.folder(root, GROUP) / "forecasts"
        self.rec = archive.read(self.src / "receipt.json", PRODUCT)
        spec = archive.read(self.src / "method.json", self.rec["method"])
        expected = lift_verify.method(DATA, TRAINED)
        # The prediction ensemble was fit and generated on M1. The CPU
        # verifier does no inference and can use another PyTorch build.
        expected["version"]["torch"] = "2.12.1"
        self.ref = compare.Reference(root, GROUP)
        self.folder = window_maps.folder(root, GROUP, PARENT)
        self.base = archive.read(self.folder / "receipt.json", PIN)
        if (
            spec != expected
            or self.rec["files"].keys() != self.ref.meta["files"].keys()
            or self.base["files"].keys() != self.rec["files"].keys()
        ):
            raise ValueError("Incompatible experiments")
        self.issues = sorted(map(int, self.rec["files"]))

    def load(self, t: int) -> tuple:
        s, h, p = lift_verify.read(
            self.src / f"{t}.npz", self.rec["files"][str(t)], t, self.rec["method"]
        )
        if len(set(zip(s, h, strict=True))) != len(s):
            raise ValueError("Duplicate site and lead")
        b, dry = self.ref.aligned(t, s, h)
        mask = np.stack([transition_inputs.geography(str(site)) for site in s])
        row = choices.Pair(t, s, h, b, b, mask, np.empty((len(h), 0), "f"))
        row.m = trio_score.additional(self.folder, self.base, t, row)
        return row, p, dry


def issue(root: Path) -> None:
    cv2.setNumThreads(1)
    reader = Reader(root)
    spec = {
        "code": digest(Path(__file__)),
        "maps": PIN,
        "probabilities": PRODUCT,
        "clip": MAX_ODDS,
        "dbz": nearby_flow.SOFT,
        "order": list(MODES),
        "versions": {
            a.__name__: digest(Path(a.__file__))
            for a in (
                compare,
                nearby_flow,
                trio_score,
                transition_inputs,
                lift_verify,
                lift_net,
            )
        },
    }
    writers = {
        k: window_maps.Writer(
            root, GROUP, PREFIX + k, {**spec, "mode": k}, reader.issues
        )
        for k in MODES
    }
    counts = {k: np.zeros(5, dtype="i8") for k in MODES}
    for j, t in enumerate(reader.issues, 1):
        row, p, dry = reader.load(t)
        wet = row.m >= 20
        late = row.h >= 36
        for k, w in writers.items():
            score = np.stack(
                [signal(anomaly(a, k), m) for a, m in zip(p, row.mask, strict=True)]
            )
            m = allocate(row.h, row.m, row.mask, score)
            placed = m >= 20
            w.save(row, m)
            added = placed[late] & ~wet[late]
            shift = (placed[late].sum((1, 2)) - wet[late].sum((1, 2))).clip(min=0)
            counts[k] += [
                int((wet[late] & row.mask[late]).sum()),
                added.sum(),
                shift.sum(),
                (added & dry[late]).sum(),
                np.sum(wet[late] & dry[late] & row.mask[late]),
            ]
        LOG.info("Same-count terrain %d/%d", j, len(reader.issues))
    result = {
        "method": spec,
        "names": [
            "wet",
            "relocated",
            "net_between_sites",
            "new_unsupported",
            "wet_unsupported",
        ],
        "counts": {k: x.tolist() for k, x in counts.items()},
        "maps": {k: w.finish() for k, w in writers.items()},
    }
    LOG.info("Fixed-area terrain %s", freeze(reader.src / "ranking.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    issue(parser.parse_args().root)
