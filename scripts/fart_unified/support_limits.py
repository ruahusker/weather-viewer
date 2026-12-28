"""How many zero-support misses can a dry-cell head possibly reach?

This is a code-path diagnostic on private research archives. Extreme
uniform probabilities and the 80 dBZ ceiling are bounds, never forecasts.
All terms are calculated before radar is read. No operational output.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, cases
from scripts.fart_unified import (
    allocation,
    arrays,
    blend,
    choices,
    compare,
    daily,
    draft,
    forecast,
    formation,
    region_preds,
    risk,
    satellite,
    timing_examples,
    trio_maps,
    trio_score,
    window_maps,
)

LOG = logging.getLogger(__name__)
ARMS = ("existing", "capped", "joint")
LIMITED = ("existing", "bounded", "coupled")
INITIAL = "136374420e150435bcd29bbe16e69fd38c99c9e539d53a0409bc571fab26afbb"
STAGES = ("weak_above_10", "direct_gain", "can_blend", "can_allocate")
OBS = (
    "measured",
    "observed20",
    "unsupported",
    "unsupported_hit20",
    "unsupported_visible",
)
BANDS = (("earlier", 16, 35), ("late", 36, 60))
GROUP = "triplets"


def highest(p: np.ndarray) -> np.ndarray:
    """Optimistic log-odds limit with one float16 bin for storage rounding."""
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Not a forecast probability")
    x = p.astype("d").clip(0.001, 0.999)
    maximum = (1 / (1 + ((1 - x) / x) * np.exp(-1.6))).astype("f2")
    high = np.nextafter(maximum, np.float16(1)).astype("f")
    return np.maximum(high, p).clip(0, 1)


def targets(
    p: np.ndarray, dry: np.ndarray, mask: np.ndarray, bounded: bool = False
) -> tuple:
    """Use the exact proposed dry-head update. Then relax only its p5 ceiling."""
    x = p.astype("f")
    proposal = highest(x[..., 1]) if bounded else np.ones_like(x[..., 1])
    cap = formation.modify(x, proposal, dry, mask)
    free = x.copy()
    area = risk.pool(dry & mask) / np.maximum(risk.pool(mask), 0.01)
    free[..., 1] += 0.5 * area * (proposal - free[..., 1])
    free[..., 0] = np.maximum(free[..., 1], free[..., 0])
    forecast.check(free)
    if np.any(cap[..., 1] < x[..., 1]) or np.any(free[..., 1] < cap[..., 1]):
        raise ValueError("Non-monotone upper envelope")
    return x, cap, free


def reachable(row: choices.Pair, p: np.ndarray) -> tuple:
    """Retain actual geographic, probability and hour gates. Maximize the draw."""
    fields = [draft.expand(r, m) for r, m in zip(p, row.mask, strict=True)]
    guides = [draft.guidance(v) for v in fields]
    weak = np.stack([v[..., 0] > 0.10 for v in fields])
    opened = np.stack([r[1][0] > 0 for r in guides])
    q = np.stack([r[0] for r in guides])
    area = row.mask.reshape(-1, 32, 4, 32, 4).mean((2, 4), dtype="f")
    local = np.stack(
        [
            compare.enlarge(a * z[..., 1]) / np.maximum(compare.enlarge(a), 0.01)
            for a, z in zip(area, p, strict=True)
        ]
    )
    local = np.where(row.mask, local, 0).clip(0, 1)
    # Existing-echo credit cannot push a probability below 0.13 above 0.135.
    # A larger score can only lose credit, so zero penalty is optimistic.
    maximum = blend.interpolate(
        row.b, np.full_like(row.b, 80), q, row.mask, row.h, "central"
    )
    gated, _ = allocation.resolve(
        row.b,
        maximum,
        local,
        allocation.regional(local, row.mask),
        row.mask,
        row.h,
        "fixed",
    )
    return weak, opened, maximum >= 20, gated >= 20


def evaluate(row: choices.Pair, dry: np.ndarray, bounded: bool = False) -> np.ndarray:
    row.validate(row.m)
    if dry.shape != row.mask.shape or dry.dtype != bool or np.any(row.b[dry] >= 5):
        raise ValueError("Changed support")
    checks = [reachable(row, p) for p in targets(row.p, dry, row.mask, bounded)]
    stack = np.stack([np.stack(a, axis=1) for a in checks], axis=1)
    active = dry & row.mask
    if (
        np.any(active & (row.m >= 20) & ~stack[:, 0, -1])
        or np.any(np.diff(stack[:, :, -1].astype("i1"), axis=1) < 0)
        or np.any(stack[:, :, 1] & ~stack[:, :, 0])
        or np.any(stack[:, :, -1] & ~stack[:, :, -2])
    ):
        raise ValueError("Invalid forecast bound")
    return stack


def measured(
    y: np.ndarray, row: choices.Pair, dry: np.ndarray, flags: np.ndarray
) -> np.ndarray:
    """Count observed wet among every ceiling's reachable area separately."""
    if (
        y.shape != dry.shape
        or np.isinf(y).any()
        or np.any(np.isfinite(y) & ~row.mask)
        or flags.shape != (len(y), len(ARMS), len(STAGES), 128, 128)
    ):
        raise ValueError("Inconsistent truth")
    ok = np.isfinite(y)
    pop = [ok, ok & (y >= 20)]
    tab = []
    for cells in pop:
        focused = cells & dry
        values = np.stack(
            [
                v.sum((1, 2))
                for v in (
                    cells,
                    cells & (row.b >= 20),
                    focused,
                    focused & (row.m >= 20),
                    focused & (row.m >= 5),
                )
            ],
            -1,
        )
        counts = (flags & focused[:, None, None]).sum((-2, -1))
        tab.append(np.concatenate([values, counts.reshape(len(y), -1)], -1))
    return np.stack(tab, axis=1)


def run(root: Path, bounded: bool = False) -> None:
    cv2.setNumThreads(1)
    folder = window_maps.folder(root, GROUP, "centered").parent
    rec = archive.read(folder / "receipt.json", region_preds.TRIPLETS)
    latest = arrays.receipt(
        root, "development", "outcomes", arrays.OUTCOMES["development"]
    )
    obs = archive.read(
        root / "unified/triplets/radar/receipt.json", timing_examples.SCANS
    )
    ref = np.asarray(cases.launches(cases.load(root, "fit", satellite.PLANS["fit"])))
    logs = []
    for j, key in enumerate(sorted(rec["files"]), 1):
        t = int(key)
        src = folder / f"{t}.npz"
        if digest(src) != rec["files"][key]:
            raise ValueError("Unregistered maps")
        with np.load(src, allow_pickle=False) as z:
            pairs = list(zip(z["site"][::3], z["lead"][::3], strict=True))
            row = trio_maps.validate(z, t, rec["method"], pairs)
            dry = z["dry"]
        if arrays.training_split(t, row.h) != 2025:
            raise ValueError("Development year required")
        possible = evaluate(row, dry, bounded)
        y = trio_score.retrieve(root, pairs, t, obs["files"], latest, row.mask)[0]
        counts = measured(y, row, dry, possible)
        separate = np.repeat(daily.distant(t + row.h, ref).reshape(-1, 3).all(1), 3)
        logs.append((row.h, separate, counts))
        if j == 1 or j % 50 == 0:
            LOG.info("Dry support %d/%d", j, len(rec["files"]))
    h, far, data = (np.concatenate(a) for a in zip(*logs, strict=True))
    if len(logs) != 357 or len(h) != 8505:
        raise ValueError("Partial sample")
    result = {
        "source": region_preds.TRIPLETS,
        "radar": timing_examples.SCANS,
        "outcomes": arrays.OUTCOMES["development"],
        "code": digest(Path(__file__)),
        "maximum": "residual" if bounded else "unbounded",
        "dependencies": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                allocation,
                blend,
                compare,
                draft,
                formation,
                trio_maps,
                trio_score,
                risk,
            )
        },
    }
    arms = LIMITED if bounded else ARMS
    names = OBS + tuple(arm + "_" + stage for arm in arms for stage in STAGES)
    for k, sel in (("all", np.ones(len(h), bool)), ("separated", far)):
        out = result[k] = {}
        for band, low, high in BANDS:
            x = sel & (h >= low) & (h <= high)
            totals = data[x].sum(0)
            out[band] = {
                "frames": int(x.sum()),
                "measured_and_wet": dict(zip(names, totals.T.tolist(), strict=True)),
            }
    where = root / "unified" / "forcing" / "audit"
    where.mkdir(parents=True, exist_ok=True)
    filename = "support-unbounded.json"
    if bounded:
        previous = archive.read(where / "triplet-ceilings.json", INITIAL)
        result["replication"] = INITIAL
        for sample in ("all", "separated"):
            for band, _, _ in BANDS:
                old = previous[sample][band]["measured_and_wet"]
                new = result[sample][band]["measured_and_wet"]
                if any(new[key] != old[key] for key in old.keys() & new.keys()):
                    raise ValueError("Original forecast or radar sample changed")
                for a, b in zip(LIMITED[1:], ARMS[1:], strict=True):
                    for stage in STAGES:
                        if np.any(
                            np.asarray(new[a + "_" + stage]) > old[b + "_" + stage]
                        ):
                            raise ValueError("Unbounded ceiling exceeded")
        filename = "support-bounded.json"
    LOG.info("Reachable %s", freeze(where / filename, result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--bounded", action="store_true")
    a = p.parse_args()
    run(a.root, a.bounded)
