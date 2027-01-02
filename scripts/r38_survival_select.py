"""Pick one operating point using the full primary 2025 development sample.

Screen the clear-cell burden at a common minimum detection. This fast count
is only a shortlist. Recreate and score the native output independently with
r38_verify and r38_gate. There is no alternate clock or holdout input.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)


def screen(root: Path) -> list:
    directory = root / "confidence/tuning"
    with np.load(directory / "support.npz") as z:
        data = z["values"]
    with np.load(root / "scores/harborNative/2025/scores.npz") as z:
        if len(z["stamps"]) != 104 or not all(
            s.startswith("2025") for s in z["stamps"]
        ):
            raise ValueError("Expected 2025")
        scores = z["scores"][:, :, :, 1].sum((0, 2))
        fields = list(z["fields"])
    support, area, clear, before, w, observed, prev, h, _ = np.ascontiguousarray(data.T)
    # Preserve anomalous cases such as a new unsupported echo in a dry sector.
    active = before >= 20
    keep = (before >= 12.98) & (before <= 30.02)
    support, area, clear, before, w, observed, prev, h, active = (
        v[keep] for v in (support, area, clear, before, w, observed, prev, h, active)
    )
    middle = (h >= 4) & (h <= 12)
    stage = np.select([h <= 3, middle], [0, 1], 2)
    event = np.where(observed < 5, 0, np.where(observed < 20, 1, 2))
    ix = stage * 6 + event * 2 + (prev >= 20).astype("i4")
    bins = np.bincount(ix[active], minlength=18)
    ref = scores[
        :,
        :,
        [
            fields.index(k)
            for k in ("hit", "wet", "false_clear", "clear", "fcst", "trail", "left")
        ],
    ]
    baseline = np.stack([ref[:3].sum(0), ref[3:12].sum(0), ref[12:].sum(0)])
    reference = baseline[:, :, :].copy()

    def stats(a: np.ndarray) -> np.ndarray:
        tt, wet, ff, dry, n, t, v = np.moveaxis(a, -1, 0)
        return np.stack(
            [tt / wet, 1000 * ff / dry, 1 - tt / n, t / v, tt / (wet + n - tt)], -1
        )

    prior = stats(np.stack([reference[1], reference.sum(0), reference[2]]))
    LOG.info("Development F04-12 %s", prior[0].round(4))
    best = []
    for crowd, retreat in itertools.product(
        (0.0, 1.0, 2.0, 3.0, 4.0), (0.0, 1.5, 3.0, 5.0)
    ):
        key = support - crowd * area - retreat * clear
        for slope in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            # At 2-decimal resolution a value just below a cutoff can round to 20.
            # Resolve the few borderline differences with a native verification pass.
            low = before - 20 + 7 * w >= 0
            high = before - 20 - 10 * w >= 0
            score = key + (before - 20) / (slope * w)
            for pivot in np.arange(-4.0, 0.1, 0.125):
                called = high | (low & (score >= pivot))
                changes = (np.bincount(ix[called], minlength=18) - bins).reshape(
                    3, 3, 2
                )
                base = baseline[:, 2].copy()
                base[:, 0] += changes[:, 2].sum(1)
                base[:, 2] += changes[:, 0].sum(1)
                base[:, 4] += changes.sum((1, 2))
                base[:, 5] += changes[:, 0, 1]
                val = stats(np.stack([base[1], base.sum(0), base[2]]))
                detect = val[:, 0] - prior[:, :2, 0].max(1)
                false = val[:, 1] - prior[:, 2, 1]
                if (
                    (detect[:2] < 0.003).any()
                    or (false[:2] > 0).any()
                    or (val[:2, 2] > prior[:2, 2, 2]).any()
                ):
                    continue
                # Avoid an operating point that gains at the cost of overlong rain.
                objective = (
                    val[:, 4] @ np.array([0.6, 0.3, 0.1])
                    - 0.22 * val[0, 3]
                    - 0.002 * val[0, 1]
                )
                best.append(
                    {
                        "point": [float(pivot), slope, crowd, retreat],
                        "objective": float(objective),
                        "metrics": val.tolist(),
                    }
                )
    best.sort(key=lambda x: -x["objective"])
    (directory / "ranking.json").write_text(json.dumps(best, indent=2))
    LOG.info("Passing count %d", len(best))
    for row in best[:4]:
        LOG.info("%s %s", row["point"], np.round(row["metrics"][0], 5))
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    screen(p.parse_args().root)
