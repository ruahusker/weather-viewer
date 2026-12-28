"""Paired 20 dBZ probabilities before any private echo map is drawn.

Score both models against the same measured cells at each screen. A 12 km
probability represents 16 native cells. Count every individual measured
outcome, including clear cells. The within-scene ranking diagnostic weights
wet-clear pairs and gives half credit on ties. It cannot reward distinguishing
wet launch dates from dry dates. No statistics feed back into the forecast.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import surface_scores as sampling
from scripts.fart_storm import archive, score
from scripts.fart_unified import arrays, scene_audit
from scripts.fart_unified import polar_predict as prediction
from scripts.fart_unified import polar_rescore as study

LOG = logging.getLogger(__name__)
TARGETS = ("original", "rho90")
DOMAINS = ("all", "unsupported", "permitted")


def pool(v: np.ndarray) -> np.ndarray:
    if v.dtype != bool or v.shape != (128, 128):
        raise ValueError("Expected one 3 km event tile")
    return v.reshape(32, 4, 32, 4).sum((1, 3), dtype="i8").ravel()


def credit(values: np.ndarray, wet: np.ndarray, total: np.ndarray) -> float:
    """Correctly ranked wet-clear pairs, **within one scene**."""
    if not wet.any() or np.array_equal(wet, total):
        return 0.0
    order = values.argsort()
    p = values[order]
    starts = np.r_[0, np.flatnonzero(p[1:] != p[:-1]) + 1]
    w = np.add.reduceat(wet[order], starts)
    c = np.add.reduceat((total - wet)[order], starts)
    return float(np.dot(w, c.cumsum() - 0.5 * c))


def part(prob: np.ndarray, valid: np.ndarray, events: np.ndarray) -> np.ndarray:
    """Return native exposure, events, predictions, errors and concordance sums."""
    if (
        events.shape != (len(TARGETS), 128, 128)
        or events.dtype != bool
        or (events & ~valid).any()
        or (events[1] & ~events[0]).any()
        or prob.shape != (2, 32, 32)
        or not np.all((prob >= 0) & (prob <= 1))
    ):
        raise ValueError("Mismatched probability sample")
    p = prob.astype("d").reshape(2, -1)
    area = pool(valid)
    n = int(area.sum())
    amounts = p @ area
    squares = (p * p) @ area
    rows = []
    for event in events:
        wet = pool(event)
        y = int(wet.sum())
        errors = squares + y - 2 * (p @ wet)
        ranks = [credit(x, wet, area) for x in p]
        rows.append([n, y, *amounts, *errors, y * (n - y), *ranks])
    return np.array(rows)


def results(blocks: tuple, matrix: np.ndarray) -> dict:
    if matrix.ndim != 2 or matrix.shape[1] != 9 or (matrix[:, 0] < matrix[:, 1]).any():
        raise ValueError("Wrong sufficient statistics")
    n, y = matrix[:, :2].sum(0)
    pairs = matrix[:, 6].sum()
    if not n or not pairs:
        raise ValueError("Empty comparison")

    def compare(x: np.ndarray, weight: np.ndarray) -> dict:
        vals, dist = sampling.interval(x, weight, blocks)
        return {
            "original": float(vals[0]),
            "cleaner": float(vals[1]),
            "delta": float(vals[1] - vals[0]),
            "interval": sampling.bounds(dist[:, 1] - dist[:, 0]),
        }

    return {
        "measured": int(n),
        "wet": int(y),
        "occurrence": float(y / n),
        "pairs": int(pairs),
        "forecast": compare(matrix[:, 2:4], matrix[:, 0]),
        "brier": compare(matrix[:, 4:6], matrix[:, 0]),
        "within_scene_auc": compare(matrix[:, 7:9], matrix[:, 6]),
    }


def evaluate(root: Path, group: str, model: str, pin: str, masks: str) -> str:
    src = study.Masks(root, group, masks)
    if tuple(study.TESTS[:2]) != TARGETS:
        raise ValueError("Different screen order")
    data = scene_audit.Calendar(root, group)
    home = prediction.folder(root, group)
    rec = archive.read(home / "receipt.json", pin)
    if archive.read(home / "method.json", rec["method"]) != prediction.method(
        group, model
    ) or set(rec["files"]) != set(map(str, data.reader.issues)):
        raise ValueError("Different forecast calendar")
    starts = []
    table = []
    for t in data.reader.issues:
        row, dry, y, _, _ = data.data(t)
        r = arrays.Launch(t, row.s, row.h, np.empty(0))
        p = prediction.read(home, rec, r)
        sums = np.zeros((len(DOMAINS), len(TARGETS), 9))
        for i in np.flatnonzero(row.h >= 36):
            ok = np.isfinite(y[i])
            evt = src.get(str(row.s[i]), t + int(row.h[i]), y[i])[:2]
            for k, mask in enumerate((ok, ok & dry[i], ok & ~dry[i])):
                sums[k] += part(p[i], mask, evt & mask)
        if not np.allclose(
            sums[0, :, :6], sums[1:, :, :6].sum(0), atol=1e-6, rtol=1e-10
        ):
            raise ValueError("Lost a radar cell")
        starts.append(t)
        table.append(sums)
        LOG.info("Scored %s %d/%d", group, len(starts), len(data.reader.issues))
    src.validate()
    blocks = sampling.records(np.asarray(starts), draws=8000)
    v = np.stack(table)
    out = {
        name: {domain: results(blocks, v[:, d, k]) for d, domain in enumerate(DOMAINS)}
        for k, name in enumerate(TARGETS)
    }
    before = data.scores["late"]
    original = out["original"]
    for d, k in zip(DOMAINS[1:], ("zero", "permitted"), strict=True):
        if any(
            original[d][q] != before["weather_support"][k][q]
            for q in ("measured", "wet")
        ):
            raise ValueError("Missing original support stratum")
    return freeze(
        home / "probability.json",
        {
            "method": digest(Path(__file__)),
            "group": group,
            "prediction": pin,
            "targets": masks,
            "radar": arrays.OUTCOMES[group],
            "model": model,
            "reference": scene_audit.SCORES[group],
            "weeks": blocks[1].shape[1],
            "starts": starts,
            "late": out,
            "per_issue": v.tolist(),
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=study.fields.GROUPS)
    p.add_argument("model")
    p.add_argument("forecast")
    p.add_argument("masks")
    a = p.parse_args()
    LOG.info(
        "Probability check %s", evaluate(a.root, a.group, a.model, a.forecast, a.masks)
    )
