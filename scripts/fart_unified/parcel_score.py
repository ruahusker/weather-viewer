"""Verify co-moving and fixed humidity changes on a common measured sample."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import archive, cases, physics
from scripts.fart_unified import (
    compare,
    opportunities,
    outcomes,
    parcel,
    satellite,
    transition_inputs,
)
from scripts.fart_unified import patch_discrimination as disc

LOG = logging.getLogger(__name__)
KINDS = ("dry", "new_dry", "hit_two")
COLUMNS = [
    j
    for name in KINDS
    for i in (opportunities.GROUPS.index(name),)
    for j in (2 * i, 2 * i + 1)
]
DRAWS = 8000


def collect(
    root: Path, ref: compare.Reference, files: dict, labels: dict, t: int
) -> tuple:
    group = ref.info["group"]
    path, _, method = archive.check(
        root, ref.info, satellite.PLANS[group], t, "physics", files[str(t)]
    )
    s, h, b, dry = ref.load(t)
    mask = np.stack([transition_inputs.geography(str(k)) for k in s])
    target = root / "storm" / group / "labels" / f"{t}.npz"
    if digest(target) != labels["files"][str(t)]:
        raise ValueError("Changed radar targets")
    with np.load(target, allow_pickle=False) as f:
        archive.aligned(f, ref.info, t, labels["method"])
        y = f["y"].reshape(-1, 128, 128)
    counts = opportunities.bins(y, b, dry, mask, s, h)[..., COLUMNS]
    with np.load(path, allow_pickle=False) as f:
        archive.aligned(f, ref.info, t, method)
        if not np.array_equal(f["site"], s[::3]) or not np.array_equal(
            f["lead"], h[::3]
        ):
            raise ValueError("Clock does not match")
        values, valid, at, offset = f["x"], f["mask"], f["at"], f["offset"]
    terms = np.zeros((len(disc.BANDS), len(KINDS), 5 + len(parcel.NAMES)), "d")
    for j, (x, v, a, o) in enumerate(zip(values, valid, at, offset, strict=True)):
        features, known = parcel.sequence(x, v, a, o)
        for i in range(3):
            k = 3 * j + i
            ix = int(h[k] >= 36)
            original = counts[k].reshape(-1, len(COLUMNS))
            labels_now = original * known[i].reshape(-1, 1)
            z = features[i].reshape(-1, len(parcel.NAMES))
            terms[ix, :, :2] += original.sum(0).reshape(-1, 2)
            terms[ix, :, 2:4] += labels_now.sum(0).reshape(-1, 2)
            score = disc.auc_terms(z, labels_now)
            eligible = score[:, 0, 1] > 0
            terms[ix, :, 4] += eligible
            terms[ix, :, 5:] += score[..., 0] / np.maximum(score[..., 1], 1)
    return terms


def detail(y: np.ndarray, t: np.ndarray) -> dict:
    if y.shape != (len(t), 5 + len(parcel.NAMES)) or not np.isfinite(y).all():
        raise ValueError("Unknown diagnostic")
    group, draws = surface_scores.records(t, draws=DRAWS)
    data = late_decision.combine(y, group, draws)
    count = data[:, 4]
    result = dict(
        zip(
            ("total", "wet", "covered", "wet_covered", "scenes"),
            map(int, data[0, :5]),
            strict=True,
        )
    )
    if not count[0]:
        return result
    keep = count > 0
    auc = data[keep, 5:] / count[keep, None]
    if not ((auc >= 0) & (auc <= 1)).all():
        raise ValueError("Bad AUC sum")

    def describe(z: np.ndarray) -> dict:
        return {
            "value": float(z[0]),
            "ci": surface_scores.bounds(z[1:]) if len(z) > 1 else None,
        }

    metrics = {k: describe(auc[:, i]) for i, k in enumerate(parcel.NAMES)}
    for name in parcel.LAYERS:
        a = auc[:, parcel.NAMES.index(name + "_along")]
        for method in ("fixed", "opposite"):
            metrics[name + "_vs_" + method] = describe(
                a - auc[:, parcel.NAMES.index(name + "_" + method)]
            )
    result["draws"] = int(keep.sum() - 1)
    result["scores"] = metrics
    return result


def run(root: Path, group: str, pin: str) -> None:
    cv2.setNumThreads(1)
    ref = compare.Reference(root, group)
    files = archive.complete(root, ref.info, satellite.PLANS[group], "physics", pin)
    lab = outcomes.PINS[group]
    labels = archive.read(root / "storm" / group / "labels" / "receipt.json", lab)
    issues = np.array(cases.launches(ref.info))
    rows = []
    for j, t in enumerate(issues, 1):
        rows.append(collect(root, ref, files, labels, int(t)))
        if j == 1 or j % 4 == 0:
            LOG.info("Motion %d/%d", j, len(issues))
    data = np.stack(rows)
    result = {
        "archive": pin,
        "labels": lab,
        "control": compare.CONTROLS[group],
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (parcel, physics, disc, opportunities, transition_inputs)
        },
        "columns": parcel.NAMES,
        "groups": KINDS,
        "by_issue": dict(zip(map(str, issues), data.tolist(), strict=True)),
    }
    for j, (band, _, _) in enumerate(disc.BANDS):
        result[band] = {k: detail(data[:, j, i], issues) for i, k in enumerate(KINDS)}
    folder = root / "unified" / "forcing" / group / "diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    LOG.info("Material humidity %s", freeze(folder / "motion.json", result))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("group", choices=("extra", "fit"))
    ap.add_argument("physics")
    args = ap.parse_args()
    run(args.root, args.group, args.physics)
