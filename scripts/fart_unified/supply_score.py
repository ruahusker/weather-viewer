"""Evaluate earlier forecast support at the count of final gentle predictions."""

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
    arrays,
    compare,
    parcel,
    satellite,
    supply,
    timing_paths,
    timing_skill,
    timing_stability,
    transition_inputs,
)

LOG = logging.getLogger(__name__)
KINDS = ("common", "additional")
BANDS = ("earlier", "late")
SIZE = 6 + 2 * len(supply.KEYS)


def evaluate(pred: tuple, y: np.ndarray, initial: np.ndarray) -> np.ndarray:
    """All contenders get the same measured scenes, locations and number of wet cells."""
    cells, valid, scores = pred
    if (
        y.shape != (2, 128, 128)
        or initial.shape != y.shape[1:]
        or np.isinf(y).any()
        or not np.isfinite(initial).all()
        or not np.isfinite(scores).all()
        or valid.shape != cells.shape
        or valid.dtype != bool
        or scores.shape != (len(cells), len(supply.KEYS))
    ):
        raise ValueError("Missing or mismatched endpoints")
    out = np.zeros((2, SIZE), "d")
    hit = (y[0].ravel()[cells] >= 20) & np.isfinite(y[1].ravel()[cells])
    base = initial.ravel()[cells] >= 20
    target = y[1].ravel()[cells] >= 20
    for j, mask in enumerate((hit & base, hit & ~base)):
        ok = mask & valid
        truth = target[ok]
        count = int((scores[ok, 1] >= 20).sum())
        out[j, :6] = [
            mask.sum(),
            target[mask].sum(),
            ok.sum(),
            truth.sum(),
            count,
            float(truth.any() and not truth.all()),
        ]
        if ok.any():
            for k, z in enumerate(scores[ok].T):
                out[j, 6 + 2 * k : 8 + 2 * k] = timing_skill.rank(z, truth, count)
            if abs(out[j, 8] - ((scores[ok, 1] >= 20) & truth).sum()) > 1e-7:
                raise ValueError("Could not reproduce gentle hits")
    return out


def describe(a: np.ndarray, t: np.ndarray) -> dict:
    if a.shape != (len(t), SIZE) or not np.isfinite(a).all():
        raise ValueError("Unknown supply score")
    weeks, draws = surface_scores.records(t, draws=8000)
    totals = late_decision.combine(a, weeks, draws)
    counts = ("total", "wet", "covered", "wet_covered", "budget", "scenes")
    report = dict(zip(counts, map(int, totals[0, :6]), strict=True))
    if not report["scenes"]:
        return report

    def row(x: np.ndarray) -> dict:
        return {"value": float(x[0]), "ci": surface_scores.bounds(x[1:])}

    hits = totals[:, 6::2]
    auc = np.divide(
        totals[:, 7::2],
        totals[:, 5, None],
        out=np.full_like(hits, np.nan),
        where=totals[:, 5, None] > 0,
    )
    scores = report["scores"] = {}
    for j, k in enumerate(supply.KEYS):
        scores[k] = {"auc": row(auc[:, j]), "change_hits": row(hits[:, j] - hits[:, 1])}
        if k.endswith("_upstream"):
            for d, idx in (("fixed", j - 1), ("downstream", j + 1)):
                scores[k][d + "_auc"] = row(auc[:, j] - auc[:, idx])
                scores[k][d + "_hits"] = row(hits[:, j] - hits[:, idx])
    return report


def collect(
    ref: compare.Reference,
    path: Path,
    method: str,
    t: int,
    h: np.ndarray,
    y: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        archive.aligned(z, ref.info, t, method)
        s, v, at, offset = z["site"], z["mask"], z["at"], z["offset"]
        wind = z["x"][..., supply.WIND].astype("f")
        site, hour, base, _ = ref.load(t)
        if (
            not np.array_equal(site[::3], s)
            or not np.array_equal(hour, h)
            or not np.array_equal(base, b)
            or not np.array_equal(z["lead"], h[::3])
            or wind.shape != (len(s), 5, parcel.SIZE, parcel.SIZE, 2)
        ):
            raise ValueError("Incompatible earlier forecasts")
    data = np.zeros((2, 2, 2, SIZE), "d")
    for idx, name in enumerate(s):
        mask = transition_inputs.geography(str(name))
        j = 3 * idx + 2
        for lag in (1, 2):
            hours = [j - lag, j]
            pred = supply.forecast(
                b[hours],
                c[hours],
                mask,
                wind[idx, -lag - 1 :],
                v[idx],
                at[idx],
                offset[idx],
            )
            data[int(h[j] >= 36), lag - 1] += evaluate(pred, y[hours], b[j - lag])
    return data


def run(root: Path, group: str, pin: str) -> None:
    if group not in ("extra", "fit"):
        raise ValueError("Historical launches only")
    cv2.setNumThreads(1)
    ref = compare.Reference(root, group)
    files = archive.complete(root, ref.info, satellite.PLANS[group], "physics", pin)
    rows, card = timing_skill.read(root, group)
    data = {}
    for i, (t, h, y, b, c) in enumerate(rows, 1):
        if str(t) in data or arrays.training_split(t, h) != (
            2024 if group == "extra" else 2025
        ):
            raise ValueError("Wrong year or duplicated issue")
        path, _, method = archive.check(
            root, ref.info, satellite.PLANS[group], t, "physics", files[str(t)]
        )
        data[str(t)] = collect(ref, path, method, t, h, y, b, c)
        if i == 1 or i % 4 == 0:
            LOG.info("Compared %s/%s", i, len(files))
    if set(map(int, data)) != set(cases.launches(ref.info)):
        raise ValueError("Incomplete calendar")
    out = {
        "archive": pin,
        "group": group,
        "reference": compare.CONTROLS[group],
        "forecast": timing_paths.CENTER[group],
        "scores": timing_stability.BASELINE[group],
        "labels": arrays.OUTCOMES[group],
        "code": digest(Path(__file__)),
        "sources": {
            m.__name__: digest(Path(m.__file__))
            for m in (
                supply,
                parcel,
                physics,
                timing_skill,
                transition_inputs,
                late_decision,
                surface_scores,
            )
        },
        "by_issue": {k: x.tolist() for k, x in data.items()},
        "keys": supply.KEYS,
    }
    ticks = np.asarray(list(map(int, data)))
    a = np.stack(list(data.values()))
    for i, k in enumerate(BANDS):
        out[k] = {}
        for lag in (1, 2):
            out[k][str(lag)] = {
                name: describe(a[:, i, lag - 1, j], ticks)
                for j, name in enumerate(KINDS)
            }
        common = out[k]["2"]["common"]
        signed = card[k]["two_hour20"]
        if (
            common["wet"] != signed["retained"]["eligible"]
            or common["total"] - common["wet"] != signed["stale"]["eligible"]
        ):
            raise ValueError("Timing scores do not match")
    folder = root / "unified" / "forcing" / group / "diagnostics"
    folder.mkdir(exist_ok=True, parents=True)
    LOG.info("Supply scores %s", freeze(folder / "supply.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=("extra", "fit"))
    parser.add_argument("physics")
    args = parser.parse_args()
    run(args.root, args.group, args.physics)
