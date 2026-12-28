"""Repeat the 33 km supply comparison on nested, forecast-only footprints."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import (
    compare,
    parcel,
    satellite,
    supply,
    timing_paths,
    timing_skill,
    transition_inputs,
)
from scripts.fart_unified import supply_score as score

LOG = logging.getLogger(__name__)
SAMPLES = ("wide", "paired", "forward", "gained")
NAMES = ("gentle", "fixed", "upstream", "downstream")
LOC = [
    supply.KEYS.index(k)
    for k in ("gentle", "gentle_33_fixed", "gentle_33_upstream", "gentle_33_downstream")
]
COLS = 6 + 2 * len(NAMES)


def predict(
    b: np.ndarray,
    c: np.ndarray,
    mask: np.ndarray,
    wind: np.ndarray,
    valid: np.ndarray,
    at: np.ndarray,
    offset: np.ndarray,
) -> tuple:
    cells = np.flatnonzero(mask & (c[0] >= 20))
    if not len(cells):
        return cells, np.empty((4, 0), bool), np.empty((0, 4), "f")
    loc, ok = supply.positions(wind, valid, at, offset, cells)
    fields, full = supply.fractions(b[0], c[0], mask, loc)
    scores = np.column_stack([b[1].ravel()[cells], c[1].ravel()[cells], fields])[:, LOC]
    native = (loc[:, :1] + (at - 64 - offset)[::-1].astype("f")) / 2
    _, up = supply.trace(wind, valid, native, -1)
    count = cv2.boxFilter(
        mask.astype("f"),
        cv2.CV_32F,
        (11, 11),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    local = parcel.sample(count, loc) == 121
    wide = ok & full
    paired = ok & local.all(1)
    forward = up[:, 0] & local[:, :2].all(1)
    if np.any(wide & ~paired) or np.any(paired & ~forward):
        raise ValueError("Motion supports must be nested")
    return cells, np.stack([wide, paired, forward, forward & ~wide]), scores


def evaluate(pred: tuple, y: np.ndarray, b: np.ndarray) -> np.ndarray:
    ids, masks, z = pred
    if (
        y.shape != (2, 128, 128)
        or np.isinf(y).any()
        or b.shape != y.shape[1:]
        or not np.isfinite(b).all()
        or masks.shape != (4, len(ids))
        or masks.dtype != bool
        or z.shape != (len(ids), 4)
        or not np.isfinite(z).all()
    ):
        raise ValueError("Broken sample")
    good = (y[0].ravel()[ids] >= 20) & np.isfinite(y[1].ravel()[ids])
    wet = y[1].ravel()[ids] >= 20
    base = b.ravel()[ids] >= 20
    a = np.zeros((2, len(SAMPLES), COLS), "d")
    for j, eligible in enumerate((good & base, good & ~base)):
        for i, footprint in enumerate(masks):
            selected = eligible & footprint
            truth = wet[selected]
            count = int((z[selected, 0] >= 20).sum())
            a[j, i, :6] = [
                eligible.sum(),
                wet[eligible].sum(),
                selected.sum(),
                truth.sum(),
                count,
                float(truth.any() and not truth.all()),
            ]
            # Upstream-only comparisons intentionally have no reversed field.
            n = 4 if i < 2 else 3
            for k, vals in enumerate(z[selected, :n].T):
                a[j, i, 6 + 2 * k : 8 + 2 * k] = timing_skill.rank(vals, truth, count)
            if abs(a[j, i, 6] - int((truth & (z[selected, 0] >= 20)).sum())) > 1e-7:
                raise ValueError("Budget did not reproduce")
    return a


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
            raise ValueError("Different forecasts")
    out = np.zeros((2, 2, 2, len(SAMPLES), COLS), "d")
    for k, name in enumerate(s):
        mask = transition_inputs.geography(str(name))
        j = 3 * k + 2
        for lag in (1, 2):
            ix = [j - lag, j]
            p = predict(b[ix], c[ix], mask, wind[k, -lag - 1 :], v[k], at[k], offset[k])
            out[int(h[j] >= 36), lag - 1] += evaluate(p, y[ix], b[j - lag])
    return out


def summary(a: np.ndarray, t: np.ndarray, reverse: bool) -> dict:
    if a.shape != (len(t), COLS) or not np.isfinite(a).all():
        raise ValueError("Missing supply scores")
    weeks, draws = surface_scores.records(t, draws=8000)
    leave = 1 - np.eye(draws.shape[1], dtype=int)
    v = late_decision.combine(a, weeks, np.concatenate([draws, leave]))
    count = v[:, 5, None]
    report = dict(
        zip(
            ("all", "wet", "covered", "wet_covered", "budget", "scenes"),
            map(int, v[0, :6]),
            strict=True,
        )
    )
    if not report["scenes"]:
        return report

    def describe(x: np.ndarray) -> dict:
        last = x[-len(leave) :]
        return {
            "value": float(x[0]),
            "ci": surface_scores.bounds(x[1 : 1 + len(draws)]),
            "omit_week": [float(last.min()), float(last.max())]
            if np.isfinite(last).all()
            else None,
        }

    hits = v[:, 6::2]
    auc = np.divide(v[:, 7::2], count, out=np.full_like(hits, np.nan), where=count > 0)
    report["auc"] = describe(auc[:, 2])
    for i, k in enumerate(NAMES if reverse else NAMES[:-1]):
        if k == "upstream":
            continue
        report[k] = {
            "delta_auc": describe(auc[:, 2] - auc[:, i]),
            "delta_hits": describe(hits[:, 2] - hits[:, i]),
        }
    return report


def run(root: Path, group: str, pin: str) -> None:
    if group not in ("fit", "extra"):
        raise ValueError("Historical launches only")
    cv2.setNumThreads(1)
    ref = compare.Reference(root, group)
    folder = root / "unified" / "forcing" / group / "diagnostics"
    card = archive.read(folder / "supply.json", pin)
    if (
        card["group"] != group
        or card["code"] != digest(Path(score.__file__))
        or card["forecast"] != timing_paths.CENTER[group]
        or card["sources"][supply.__name__] != digest(Path(supply.__file__))
    ):
        raise ValueError("Wrong reference")
    files = archive.complete(
        root, ref.info, satellite.PLANS[group], "physics", card["archive"]
    )
    rows, _ = timing_skill.read(root, group)
    data = {}
    subset = list(range(6)) + [6 + 2 * i + j for i in LOC for j in range(2)]
    for i, (t, h, y, b, c) in enumerate(rows, 1):
        path, _, method = archive.check(
            root, ref.info, satellite.PLANS[group], t, "physics", files[str(t)]
        )
        values = collect(ref, path, method, t, h, y, b, c)
        original = np.array(card["by_issue"][str(t)])[..., subset]
        if not np.array_equal(original, values[..., 0, :]):
            raise ValueError("Did not reproduce original scores")
        data[str(t)] = values
        if i == 1 or i % 4 == 0:
            LOG.info("Replicated %s/%s", i, len(files))
    if set(data) != set(files):
        raise ValueError("Missing forecasts")
    out = {
        "code": digest(Path(__file__)),
        "reference": pin,
        "by_issue": {k: v.tolist() for k, v in data.items()},
        "order": SAMPLES,
    }
    t = np.asarray(list(map(int, data)))
    values = np.stack(list(data.values()))
    for i, k in enumerate(score.BANDS):
        out[k] = {}
        for lag in (1, 2):
            out[k][str(lag)] = {
                nm: {
                    key: summary(values[:, i, lag - 1, j, m], t, m < 2)
                    for m, key in enumerate(SAMPLES)
                }
                for j, nm in enumerate(score.KINDS)
            }
    LOG.info("Coverage check %s", freeze(folder / "supply-area.json", out))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("group", choices=("extra", "fit"))
    p.add_argument("reference")
    args = p.parse_args()
    run(args.root, args.group, args.reference)
