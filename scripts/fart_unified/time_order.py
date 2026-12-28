"""Explain neighborhood skill without altering the forecasts or the trial.

A deterministic within-scene permutation baseline partitions the exact FSS
numerator into mean agreement and spatial covariance. For time ordering, swap
endpoint forecasts on the common measured area. This preserves the pooled
denominator exactly. Both diagnostics compare r29a and a single fixed map.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_moisture import late_decision as stats
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive, cases, score
from scripts.fart_unified import (
    daily,
    daily_rescore,
    dry_diagnosis,
    polar_daily,
    polar_rescore,
    satellite,
    scene_audit,
    storm_objects,
    timing_paths,
    window_maps,
)

LOG = logging.getLogger(__name__)
TESTS = ("original", "rho90")
SPATIAL = ("fss33", "fss99", "equal33")
GROUPS = ("extra", "fit", "triplets")


def fractions(y: np.ndarray, x: np.ndarray, valid: np.ndarray, width: int) -> tuple:
    """Order box centers with the same mask and divisor for every map."""
    if (
        y.ndim != 2
        or x.shape != (2, *y.shape)
        or y.shape != valid.shape
        or valid.dtype != bool
        or x.dtype != bool
        or y.dtype != bool
        or width not in (11, 33)
    ):
        raise ValueError("Expected a paired 20 dBZ comparison")
    area = metrics.box(valid, width)
    keep = valid & (area >= 0.9 * width**2)
    total = area[keep, None]
    a = metrics.box(y & valid, width)[keep, None] / total
    b = metrics.box(np.moveaxis(x & valid, 0, -1), width)[keep] / total
    return a, b


def products(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Twice the cross-product, twice its permutation mean, and scale per arm."""
    if not len(a):
        return np.zeros((2, 3), "d")
    independent = 2 * a.mean(dtype="d") * b.sum(axis=0, dtype="d")
    return np.stack(
        [
            2 * np.sum(a * b, axis=0, dtype="d"),
            independent,
            np.sum(a * a + b * b, axis=0, dtype="d"),
        ],
        axis=-1,
    )


def location(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per scene, report both neighborhood sizes and equal-coverage 33 km."""
    good = np.isfinite(y)
    if np.isinf(y).any() or not good.any():
        raise ValueError("Expected a measured frame")
    wet = y >= 20
    same = storm_objects.common(x, good)
    rows = [products(*fractions(wet, x >= 20, good, w)) for w in (11, 33)]
    # placement.matched skips the whole scene when the common area is zero.
    rows.append(
        products(*fractions(wet, same, good, 11)) if same.any() else np.zeros((2, 3))
    )
    return np.stack(rows)


def ordering(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Correct minus reversed order on identical box centers for both times.

    With identical reference support, reversing preserves the pooled sum
    of squares. Twice the dot product of the two changes is the numerator
    advantage, even when the forecast changes area between endpoints.
    """
    if (
        y.ndim != 3
        or len(y) != 2
        or x.shape != (2, 2, *y.shape[1:])
        or np.isinf(y).any()
    ):
        raise ValueError("Expected exactly two times and methods")
    good = np.isfinite(y).all(axis=0)
    if not good.any() or not np.isfinite(x[:, :, good]).all():
        raise ValueError("No comparable time pair")
    rows = []
    for w in (11, 33):
        a, b = [
            tuple(m.astype("d") for m in fractions(v >= 20, u >= 20, good, w))
            for v, u in zip(y, x, strict=True)
        ]
        delta = products(b[0] - a[0], b[1] - a[1])
        delta[:, 2] = products(*a)[:, 2] + products(*b)[:, 2]
        rows.append(delta)
    return np.stack(rows)


def report(times: np.ndarray, values: np.ndarray, keys: tuple) -> dict:
    """Pool sufficient statistics and resample whole paired weeks."""
    if not len(times) or values.shape != (len(times), len(keys), 2, 3):
        raise ValueError("No matched rows")
    blocks = surface_scores.records(times, draws=8000)
    pooled = stats.combine(values, *blocks)
    out = {"count": len(times), "weeks": blocks[1].shape[1]}
    for i, key in enumerate(keys):
        num, mean, scale = np.moveaxis(pooled[:, i], -1, 0)
        out[key] = {}
        for name, z in (("overall", num), ("mean", mean), ("local", num - mean)):
            v = metrics.ratio(z, scale)
            # Individual intervals distinguish each method from a time swap.
            results = stats.paired(v)
            for arm, label in enumerate(("reference", "candidate")):
                results[label + "_interval"] = stats.paired(
                    np.column_stack([np.zeros(len(v)), v[:, arm]])
                )["interval"]
            out[key][name] = results
    return out


def check(card: dict, result: dict) -> None:
    """Independent reconstruction must agree with the signed 20 dBZ scores."""
    frame = result["scene"]
    if (
        card["frames"] != frame["count"]
        or card["weeks"] != frame["weeks"]
        or card["movement20"]["pairs"] != result["one"]["count"]
        or card["two_hour20"]["pairs"] != result["two"]["count"]
    ):
        raise ValueError("Different calendar")
    for k in SPATIAL:
        expected = card["equal_area20"] if k == "equal33" else card["twenty"][k]
        current = frame[k]["overall"]
        for value in ("reference", "candidate", "change", "interval"):
            if not np.allclose(expected[value], current[value], atol=1e-10, rtol=0):
                raise ValueError(f"Changed score for {k} {value}")


def windows(root: Path, g: str) -> Iterator[tuple]:
    if g == "triplets":
        work = window_maps.folder(root, g, dry_diagnosis.CONTROL)
        rec = archive.read(work / "receipt.json", dry_diagnosis.PINS[g])
        prior = archive.read(work / "timing/report.json", polar_daily.ORIGINAL)
        seen = set()
        for t, h, y, b, m in timing_paths.daily_rows(root, rec, work):
            if t in seen:
                raise ValueError("Repeated daily issue")
            seen.add(t)
            f = work / f"{t}.npz"
            if digest(f) != rec["files"][str(t)]:
                raise ValueError("Daily rows changed")
            with np.load(f, allow_pickle=False) as z:
                yield t, z["site"], h, y, b, m
        if set(map(str, seen)) != set(rec["files"]) or set(prior["files"]) != set(
            rec["files"]
        ):
            raise ValueError("Incomplete daily inventory")
    else:
        data = scene_audit.Calendar(root, g)
        for t in data.reader.issues:
            row, _, y, _, _ = data.data(t)
            yield t, row.s, row.h, y, row.b, row.m


def evaluate(root: Path, group: str, signed: str) -> str:
    """Measure already verified development maps only, never independent data."""
    if group not in GROUPS:
        raise ValueError("Development only")
    split = group == "triplets"
    name = dry_diagnosis.CONTROL
    qc = root / "unified/qc"
    path = qc / (f"daily-rescore-{name}" if split else f"rescore-{group}-{name}")
    source = archive.read(path / "report.json", signed)
    policy = archive.read(path / "method.json", source["signature"])
    if split:
        if (
            policy["original"] != polar_daily.ORIGINAL
            or policy["forecast"]["maps"] != dry_diagnosis.PINS[group]
            or policy["source"] != digest(Path(daily_rescore.__file__))
        ):
            raise ValueError("Use the signed daily experiment")
        use = daily_rescore.Measurements(root, policy["inventory"], policy["masks"])
        labels = source["late20"]
        previous = np.asarray(
            cases.launches(cases.load(root, "fit", satellite.PLANS["fit"]))
        )
    else:
        if (
            policy["group"] != group
            or policy["report"] != scene_audit.SCORES[group]
            or policy["maps"] != dry_diagnosis.PINS[group]
            or policy["source"] != digest(Path(polar_rescore.__file__))
        ):
            raise ValueError("Use the signed launch experiment")
        use = polar_rescore.Masks(root, group, policy["radar"])
        labels = {"all": source["late20"]}

    out = qc / f"time-order-{group}"
    out.mkdir(exist_ok=True)
    method = freeze(
        out / "method.json",
        {
            "sample": group,
            "report": signed,
            "method": digest(Path(__file__)),
            "readers": {
                m.__name__: digest(Path(m.__file__))
                for m in (
                    stats,
                    metrics,
                    surface_scores,
                    storm_objects,
                    timing_paths,
                    scene_audit,
                    daily_rescore,
                    polar_rescore,
                )
            },
            "screens": TESTS,
            "first_endpoint": 36,
            "score": score.rules(),
        },
    )
    values = {"scene": [], "one": [], "two": []}
    for idx, (t, site, leads, measured, ref, change) in enumerate(
        windows(root, group), 1
    ):
        if len(site) != len(leads) or len(leads) % 3:
            raise ValueError("Broken window inventory")
        for i in range(0, len(leads), 3):
            sl = slice(i, i + 3)
            s, h = str(site[i]), int(leads[i])
            if h + 2 < 36:
                continue
            if not (
                np.all(site[sl] == s) and np.array_equal(leads[sl], h + np.arange(3))
            ):
                raise ValueError("Interrupted sequence")
            a = measured[sl]
            x = np.stack([ref[sl], change[sl]], axis=1)
            clock = int(t + h + 2) if split else int(t)
            far = bool(split and daily.distant(t + leads[sl], previous).all())
            screens = []
            for j in range(3):
                hour = int(t + h + j)
                if split:
                    ys = use.one(s, hour, a[j])[
                        [daily_rescore.TESTS.index(k) for k in TESTS]
                    ]
                else:
                    events = use.get(s, hour, a[j])[
                        [polar_rescore.TESTS.index(k) for k in TESTS]
                    ]
                    ys = np.where(np.isfinite(a[j]), 20.0 * events, np.nan)
                if (
                    not np.array_equal(np.isfinite(a[j]), np.isfinite(ys[0]))
                    or not np.array_equal(np.isfinite(ys[0]), np.isfinite(ys[1]))
                    or not np.array_equal(ys[0] >= 20, a[j] >= 20)
                    or np.any((ys[1] >= 20) & ~(ys[0] >= 20))
                ):
                    raise ValueError("Changed measurement support")
                screens.append(ys)
                if h + j >= 36 and np.isfinite(a[j]).any():
                    values["scene"].append(
                        (clock, far, np.stack([location(y, x[j]) for y in ys]))
                    )
            for j, k in scoring.SPANS:
                if h + k < 36 or not (np.isfinite(a[j]) & np.isfinite(a[k])).any():
                    continue
                pair = np.stack([screens[j], screens[k]], axis=1)
                v = np.stack([ordering(y, x[[j, k]]) for y in pair])
                values["one" if k - j == 1 else "two"].append((clock, far, v))
        if idx == 1 or idx % 12 == 0:
            LOG.info("%s %d starts, %d frames", group, idx, len(values["scene"]))
    if split:
        use.complete()
    else:
        use.validate()

    comparisons = {}
    for subset in ("all", "separate") if split else ("all",):
        comparisons[subset] = {}
        for j, key in enumerate(TESTS):
            results = {}
            for measure, entries in values.items():
                selected = [
                    (t, v[j]) for t, far, v in entries if far or subset == "all"
                ]
                times, data = zip(*selected, strict=True)
                results[measure] = report(
                    np.asarray(times),
                    np.stack(data),
                    SPATIAL if measure == "scene" else SPATIAL[:2],
                )
            check(labels[subset][key], results)
            comparisons[subset][key] = results
    return freeze(out / "report.json", {"method": method, "tests": comparisons})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    score.setup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("signed")
    LOG.info("Location and order %s", evaluate(**vars(parser.parse_args())))
