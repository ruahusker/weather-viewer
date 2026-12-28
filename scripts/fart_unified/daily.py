"""Evaluate sealed 2025 daily maps separately from matched launch triplets.

Keep all forecasts of a given radar measurement together when resampling.
Apply a second descriptive screen with a three-day gap around every valid
time of the established 24 starts. Daily forecasts cannot measure trails.
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import metrics, placement
from scripts.fart_storm import archive, cases
from scripts.fart_unified import arrays, choices, satellite

LOG = logging.getLogger(__name__)
GENERIC = "a7c10b8553f5573c55adb3d72c03fe7ac644a22339f7572ad2599b47f7bd714f"
GAP = 72
DRAWS = 8000


def distant(valid: np.ndarray, issues: np.ndarray) -> np.ndarray:
    if valid.ndim != 1 or issues.ndim != 1 or len(issues) == 0:
        raise ValueError("Calendar required")
    lag = valid[:, None] - issues[None]
    return ((lag < 13 - GAP) | (lag > 60 + GAP)).all(1)


def labels(home: Path, rec: dict, x: choices.Pair) -> np.ndarray:
    (s, h), y = arrays.read_file(home, rec, x.t, "y")
    keep = arrays.same_year(x.t, h) & (h >= 13)
    if not np.array_equal(s[keep], x.s) or not np.array_equal(h[keep], x.h):
        raise ValueError("Unpaired radar")
    measured = y[keep]
    if measured.shape != x.b.shape or not np.isfinite(measured).any((1, 2)).all():
        raise ValueError("No radar")
    return np.where(x.mask, measured, np.nan)


def measure(y: np.ndarray, maps: np.ndarray) -> tuple:
    pair = metrics.Match(y, maps[0])
    scores = np.stack([pair.score(m) for m in maps])
    same = placement.matched(pair, maps)[:, 0]
    if not np.all(scores[:, 2:] == scores[0, 2:]):
        raise ValueError("Protected echoes changed")
    wet = maps >= 20
    changes = np.stack([wet[1:] & ~wet[0], ~wet[1:] & wet[0]], 1)
    edits = np.stack(
        [(changes & pair.valid).sum((2, 3)), (changes & (y >= 20)).sum((2, 3))], -1
    )
    return scores, same, edits


def summary(
    issued: np.ndarray,
    matched: np.ndarray,
    edits: np.ndarray,
    time: np.ndarray,
    site: np.ndarray,
    names: list[str],
) -> dict:
    ids, ix = np.unique((time - time.min()) // 168, return_inverse=True)
    draws = np.random.default_rng(159011).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=DRAWS
    )

    def samples(rows: np.ndarray) -> np.ndarray:
        z = np.zeros((len(ids), *rows.shape[1:]), float)
        np.add.at(z, ix, rows)
        m = (draws @ z.reshape(len(ids), -1)).reshape(DRAWS, *rows.shape[1:])
        return np.concatenate([z.sum(0, keepdims=True), m])

    d = samples(issued[:, :, 1])
    a = samples(matched)
    counts = issued.sum(0)
    values = metrics.scores(counts)

    def changes(z: np.ndarray) -> dict:
        ok = np.isfinite(z[1:])
        pct = np.percentile(z[1:][ok], [2.5, 97.5])
        return {"change": float(z[0]), "interval": pct.tolist(), "draws": int(ok.sum())}

    scores = metrics.scores(d)
    false = 1000 * metrics.ratio(d[..., 2] - d[..., 3], d[..., 0] - d[..., 1])
    units = placement.compute(a)
    models = {}
    for i, key in enumerate(["base", "fixed", *names]):
        row = {
            "counts": counts[i, 1, :4].tolist(),
            "weak": float(values[i, 0, 0]),
            "fss": float(values[i, 1, 0]),
            "fss99": float(values[i, 1, 1]),
            "csi": float(values[i, 1, 2]),
            "far": float(values[i, 1, 4]),
            "detection": float(values[i, 1, 3]),
            "false": float(false[0, i]),
        }
        if i:
            row["changes"] = {
                k: changes(scores[:, i, j] - scores[:, 0, j])
                for j, k in enumerate(metrics.SCORES[:5])
            }
            row["changes"]["false"] = changes(false[:, i] - false[:, 0])
            row["changes"]["placement"] = changes(
                units[:, i - 1, 1] - units[:, i - 1, 0]
            )
            row["changes"]["weak"] = float(values[i, 0, 0] - values[0, 0, 0])
            row["edits"] = edits[:, i - 1].sum(0).tolist()
            row["equal_area"] = units[0, i - 1].tolist()
        models[key] = row
    return {
        "cases": len(time),
        "weeks": len(ids),
        "volumes": len(set(zip(time, site, strict=True))),
        "models": models,
    }


def run(root: Path, tag: str, pin: str) -> None:
    cv2.setNumThreads(1)
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,40}", tag):
        raise ValueError("Bad run name")
    home = root / "unified" / "development"
    folder = home / tag
    parent = choices.Daily(root, "development", GENERIC)
    rec = archive.read(folder / "receipt.json", pin)
    meta = archive.read(folder / "method.json", rec["method"])
    if (
        meta["parent"] != GENERIC
        or meta["group"] != "development"
        or set(parent.issues) != set(map(int, rec["files"]))
    ):
        raise ValueError("Wrong reference")
    names = meta["arms"]
    if not names or len(set(names)) != len(names) or set(names) & {"base", "fixed"}:
        raise ValueError("Invalid arms")
    ref = arrays.OUTCOMES["development"]
    truth = arrays.receipt(root, "development", "outcomes", ref)
    previous = cases.load(root, "fit", satellite.PLANS["fit"])
    prior = np.asarray(cases.launches(previous))
    seal = freeze(
        folder / "lock.json",
        {
            "maps": pin,
            "reference": GENERIC,
            "truth": ref,
            "code": digest(Path(__file__)),
            "calendar": satellite.PLANS["fit"],
            "gap": GAP,
            "draws": DRAWS,
            "metrics": digest(Path(metrics.__file__)),
            "placement": digest(Path(placement.__file__)),
        },
    )
    records = []
    for j, t in enumerate(parent.issues, 1):
        x = parent.get(t)
        path = folder / f"{t}.npz"
        if digest(path) != rec["files"][str(t)]:
            raise ValueError("Changed maps")
        with np.load(path, allow_pickle=False) as z:
            if not (
                str(z["method"]) == rec["method"]
                and int(z["issue"]) == t
                and np.array_equal(x.s, z["site"])
                and np.array_equal(x.h, z["lead"])
            ):
                raise ValueError("Calendar mismatch")
            fields = [z[k] for k in names]
            for m in fields:
                x.validate(m)
        maps = np.stack([x.b, x.m, *fields], 1)
        obs = labels(home / "outcomes", truth, x)
        for i, (site, h) in enumerate(zip(x.s, x.h, strict=True)):
            records.append((site, t, h, *measure(obs[i], maps[i])))
        if j % 100 == 0:
            LOG.info("%s measured %d", tag, j)
    cols = list(map(np.stack, zip(*records, strict=True)))
    site, t, h, q, placed, edits = cols
    far = distant(t + h, prior)
    if len(h) != parent.rec["counts"][0] or len(prior) != 24:
        raise ValueError("Incomplete evaluation")
    results = {}
    for low, high in [(13, 35), (36, 60), (36, 47), (48, 60)]:
        for key, ok in [("all", h > 0), ("separate", far)]:
            ix = ok & (h >= low) & (h <= high)
            results[f"{key}-{low}-{high}"] = summary(
                q[ix], placed[ix], edits[ix], (t + h)[ix], site[ix], names
            )
    tmp = folder / "daily.part"
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            site=site,
            issue=t,
            lead=h,
            far=far,
            totals=q,
            matched=placed,
            edits=edits,
        )
    file = folder / "daily.npz"
    tmp.replace(file)
    LOG.info(
        "Daily report %s",
        freeze(
            folder / "daily.json",
            {"lock": seal, "scores": digest(file), "blocks": results},
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tag")
    p.add_argument("pin")
    a = p.parse_args()
    run(a.root, a.tag, a.pin)
