"""Additional diagnostic scores on the locked three-hour echo sequences.

All output is descriptive except the two tests from sequence_verify.confirm.
Compute comparative uncertainty over paired week totals, with a full window
kept in its opening week. Support and units are explicit in each section.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from pipeline.plains import extended_grid as grid
from scripts.fart_moisture import metrics as m
from scripts.fart_moisture import sequence_run as run
from scripts.fart_moisture.sequence_verify import KEYS, confirm
from scripts.fart_moisture.surface_scores import records

LOG = logging.getLogger(__name__)
SEAL = "54619a265a829187b5b01801e56b3762428de13ffe8b2efe1b5a4ac81c174117"
ISSUED = "6702b556a86cef96c12ec89355a808f3370a53accf9349bb72e6486440fe03c9"


def rounded(x: float) -> float | None:
    return round(float(x), 9) if np.isfinite(x) else None


def resample(x: np.ndarray, time: np.ndarray) -> np.ndarray:
    if len(x) != len(time) or not len(x):
        raise ValueError("Missing cases")
    group, draw = records(time, draws=4000)
    a = np.zeros((draw.shape[1], *x.shape[1:]), float)
    np.add.at(a, group, x)
    return np.vstack(
        [
            a.sum(0, keepdims=True),
            (draw @ a.reshape(len(a), -1)).reshape((len(draw), *x.shape[1:])),
        ]
    )


def score(x: np.ndarray) -> list:
    v = x[1:][np.isfinite(x[1:])]
    return [
        rounded(x[0]),
        *(
            [rounded(k) for k in np.quantile(v, [0.025, 0.975])]
            if len(v) > 3800
            else [None, None]
        ),
    ]


def changes(data: dict, group: np.ndarray, anchor: np.ndarray) -> dict:
    sel = group[data["row"]]
    time = anchor[data["row"][sel]]
    shift = resample(data["motion"][sel], time)
    keep = resample(data["retain"][sel], time)
    static = resample(data["static"][sel, :, :, 1], time)
    persistence = resample(data["persistence"][sel, 1], time)
    valid, remained, claimed, hits, left, stale, last, survived = np.moveaxis(
        keep, -1, 0
    )
    area = m.ratio(claimed, remained)
    persists = m.ratio(hits, claimed + remained - hits)
    linger = m.ratio(stale, left)
    early = m.ratio(last - survived, last)
    current, prior = np.moveaxis(m.scores(static)[..., 0], 2, 0)
    motion = m.ratio(shift[..., 3], shift[..., 4])
    d = {
        "pairs": int(sel.sum()),
        "cells": int(valid[0, 0]),
        "radar_persistence_fss33": rounded(m.scores(persistence)[0, 0]),
        "methods": {},
    }
    for i, k in enumerate(KEYS):
        out = {
            "retained_area_ratio": rounded(area[0, i]),
            "retained_csi": rounded(persists[0, i]),
            "stale_of_hits_after_clearing": rounded(linger[0, i]),
            "lost_of_hits_still_observed": rounded(early[0, i]),
            "hit_then_cleared": int(left[0, i]),
            "hit_then_retained": int(last[0, i]),
            "change_against_static_fss33": score(current[:, i] - prior[:, i]),
            "extra_stale_vs_r27e": score(linger[:, i] - linger[:, 0]),
            "extra_early_loss_vs_r27e": score(early[:, i] - early[:, 0]),
        }
        for j, event in enumerate(("onset", "departure")):
            y, p, h = shift[0, i, j, :3]
            out[event] = {
                "csi": rounded(h / (p + y - h)) if p + y > h else None,
                "forecast_area_ratio": rounded(p / y) if y > 0 else None,
                "fss33": rounded(motion[0, i, j]),
                "delta_fss33": score(motion[:, i, j] - motion[:, 0, j]),
            }
        d["methods"][k] = out
    return d


def placement(data: dict, subset: np.ndarray, anchor: np.ndarray) -> dict:
    x = data["placed"][subset]
    v = resample(x, anchor[subset])
    den = v[..., 0]
    fss = m.ratio(v[..., 3:5], v[..., 5:7])
    hits = m.ratio(v[..., 1:3], den[..., None])
    d = {}
    for i, control in enumerate(data["against"].tolist()):
        d[control] = {}
        for j, level in enumerate(("20", "35")):
            d[control][level] = {
                "common": int(den[0, i, j]),
                "cases": int((x[:, i, j, 0] > 0).sum()),
                "delta_fss33": score(fss[:, i, j, 1] - fss[:, i, j, 0]),
                "delta_precision": score(hits[:, i, j, 1] - hits[:, i, j, 0]),
            }
    return d


def probability(data: dict, subset: np.ndarray, anchor: np.ndarray) -> dict:
    v = resample(data["prob"][subset], anchor[subset])
    byhead = m.ratio(v[..., 1:], v[..., 0:1])
    q = m.ratio(v[..., 3], v[..., 0])
    d = {}
    for k, label in enumerate(run.PREDICTORS):
        head = {}
        for j, name in enumerate(("Area", "Any", "Interpolated")):
            for h, level in enumerate(("5", "20", "35", "45")):
                ix = j * 4 + h
                head[name + level] = {
                    "n": int(v[0, k, ix, 0]),
                    "observed": rounded(byhead[0, k, ix, 0]),
                    "predicted": rounded(byhead[0, k, ix, 1]),
                    "brier": rounded(q[0, k, ix]),
                    "vs_profiles": score(q[:, k, ix] - q[:, 0, ix]),
                }
        d[label] = head
    radius = data["near"][subset].sum(0)
    d["public_event"] = {
        key: {
            "cells": int(line[0]),
            "observed": rounded(line[1] / line[0]),
            "mean": rounded(line[2] / line[0]),
            "brier": rounded(line[3] / line[0]),
        }
        for key, line in zip(("20", "35"), radius, strict=True)
    }
    reliability = data["calibration"][subset].sum(0)
    d["reliability"] = {
        "edges": m.BIN_EDGES.tolist(),
        "channels": ["cells", "sum_p", "events"],
        "20": {k: reliability[i, 1].tolist() for i, k in enumerate(run.PREDICTORS)},
    }
    return d


def groups(a: dict) -> dict:
    y, x = a["at"].T
    lon, lat = grid.transform().transform(
        grid.LEFT + (x + 0.5) * grid.SPACING,
        grid.TOP - (y + 0.5) * grid.SPACING,
        direction="INVERSE",
    )
    month = (
        a["valid"].astype("datetime64[h]").astype("datetime64[M]").astype(int) % 12 + 1
    )
    wet = a["largest"] >= 1
    # Sizes of 8-connected measured components. Held constant across methods.
    chosen = {
        "F13-15": a["leads"] < 20,
        "F24-26": (a["leads"] >= 20) & (a["leads"] < 36),
        "F36-38": (a["leads"] >= 36) & (a["leads"] < 48),
        "F48-50": (a["leads"] >= 48) & (a["leads"] < 58),
        "F58-60": a["leads"] >= 58,
        "winter": np.isin(month, [12, 1, 2]),
        "spring": np.isin(month, [3, 4, 5]),
        "summer": np.isin(month, [6, 7, 8]),
        "fall": np.isin(month, [9, 10, 11]),
        "west": lon < -105,
        "central": (lon >= -105) & (lon < -90),
        "northeast": (lon >= -90) & (lat >= 37),
        "southeast": (lon >= -90) & (lat < 37),
        "dry": ~wet,
        "small": wet & (a["largest"] < 100),
        "large": a["largest"] >= 100,
    }
    for name in (
        "winter",
        "spring",
        "summer",
        "fall",
        "west",
        "central",
        "northeast",
        "southeast",
        "dry",
        "small",
        "large",
    ):
        chosen[name] &= a["leads"] >= 36
    out = {}
    for k, s in chosen.items():
        total = a["scores"][s, :, 1, :].sum(0)
        count = int(s.sum())
        result = {"cases": count, "valid": len(set(a["valid"][s].tolist()))}
        for key in (
            "r27e",
            "soundings",
            "P170",
            "candidate",
            "profile",
            "field",
            "point",
        ):
            i = run.METHODS.index(key)
            t = total[i]
            result[key] = {
                "n": int(t[0]),
                "wet": int(t[1]),
                "forecast": int(t[2]),
                "hits": int(t[3]),
                **m.values(m.scores(t)),
            }
        out[k] = result
    return out


def evaluate(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    if (
        str(a["lock"]) != SEAL
        or str(a["receipt"]) != ISSUED
        or tuple(a["focus"]) != KEYS
        or tuple(a["predictors"]) != run.PREDICTORS
        or not np.array_equal(a["issues"] + a["leads"], a["valid"])
        or len(a["row"]) != 7005
    ):
        raise ValueError("Unrecognized matched forecasts")
    d = {"primary": confirm(path), "groups": groups(a)}
    anchor = a["valid"] - a["offset"]
    for name, ix in [("late", a["leads"] >= 36), ("short", a["leads"] < 36)]:
        values = a["scores"][ix]
        sample = resample(values, anchor[ix])
        stats = m.scores(sample)
        tables = {}
        for i, key in enumerate(run.METHODS):
            levels = {}
            for j, h in enumerate(m.LEVELS):
                q = stats[:, i, j]
                levels[str(int(h))] = {
                    **m.values(q[0]),
                    "vs_r27e": {
                        k: score(q[:, l] - stats[:, 0, j, l])
                        for l, k in enumerate(m.SCORES[:6])
                    },
                    "hits": int(sample[0, i, j, 3]),
                    "observed": int(sample[0, i, j, 1]),
                    "forecast": int(sample[0, i, j, 2]),
                    "cells": int(sample[0, i, j, 0]),
                }
            tables[key] = levels
        c = run.METHODS.index("candidate")
        d[name] = {
            "cases": int(ix.sum()),
            "methods": tables,
            "versus": {
                k: score(stats[:, c, 1, 0] - stats[:, j, 1, 0])
                for j, k in enumerate(run.METHODS)
                if j != c
            },
            "placement": placement(a, ix, anchor),
            "changes": changes(a, ix, anchor),
            "probabilities": probability(a, ix, anchor),
        }
    return d


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("report", type=Path)
    opt = p.parse_args()
    report = evaluate(opt.scores)
    run.write(opt.report, report)
    LOG.info("Primary %s", report["primary"])
