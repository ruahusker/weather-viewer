"""Paired verification with complete radar windows grouped by weather week."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from scripts.fart_moisture import following_issue as issue
from scripts.fart_moisture import following_verify as verify
from scripts.fart_moisture import (
    late_decision,
    metrics,
    placement,
    sequence_common,
    sequence_run,
)
from scripts.fart_moisture.forecasts import sha
from scripts.fart_moisture.surface_scores import records

LOG = logging.getLogger(__name__)
DRAWS = 8000
REFERENCES = (verify.REFERENCE, verify.PREVIOUS)
COMPARE = REFERENCES
C = verify.CANDIDATE


def number(v: float) -> float | None:
    return round(float(v), 9) if np.isfinite(v) else None


def interval(x: np.ndarray) -> list:
    """First value is the full-sample contrast. Bounds are 95% paired."""
    if x.shape != (DRAWS + 1,):
        raise ValueError("Unexpected bootstrap length")
    a = x[1:][np.isfinite(x[1:])]
    if len(a) < 0.95 * DRAWS:
        return [number(x[0]), None, None]
    return [number(x[0]), *(number(q) for q in np.quantile(a, [0.025, 0.975]))]


class Weather:
    def __init__(self, times: np.ndarray):
        self.group, self.draw = records(times, draws=DRAWS)

    def pool(self, values: np.ndarray) -> np.ndarray:
        if len(self.group) != len(values):
            raise ValueError("Mismatched weather hours")
        base = np.zeros((self.draw.shape[1], *values.shape[1:]), "d")
        np.add.at(base, self.group, values)
        full = base.sum(0, keepdims=True)
        samples = self.draw @ base.reshape(len(base), -1)
        return np.concatenate((full, samples.reshape(DRAWS, *values.shape[1:])))


def points(y: np.ndarray) -> dict:
    total = y.sum(axis=0)
    values = metrics.scores(total)
    return {
        method: {
            str(int(lev)): {
                name: number(t)
                for name, t in zip(metrics.SCORES, values[j, k], strict=True)
            }
            | {
                name: int(t)
                for name, t in zip(metrics.TOTALS[:4], total[j, k, :4], strict=True)
            }
            for k, lev in enumerate(metrics.LEVELS)
        }
        for j, method in enumerate(issue.NAMES)
    }


def differences(w: Weather, results: np.ndarray) -> dict:
    y = metrics.scores(w.pool(results))
    return {
        issue.NAMES[m]: {
            label: interval(y[:, C, j] - y[:, m, j])
            for j, label in enumerate(metrics.SCORES)
        }
        for m in COMPARE
    }


def equal_area(w: Weather, values: np.ndarray) -> dict:
    a = w.pool(values)
    score = placement.compute(a)
    out = {}
    for k in COMPARE:
        d = a[:, k]
        f = score[:, k]
        p = metrics.ratio(d[:, 1], d[:, 0])
        q = metrics.ratio(d[:, 2], d[:, 0])
        out[issue.NAMES[k]] = {
            "cases": int((values[:, k, 0] > 0).sum()),
            "cells": int(d[0, 0]),
            "candidate_fss": number(f[0, 0]),
            "comparison_fss": number(f[0, 1]),
            "fss_difference": interval(f[:, 0] - f[:, 1]),
            "hit_fraction_difference": interval(p - q),
        }
    return out


def probability(w: Weather, values: np.ndarray) -> dict:
    a = w.pool(values.sum(2))
    p = metrics.ratio(a[..., 3], a[..., 0])
    out = {}
    for j, k in enumerate(issue.PROB):
        out[k] = {
            "brier": number(p[0, j]),
            "vs_soundings": interval(p[:, j] - p[:, 0]),
            "calibration": np.round(values[:, j].sum(0), 6).tolist(),
        }
    return out


def group(x: dict, mask: np.ndarray, full: bool) -> dict:
    key = x["valid"][mask] - x["offset"][mask]
    w = Weather(key)
    data = x["scores"][mask]
    out = {
        "forecasts": len(key),
        "sites": len(np.unique(x["name"][mask])),
        "windows": len(np.unique(key)),
        "weeks": w.draw.shape[1],
        "thresholds": points(data),
        "difference20": differences(w, data[:, :, 1]),
        "placement20": equal_area(w, x["placed"][mask, :, 0]),
        "brier": probability(w, x["brier"][mask]),
    }
    if full:
        for k in (0, 2, 3):
            out["difference" + str(int(metrics.LEVELS[k]))] = differences(
                w, data[:, :, k]
            )
        out["placement35"] = equal_area(w, x["placed"][mask, :, 1])
        measured = x["size"][mask, 0]
        any_wet = data[:, 0, 1, 1] > 0
        out["by_extent"] = {}
        for name, sel in (
            ("dry", ~any_wet),
            ("small", any_wet & (measured < 112)),
            ("organized", measured >= 112),
        ):
            out["by_extent"][name] = {
                "forecasts": int(sel.sum()),
                "scores20": {n: v["20"] for n, v in points(data[sel]).items()},
            }
    return out


def movement(x: dict, mask: np.ndarray) -> dict:
    times = x["pair_valid"][mask] - x["pair_offset"][mask]
    w = Weather(times)
    perf = metrics.scores(w.pool(x["pair_dynamic"][mask]))
    frozen = metrics.scores(w.pool(x["pair_static"][mask]))
    change = w.pool(x["pair_transition"][mask])
    change_csi = metrics.ratio(
        change[..., 2], change[..., 0] + change[..., 1] - change[..., 2]
    )
    measured = w.pool(x["pair_reference"][mask])
    share = metrics.ratio(w.pool(x["pair_carry"][mask]), w.pool(x["pair_wet"][mask]))
    out = {
        "pairs": len(times),
        "weeks": w.draw.shape[1],
        "observed_retention": number(metrics.ratio(measured[:, 1], measured[:, 0])[0]),
        "methods": {},
        "common": {},
    }
    for j, m in enumerate(issue.NAMES):
        out["methods"][m] = {
            "gain_over_fixed": interval(perf[:, j, 0] - frozen[:, j, 0]),
            "predicted_retention": number(share[0, j]),
            "onset_csi": number(change_csi[0, j, 0]),
            "exit_csi": number(change_csi[0, j, 1]),
            "onset_csi_delta": interval(change_csi[:, C, 0] - change_csi[:, j, 0]),
            "exit_csi_delta": interval(change_csi[:, C, 1] - change_csi[:, j, 1]),
        }
    matched = w.pool(x["pair_matched"][mask])
    for k, level in enumerate((5, 20, 35)):
        out["common"][str(level)] = {}
        for j, m in enumerate(REFERENCES):
            counts = matched[:, k, j]
            ref = metrics.ratio(counts[..., 1], counts[..., 0])
            test = metrics.ratio(counts[..., 2], counts[..., 0])
            delta = test - ref
            stats = {
                name: {
                    "cells": int(counts[0, i, 0]),
                    "reference": number(ref[0, i]),
                    "candidate": number(test[0, i]),
                    "difference": interval(delta[:, i]),
                }
                for i, name in enumerate(sequence_common.LABELS)
            }
            stats["change_in_retained_minus_stale"] = interval(
                delta[:, 1] - delta[:, 0]
            )
            stats["change_in_onset_minus_false_start"] = interval(
                delta[:, 2] - delta[:, 3]
            )
            out["common"][str(level)][issue.NAMES[m]] = stats
    return out


def validate(x: dict, info: dict, record: dict) -> None:
    n = record["scheduled"]["available_scans"] * len(record["base_hours"])
    if (
        tuple(info["methods"]) != issue.NAMES
        or tuple(info["totals"]) != metrics.TOTALS
        or info["code"] != sha(Path(verify.__file__))
        or len(x["scores"]) != n
    ):
        raise ValueError("Incorrect scoring inputs")
    for tag in ("", "pair_"):
        t = x[tag + "valid"]
        s = x[tag + "name"]
        h = x[tag + "lead"]
        k = x[tag + "offset"]
        if (
            not np.isin(h - k, record["base_hours"]).all()
            or not np.isin(k, [0, 1, 2]).all()
        ):
            raise ValueError("Invalid lead window")
        span = x["pair_span"] if tag else np.zeros_like(t)
        keys = set(zip(s, t, h, span, strict=True))
        if len(keys) != len(t):
            raise ValueError("Repeated forecast")
        if not tag:
            frame = keys
        else:
            expected = {
                (a, b, c, v)
                for a, b, c, _ in frame
                for v in (1, 2)
                if (a, b - v, c - v, 0) in frame
            }
            if keys != expected:
                raise ValueError("Incomplete paired verification")


def decision_group(x: dict, mask: np.ndarray, paired: np.ndarray) -> dict:
    """Use the same order and measures as the development card.

    Placement from following_verify is challenger first. Switch its
    two columns back to control first before evaluating the difference.
    """
    control = verify.REFERENCE
    pair = [control, C]
    w = Weather(x["valid"][mask] - x["offset"][mask])
    data = x["scores"][mask][:, pair]
    area = x["placed"][mask, control, 0]
    result = {
        "thresholds": {
            str(int(v)): late_decision.measures(w.pool(data[:, :, k]))
            for k, v in enumerate(metrics.LEVELS)
        },
        "equal_area20": {
            **late_decision.paired(placement.compute(w.pool(area))[:, ::-1]),
            "pairs": int((area[:, 0] > 0).sum()),
            "cells_per_method": int(area[:, 0].sum()),
        },
        "sites": len(np.unique(x["name"][mask])),
        "frames": int(mask.sum()),
        "weeks": w.draw.shape[1],
    }
    for span, key in ((1, "movement20"), (2, "two_hour20")):
        sel = paired & (x["pair_span"] == span)
        win = Weather(x["pair_valid"][sel] - x["pair_offset"][sel])
        result[key] = late_decision.rates(
            win.pool(x["pair_transition"][sel][:, pair]),
            win.pool(x["pair_matched"][sel, 1, 0]),
        )
        result[key]["pairs"] = int(sel.sum())
    return result


def scorecard(x: dict, h: np.ndarray, p: np.ndarray, allowance: float) -> dict:
    earlier = decision_group(x, h < 36, p < 36)
    late = decision_group(x, h >= 36, p >= 36)
    decision = late_decision.screen(late, earlier, allowance, independent=True)
    for k, sign in (("stale", 1), ("retained", -1)):
        change = late["two_hour20"][k]["change"]
        label = "two_hour_" + k
        decision["checks"][label] = change is not None and change * sign <= 0.01
        if not decision["checks"][label]:
            decision["failed"].append(label)
            decision["decision"] = "hold"
    return {"summary": decision, "late": late, "earlier": earlier}


def present(root: Path, source: Path, lock: Path, key: str, digest: str) -> dict:
    record = issue.contract(lock, key)
    if (
        record["report_code"] != sha(Path(__file__))
        or record["measurement_code"] != sha(Path(verify.__file__))
        or record["primary"]["draws"] != DRAWS
    ):
        raise ValueError("Report differs from the registration")
    with np.load(source, allow_pickle=False) as z:
        x = {k: z[k] for k in z if k != "info"}
        info = json.loads(str(z["info"]))
    verify.complete(root / "following/issued/complete.json", key, digest)
    if info["lock"] != key or info["issued"] != digest:
        raise ValueError("Different forecasts")
    validate(x, info, record)
    h = x["lead"] - x["offset"]
    p = x["pair_lead"] - x["pair_offset"]
    k = x["pair_span"]
    return {
        "registration": key,
        "forecasts": digest,
        "scores": sha(source),
        "code": sha(Path(__file__)),
        "draws": DRAWS,
        "interval": 0.95,
        "decision_card": scorecard(x, h, p, record["limits"]["false_per_1000"]),
        "valid_time_groups": "seven days from the first opening hour in group",
        "contrast": "candidate minus named comparison",
        "choice": record["candidate"],
        "early": group(x, h < 36, False),
        "late": group(x, h >= 36, True),
        "by_lead": {str(b): group(x, h == b, False) for b in record["base_hours"]},
        "movement": {
            f"{name}_{span}h": movement(x, mask & (k == span))
            for name, mask in (("early", p < 36), ("late", p >= 36))
            for span in (1, 2)
        },
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("key")
    p.add_argument("issued")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    report = present(a.root, a.source, a.lock, a.key, a.issued)
    sequence_run.write(a.out, report)
    LOG.info("Saved report %s", sha(a.out))
