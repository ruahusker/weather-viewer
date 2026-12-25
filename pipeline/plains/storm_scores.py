"""Select rendering thresholds on development days and score sealed echo forecasts.

Only observed radar is used as a target. Compare the same pixels at the
same valid time with the unmodified motion field and with stationary scans.
Resample by issue week, never by the number of neighboring radar pixels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import torch

from .companions import EXTRA_FILES
from .coverage import ROOT
from .storm_cases import CASES, CONTEXT, sha
from .storm_dates import schedule
from .storm_features import ECHO_KEYS, STORM_LEADS, VERSION
from .storm_model import (
    LEVELS,
    EchoModel,
    forecast,
    probabilities,
    read_cuts,
    read_models,
)
from .train_storm_growth import destination

LOG = logging.getLogger(__name__)
PARENT = ROOT / "releases" / "fart-conus-v2a"
NGRID = 512
EDGES = np.geomspace(1e-5, 1, NGRID + 1)
QUANTILES = np.array([0.025, 0.975])
SCORE_LEVELS = (5, 20, 35, 45)
GROUPS = {"1-3": (1, 3), "4-6": (4, 6), "7-12": (7, 12), "1-12": (1, 12)}
# Applied to deterministic displays only. Selected on 2025 with issue weeks
# kept together in five folds. The probability scores remain unmodified.
AREA_PENALTY = 0.18
DISPLAY_FACTORS = np.minimum(1.4, 0.6 * np.exp(0.13 * (np.arange(1, 13) - 2)))


def cases(
    test: bool, models: list[EchoModel], meta: dict, limit: int, *, directory: Path = CASES
) -> Iterator[dict]:
    """Use only days in the requested split, with the original frozen case calendar."""
    context = sha(CONTEXT)
    signature = hashlib.sha256()
    count = np.zeros(12, int)
    starts = []
    ends = []
    for day, issue, h in schedule():
        if (day >= 20260101) != test or day < 20250101:
            continue
        path = directory / f"{day}.npz"
        if not path.is_file():
            continue
        with np.load(path) as z:
            if (
                int(z["day"]) != day
                or int(z["lead"]) != h
                or int(z["issue"]) != issue
                or str(z["context"]) != context
                or int(z["version"]) != VERSION
            ):
                raise ValueError("Radar archive changed")
            features = z["features"]
            probability = probabilities(models, features)
            initial = z["initial"].astype("f")
            motion = z["motion"].astype("f")
            truth = z["target"].astype("f")
            valid = np.isfinite(initial) & np.isfinite(truth)
            signature.update(f"{day} {sha(path)}\n".encode())
            count[h - 1] += 1
            starts.append(int(issue))
            ends.append(int(issue + h))
            yield {
                "day": int(day),
                "issue": int(issue),
                "h": int(h),
                "site": str(z["site"]),
                "probability": probability,
                "initial": initial,
                "motion": motion,
                "delta": features[:, -8:-6].copy(),
                "truth": truth,
                "valid": valid,
                "rows": z["rows"],
                "cols": z["cols"],
            }
        if limit and len(starts) >= limit:
            break
    if not starts or not limit and min(count) < 15:
        raise ValueError(f"Insufficient development or evaluation dates {count}")
    meta.update(
        context=context,
        cases=len(starts),
        dates_by_lead=count.tolist(),
        first_issue=min(starts),
        last_valid=max(ends),
        hash=signature.hexdigest(),
    )


def choose(positive: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Trade detection against false alarms and preserve realistic storm area.

    Pool similar forecast hours, using all development days as weak support
    for rare high thresholds. The objective uses CSI with a smooth penalty
    for the logarithm of forecast area divided by observed area.
    """
    hours = np.arange(1, 13)
    scale = np.maximum(1.0, hours * 0.38)
    weights = np.exp(-0.5 * ((hours[:, None] - hours) / scale[:, None]) ** 2) + 0.045

    def accumulate(hist: np.ndarray) -> np.ndarray:
        mixed = np.einsum("ab,bijk->aijk", weights, hist)
        return np.cumsum(mixed[..., ::-1], -1)[..., ::-1]

    hit = accumulate(positive)
    predicted = accumulate(total)
    observed = hit[..., :1]
    csi = hit / np.maximum(1, predicted + observed - hit)
    bias = np.log((predicted + 1) / (observed + 1))
    quality = csi - AREA_PENALTY * bias**2
    idx = quality.argmax(-1)
    cuts = np.where(observed[..., 0] >= 1, EDGES[idx], 0.98)
    # Retain early returns with measured motion support. As the location
    # becomes uncertain, require more evidence to color a specific cell.
    raw = cuts.clip(1e-5, 0.995).astype("f")
    return (raw * DISPLAY_FACTORS[:, None, None]).clip(1e-5, 0.995).astype("f")


def calibration(folder: Path, limit: int = 0) -> None:
    models = read_models(folder, smoke=bool(limit))
    shape = (12, len(ECHO_KEYS), len(LEVELS), NGRID)
    positive = np.zeros(shape)
    total = np.zeros(shape)
    dev = {}
    for r in cases(False, models, dev, limit):
        for j in range(len(ECHO_KEYS)):
            valid = r["valid"][:, j]
            for k, level in enumerate(LEVELS):
                keys = (r["h"] - 1, j, k)
                bins = np.searchsorted(
                    EDGES[1:-1], r["probability"][valid, j, k], side="right"
                )
                event = r["truth"][valid, j] >= level
                total[keys] += np.bincount(bins, minlength=NGRID)
                positive[keys] += np.bincount(bins[event], minlength=NGRID)
    if not limit:
        for j in (1, 2):
            net = torch.load(
                folder / f"network-{j}.pt", weights_only=True, map_location="cpu"
            )
            if (
                net["dev"]["hash"] != dev["hash"]
                or net["dev"]["context"] != dev["context"]
            ):
                raise ValueError(
                    "Weights and threshold selection used different development cases"
                )
    cuts = choose(positive, total)
    np.save(folder / "cutoffs.npy", cuts)
    dev["files"] = {name: sha(folder / name) for name in EXTRA_FILES["storm"]}
    dev["parent"] = sha(PARENT / "manifest.json")
    dev["display_factors"] = DISPLAY_FACTORS.tolist()
    dev["area_penalty"] = AREA_PENALTY
    (folder / "selection.json").write_text(json.dumps(dev, indent=2, allow_nan=False))
    LOG.info(
        "Selected radar thresholds on %d dates. Composite 20, 35 dBZ by lead %s",
        dev["cases"],
        cuts[:, 0, [3, 6]].round(4),
    )


def paired(case: dict, issued: np.ndarray, k: int, level: int) -> np.ndarray:
    """Sufficient statistics for one site, issue, head and event threshold."""
    initial = case["initial"][:, k]
    motion = case["motion"][:, k]
    end = case["truth"][:, k]
    pred = issued[:, k]
    good = case["valid"][:, k]
    valid = good & np.isfinite(motion)
    if not np.isfinite(pred[good]).all():
        raise ValueError("Lost measured support at forecast time")
    probability = case["probability"][:, k, level // 5 - 1]
    event = end >= level
    formed = valid & (initial < 5) & (motion < 5)
    waning = valid & (initial >= level) & (motion >= level)
    candidate = pred >= level
    y = case["rows"].astype(int)
    x = case["cols"].astype(int)
    y -= y.min()
    x -= x.min()
    image = np.zeros((y.max() + 1, x.max() + 1), "f")

    def fraction(mask: np.ndarray) -> np.ndarray:
        image[y, x] = mask
        return cv2.blur(image, (11, 11), borderType=cv2.BORDER_CONSTANT)[y, x]

    area = fraction(valid)
    boxes = (area >= 0.90) & valid
    actual = fraction(valid & event)[boxes] / area[boxes]

    def count(mask: np.ndarray) -> int:
        return int(np.count_nonzero(mask))

    def binary(field: np.ndarray) -> list[float]:
        pos = valid & (field >= level)
        neighborhood = fraction(pos)[boxes] / area[boxes]
        return [
            count(pos & event),
            count(pos & ~event),
            count(valid & event & ~pos),
            float(2 * np.dot(neighborhood, actual)),
            float(np.dot(neighborhood, neighborhood) + np.dot(actual, actual)),
        ]

    return np.array(
        [
            count(good),
            count(good & event),
            count(valid),
            count(valid & event),
            *binary(pred),
            *binary(motion),
            *binary(initial),
            np.sum((probability[valid] - event[valid]) ** 2, dtype=float),
            count(formed),
            count(formed & event),
            count(formed & candidate),
            count(formed & candidate & event),
            count(waning),
            count(waning & ~event),
            count(waning & ~candidate),
            count(waning & ~candidate & ~event),
            count(good & event & candidate),
            count(good & ~event & candidate),
            count(good & event & ~candidate),
            count(boxes),
        ],
        float,
    )


def ratio(a: float, b: float) -> float | None:
    return float(a / b) if b > 0 else None


def summarize(values: np.ndarray, weeks: np.ndarray, *, resample: bool = False) -> dict:
    totals = values.sum(0)

    def scores(k: int) -> dict:
        hit, false, miss, num, den = totals[k : k + 5]
        return {
            "hits": int(hit),
            "false": int(false),
            "misses": int(miss),
            "csi": ratio(hit, hit + miss + false),
            "detection": ratio(hit, hit + miss),
            "bias": ratio(hit + false, hit + miss),
            "false_alarm": ratio(false, hit + false),
            "fss_33km": ratio(num, den),
        }

    def transition(k: int) -> dict:
        eligible, observed, forecasted, hit = totals[k : k + 4]
        return {
            "eligible": int(eligible),
            "observed": int(observed),
            "issued": int(forecasted),
            "correct": int(hit),
            "incorrect": int(forecasted - hit),
            "recall": ratio(hit, observed),
            "precision": ratio(hit, forecasted),
        }

    report = {
        "dates": len(values),
        "event_dates": int((values[:, 3] > 0).sum()),
        "usable": int(totals[0]),
        "events": int(totals[1]),
        "matched": int(totals[2]),
        "matched_events": int(totals[3]),
        "boxes": int(totals[31]),
        "growth": scores(4),
        "motion": scores(9),
        "stationary": scores(14),
        "brier": ratio(totals[19], totals[2]),
        "motion_brier": ratio(totals[10] + totals[11], totals[2]),
        "formation": transition(20),
        "decay": transition(24),
        "all_usable_csi": ratio(totals[28], totals[28:31].sum()),
    }
    if resample:
        w, ids = np.unique(weeks, return_inverse=True)
        sums = np.zeros((len(w), values.shape[1]))
        np.add.at(sums, ids, values)
        sampled = np.random.default_rng(78115).integers(len(w), size=(1200, len(w)))
        bootstrap = sums[sampled].sum(1)
        intervals = {}
        for label, a, b in (("motion", 4, 9), ("stationary", 4, 14)):
            for metric, delta, width in (("csi", 0, 3), ("fss_33km", 3, 1)):
                i = a + delta
                j = b + delta
                da = (
                    bootstrap[:, i : i + 3].sum(1)
                    if not delta
                    else bootstrap[:, i + width]
                )
                db = (
                    bootstrap[:, j : j + 3].sum(1)
                    if not delta
                    else bootstrap[:, j + width]
                )
                good = (da > 0) & (db > 0)
                diff = bootstrap[good, i] / da[good] - bootstrap[good, j] / db[good]
                intervals[label + "_" + metric] = (
                    np.quantile(diff, QUANTILES).tolist() if len(diff) else None
                )
        report["weekly_intervals"] = intervals
    return report


def eligible(summary: dict) -> bool:
    """Decide against measured radar and transport alone, across all twelve hours."""
    for name in ECHO_KEYS:
        table = summary["1-12"][name]
        low, high = table["20"], table["35"]
        if (
            low["matched"] < 150000
            or low["matched_events"] < 2000
            or high["matched_events"] < 250
            or low["brier"] >= low["motion_brier"]
            or low["growth"]["csi"] <= low["motion"]["csi"]
            or low["growth"]["fss_33km"] <= low["motion"]["fss_33km"]
            or not low["formation"]["correct"]
            or not low["decay"]["correct"]
        ):
            return False
        if name == "reflectivity" and (
            high["growth"]["csi"] <= high["motion"]["csi"]
            or high["growth"]["fss_33km"] <= high["motion"]["fss_33km"]
            or low["weekly_intervals"]["motion_csi"][0] <= 0
        ):
            return False
    return True


def score(folder: Path, test: bool, limit: int = 0) -> None:
    if limit and test:
        raise ValueError("Smoke checks cannot use future test dates")
    frozen = json.loads((folder / "selection.json").read_bytes())
    if frozen["parent"] != sha(PARENT / "manifest.json") or any(
        sha(folder / name) != frozen["files"][name] for name in EXTRA_FILES["storm"]
    ):
        raise ValueError("Frozen selection changed")
    with np.load(CONTEXT) as f:
        entry = json.loads(str(f["meta"]))[-1]
    files = json.loads((PARENT / "manifest.json").read_bytes())["files"]
    if (
        entry["selection"]
        or entry["trained_until"] >= entry["start"]
        or entry["members"] != [files[f"member-{i}.pt"] for i in (1, 2, 3)]
        or entry["calibration"] != files["calibration.npz"]
    ):
        raise ValueError("Mismatched atmospheric forecasts")
    models = read_models(folder, smoke=bool(limit))
    cuts = read_cuts(folder)
    stats = {}
    leads = []
    weeks = []
    sites = set()
    data = []
    if test:
        total = sum(
            (CASES / f"{day}.npz").is_file()
            for day, _, _ in schedule()
            if day >= 20260101
        )
        LOG.info("Radar evaluation 0/%d dates", total)
    for r in cases(test, models, stats, limit):
        if test and r["issue"] <= frozen["last_valid"]:
            raise ValueError("Future radar entered development")
        h = r["h"]
        issued = forecast(r["probability"], cuts[h - 1], r["initial"])
        leads.append(h)
        weeks.append(r["issue"] // 168)
        sites.add(r["site"])
        data.append(
            [
                [paired(r, issued, k, level) for level in SCORE_LEVELS]
                for k in range(len(ECHO_KEYS))
            ]
        )
        if test and (len(leads) % 25 == 0 or len(leads) == total):
            LOG.info("Radar evaluation %d/%d dates", len(leads), total)
        elif not test and len(leads) % 50 == 0:
            LOG.info("Evaluated %d dates", len(leads))
    if stats["context"] != frozen["context"] or (
        not test and stats["hash"] != frozen["hash"]
    ):
        raise ValueError("Changed evaluation calendar")
    table = np.array(data)
    h = np.array(leads)
    weeks = np.array(weeks)
    groups = dict(GROUPS)
    groups.update({str(i): (i, i) for i in STORM_LEADS})
    report = {}
    for label, (first, last) in groups.items():
        keep = (h >= first) & (h <= last)
        if not keep.any():
            continue
        report[label] = {
            name: {
                str(level): summarize(
                    table[keep, k, j], weeks[keep], resample=first != last
                )
                for j, level in enumerate(SCORE_LEVELS)
            }
            for k, name in enumerate(ECHO_KEYS)
        }
        if first != last:
            for layer in ECHO_KEYS:
                row = report[label][layer]["20"]
                LOG.info(
                    "%s %s at 20 dBZ. CSI %s vs motion %s, FSS %s vs %s. Onset %s fades %s.",
                    label,
                    layer,
                    row["growth"]["csi"],
                    row["motion"]["csi"],
                    row["growth"]["fss_33km"],
                    row["motion"]["fss_33km"],
                    row["formation"]["correct"],
                    row["decay"]["correct"],
                )
    result = dict(
        **stats,
        scores=report,
        selection=frozen,
        files=frozen["files"],
        parent=frozen["parent"],
        leads=list(STORM_LEADS),
        sites=sorted(sites),
        units="dBZ",
        version=VERSION,
        approved=bool(test and not limit and eligible(report)),
    )
    name = "verification.json" if test else "development.json"
    (folder / name).write_text(json.dumps(result, indent=2, allow_nan=False))
    LOG.info("Radar %s approved=%s", name, result["approved"])


def run(action: str, smoke: bool = False, regularize: bool = False) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    folder = destination(smoke, regularize)
    limit = 20 if smoke else 0
    if action == "select":
        calibration(folder, limit)
        score(folder, False, limit)
    else:
        score(folder, True, limit)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "test"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regularize", action="store_true")
    run(**vars(parser.parse_args()))
