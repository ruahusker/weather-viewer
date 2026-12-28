"""Frozen three-hour distribution scoring, with a wind reversal control.

Forecast all paths before opening the 2025 scoring archive. Compare location
at identical counts among the same eligible starting cells. Conditional
probabilities are diagnostics, never an actual observed-state selector at issue.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_moisture import late_decision as ld
from scripts.fart_moisture import metrics, surface_scores
from scripts.fart_storm import archive
from scripts.fart_unified import (
    detail_archive,
    detail_bundle,
    detail_model,
    detail_score,
    lagged,
    motion_archive,
    motion_bundle,
    timing_skill,
    transition_data,
)
from scripts.fart_unified import motion_features as fields
from scripts.fart_unified import motion_fit as fit
from scripts.fart_unified import motion_net as net

LOG = logging.getLogger(__name__)
BATCH = 24
METHODS = (*fields.ARMS, "reverse")
POP = (*net.STRATA, "reset", "forecast_gap", "margin_hit2")
TARGETS = (0, 0, 1, 2, 3, 4, 5, 2, 2, 0)
RANK = ("mobile", "hit1", "hit2", "reset", "forecast_gap", "margin_hit2")
CONTRASTS = ((0, 1), (0, 2), (1, 2), (3, 1))
GROUPS = ("check", "fit", "triplets")


def networks(root: Path, pin: str, device: str = fit.DEVICE) -> tuple:
    folder = fit.folder(root)
    weights = archive.read(folder / "receipt.json", pin)
    spec = archive.read(folder / "method.json", weights["method"])
    if spec != fit.policy(spec["motion"]):
        raise ValueError("Changed motion training")
    out = {
        k: [
            fit.restore(
                folder,
                k,
                seed,
                weights["method"],
                weights["members"][fit.key(k, seed)],
                device,
            )
            for seed in fit.SEEDS
        ]
        for k in fields.ARMS
    }
    return out, spec["motion"]


def check_data(root: Path, pin: str) -> tuple:
    t, h, s, b, y = detail_archive.load(root, fit.detail_fit.PIN)
    f, v, valid = motion_archive.load(root, pin, (t, h, s))
    years = t.astype("datetime64[h]").astype("datetime64[Y]").astype(int) + 1970
    ids = transition_data.partition(h, t + h, years)[2]
    ids = ids[h[ids] >= 36]
    if not len(ids) or not np.array_equal(
        f[ids] == lagged.UNKNOWN, b[ids, 0] == lagged.UNKNOWN
    ):
        raise ValueError("Missing 2024 diagnostic frames")
    x = np.concatenate((b[ids], f[ids, None]), 1)
    return (t[ids], h[ids], s[ids], x, v[ids], valid[ids], ids), y[ids]


@torch.inference_mode()
def forecast(
    models: dict,
    x: np.ndarray,
    a: np.ndarray,
    r: np.ndarray,
    when: np.ndarray,
    device: str = fit.DEVICE,
) -> np.ndarray:
    xx, aa, rr, c = [
        torch.as_tensor(z, dtype=torch.float32, device=device) for z in (x, a, r, when)
    ]
    pred = []
    for name in METHODS:
        arm = "wind" if name == "reverse" else name
        features = rr if name == "reverse" else aa
        estimates = [m(xx, features, c) for m in models[arm]]
        # Average normalized path distributions before conditioning.
        grid = torch.stack(estimates).mean(0)
        pred.append(net.probabilities(grid))
    out = torch.stack(pred, 1).cpu().numpy()
    if out.shape != (len(x), len(METHODS), len(net.LABELS), 128, 128) or not np.all(
        (out >= 0) & (out <= 1 + 1e-6)
    ):
        raise ValueError("Invalid conditional or marginal probability")
    return np.minimum(out, 1.0)


def subsets(x: np.ndarray, y: np.ndarray) -> tuple:
    if (
        x.shape != (3, 128, 128)
        or y.shape != x.shape
        or x.dtype != np.uint8
        or y.dtype != np.uint8
        or (y > 2).any()
        or np.any((x == lagged.UNKNOWN) & (y > 0))
    ):
        raise ValueError("Invalid forecast and matched labels")
    use = net.masks(torch.from_numpy(x)[None], torch.from_numpy(y)[None])[0].numpy()
    hit = use[3]
    return (*use, hit & (x[1] == 0), hit & (x[1] < 80), hit)


def terms(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple:
    if z.shape != (len(METHODS), len(net.LABELS), 128, 128) or not np.all(
        (z >= 0) & (z <= 1)
    ):
        raise ValueError("Motion predictions missing")
    wet = y[-1] == 2
    valid = subsets(x, y)
    point = np.empty((len(POP), len(METHODS), 6), "d")
    rank = np.zeros((len(RANK), len(METHODS) + 1, 3), "d")
    for j, (key, ok, target) in enumerate(zip(POP, valid, TARGETS, strict=True)):
        p = z[:, target]
        point[j] = detail_score.components(p, wet, ok)
        if key in RANK and ok.any():
            k = RANK.index(key)
            actual = wet[ok]
            count = int(np.count_nonzero(x[2, ok] >= 80))
            survey = actual.any() and not actual.all()
            for i, values in enumerate([x[2, ok], *p[:, ok]]):
                hits, auc = timing_skill.rank(values, actual, count)
                rank[k, i] = hits, auc, int(survey)
    # The existing helper compares three maps per call. Use identical masks
    # and check the two shared results before joining the reversal control.
    left = detail_score.spatial(z[:3, 0], wet, valid[0])
    right = detail_score.spatial(z[1:, 0], wet, valid[0])
    if not np.allclose(left[:, 1:], right[:, :2]):
        raise ValueError("Changed fractions")
    space = np.concatenate((left, right[:, 2:]), 1)
    return point, space, rank


def contrasts(a: np.ndarray) -> dict:
    if a.ndim != 2 or a.shape[1] != len(METHODS):
        raise ValueError("Unmatched controls")
    return {
        METHODS[i] + "-" + METHODS[j]: ld.paired(a[:, [i, j]]) for i, j in CONTRASTS
    }


def describe(
    ticks: np.ndarray, point: np.ndarray, space: np.ndarray, rank: np.ndarray
) -> dict:
    n = len(ticks)
    if (
        point.shape != (n, len(POP), len(METHODS), 6)
        or space.shape != (n, len(detail_score.WIDTHS), len(METHODS), 2)
        or rank.shape != (n, len(RANK), len(METHODS) + 1, 3)
        or not np.all(point[:, :, :, :2] == point[:, :, 0:1, :2])
        or not np.all(rank[:, :, :, 2] == rank[:, :, 0:1, 2])
    ):
        raise ValueError("Differing populations")
    weeks, draws = surface_scores.records(ticks, draws=8000)
    out = {"scenes": n, "weeks": draws.shape[1]}
    for j, name in enumerate(POP):
        count, yes, forecast, error, correct, pairs = np.moveaxis(
            ld.combine(point[:, j], weeks, draws), -1, 0
        )
        out[name] = {
            "n": int(count[0, 0]),
            "wet": int(yes[0, 0]),
            "brier": contrasts(metrics.ratio(error, count)),
            "auc": contrasts(metrics.ratio(correct, pairs)),
            "probability": contrasts(metrics.ratio(forecast, count)),
        }
    for j, width in enumerate(detail_score.WIDTHS):
        cross, energy = np.moveaxis(ld.combine(space[:, j], weeks, draws), -1, 0)
        out["soft" + str(width * 3)] = contrasts(metrics.ratio(cross, energy))
    for j, name in enumerate(RANK):
        hit, auc, use = np.moveaxis(ld.combine(rank[:, j], weeks, draws), -1, 0)
        a = metrics.ratio(auc, use)
        out[name]["informative"] = int(use[0, 0])
        out[name]["scene_auc"] = {
            k: ld.paired(a[:, [0, i + 1]]) for i, k in enumerate(METHODS)
        }
        out[name]["matched_hits"] = {
            k: ld.paired(hit[:, [0, i + 1]]) for i, k in enumerate(METHODS)
        }
        out[name]["paired_hits"] = contrasts(hit[:, 1:])
    return out


def run(
    root: Path,
    g: str,
    model_pin: str,
    data_pin: str | None = None,
    previous: str | None = None,
) -> None:
    models, train = networks(root, model_pin)
    folder = fit.folder(root)
    if g == "check":
        if data_pin or previous:
            raise ValueError("2024 checks use the original motion archive")
        (t, h, s, x, v, m, ids), truth = check_data(root, train)
        data_pin = train
    else:
        if g not in motion_bundle.PINS or not previous or not data_pin:
            raise ValueError("Missing 2024 check and package")
        check = archive.read(folder / "check-report.json", previous)
        if check["models"] != model_pin or check["code"] != digest(Path(__file__)):
            raise ValueError("Run matching 2024 checks first")
        t, h, s, x, v, m, ids = motion_bundle.data(root, g, data_pin)
    if len(set(zip(t, s, h, strict=True))) != len(t):
        raise ValueError("Duplicate launch, site or lead")
    when = detail_model.clock(t, h)
    a = fields.pack(x, v, m)
    rev = fields.pack(x, v, m, True)
    if not np.array_equal(a[:, : fields.LOCAL], rev[:, : fields.LOCAL]):
        raise ValueError("Reversal changed simulated history")
    hashes = []
    for start in range(0, len(x), BATCH):
        sl = slice(start, start + BATCH)
        z = forecast(models, x[sl], a[sl], rev[sl], when[sl])
        hashes.append(hashlib.sha256(z.tobytes()).hexdigest())
    meta = {
        "models": model_pin,
        "code": digest(Path(__file__)),
        "inputs": data_pin,
        "group": g,
        "check": previous,
        "methods": list(METHODS),
        "batch": BATCH,
        "sources": {
            mod.__name__: digest(Path(mod.__file__))
            for mod in (
                detail_score,
                timing_skill,
                motion_bundle,
                ld,
                surface_scores,
                metrics,
            )
        },
    }
    forecast_pin = freeze(folder / f"{g}-forecast.json", {**meta, "hashes": hashes})
    LOG.info("Frozen %s probabilities %s", g, forecast_pin)
    selected = {"all": np.ones(len(x), bool)}
    if g != "check":
        inputs = detail_bundle.read(root, g, motion_bundle.PINS[g][0], True)
        scores = detail_bundle.read(root, g, motion_bundle.PINS[g][0], False)
        detail_bundle.validate({**inputs, **scores}, True)
        truth = scores["radar"][ids]
        if g == "triplets":
            selected["separated"] = scores["far"][ids]
    rows = []
    for start in range(0, len(x), BATCH):
        sl = slice(start, start + BATCH)
        z = forecast(models, x[sl], a[sl], rev[sl], when[sl])
        if hashlib.sha256(z.tobytes()).hexdigest() != hashes[start // BATCH]:
            raise ValueError("Unstable replay")
        rows.extend(terms(x[i], truth[i], p) for i, p in enumerate(z, start))
        if start % 480 == 0:
            LOG.info("Checked %d/%d", len(rows), len(x))
    evidence = {**meta, "issue": forecast_pin}
    ticks = (t + h) if g == "triplets" else t
    points, space, ranks = [np.stack(arr) for arr in zip(*rows, strict=True)]
    for label, ok in selected.items():
        evidence[label] = describe(ticks[ok], points[ok], space[ok], ranks[ok])
    LOG.info("Motion evidence %s %s", g, freeze(folder / f"{g}-report.json", evidence))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("models")
    parser.add_argument("--after", nargs=2)
    a = parser.parse_args()
    run(a.root, a.group, a.models, *(a.after or []))
