"""Post-seal verification for the Astra archive. No issuance or fitting.

Compare three *unconstrained* forecasts on every originally measured cell.
All original timing and sensor choices are checked against the archived
verification. The first pass writes small additive counts, never forecasts.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_agent import files as f
from scripts.fart_analysis import cell_metrics
from scripts.fart_astra import archive as inputs
from scripts.fart_astra import runner as r
from scripts.fart_astra import schedule, seal
from scripts.fart_moisture import metrics, placement
from scripts.fart_storm import archive, cases
from scripts.fart_unified import blind_run, blind_score, portable_pairs

LOG = logging.getLogger(__name__)
PAIRS = "f7f772aee57426ab57f8a2bb0f2883b5652331fda67b426b3baa87b26b212ffb"
FIELDS = "38e8e7b68f2b8a6f383641e159cdda2884967cfad194c0e646f5a4273b6f65b7"
OFFICIAL = "5608cf7ca64679af1aa25c51e3f02f342af434c1f935543cb29a0935805d0137"
NAMES = ("r29a", "auto", "operator")
VERSUS = ((0, 1), (0, 2), (1, 2))
STATES = ("clear", "onset", "exit", "continuing")
LAGS = ((0, 1), (1, 2), (0, 2))


def track(observed: np.ndarray, forecasts: np.ndarray) -> np.ndarray:
    """Counts on successive measured cells at 20 dBZ. All four states are scored.

    Each 4 by 4 table is indexed by observed then predicted state. Rows use
    identical coverage, including dry and persistent cells. The final four
    values track independent forecast decisions over a *fixed* population
    where r29a and radar both began wet.
    """
    if observed.shape != (2, 128, 128) or forecasts.shape != (3, *observed.shape):
        raise ValueError("A transition must stay within a radar pair")
    valid = np.isfinite(observed).all(0)
    if not valid.any() or not np.isfinite(forecasts[:, :, valid]).all():
        raise ValueError("Missing paired support")
    obs = observed[:, valid] >= 20
    pred = forecasts[:, :, valid] >= 20
    events = 2 * obs[0].astype(int) + obs[1]
    estimates = 2 * pred[:, 0].astype(int) + pred[:, 1]
    bins = np.stack([np.bincount(4 * events + a, minlength=16) for a in estimates])
    was = obs[0] & pred[0, 0]
    extras = []
    for mask in (was & ~obs[1], was & obs[1]):
        extras.extend(
            (np.full(3, mask.sum()), np.count_nonzero(pred[:, 1] & mask, axis=1))
        )
    return np.column_stack([bins, *extras])


def paired(truth: np.ndarray, forecasts: np.ndarray) -> tuple:
    """Use precisely the existing 33/99 km FSS and coverage-matching definitions."""
    if (
        tuple(metrics.THRESHOLDS) != (5, 20, 35, 45)
        or forecasts.shape != (3, *truth.shape)
        or truth.shape != (128, 128)
    ):
        raise ValueError("Bad frame")
    match = metrics.Match(truth, forecasts[0])
    totals = np.stack([match.score(x) for x in forecasts])
    equal = np.concatenate(
        (placement.matched(match, forecasts), placement.matched(match, forecasts[1:]))
    )
    # Independent one-to-one matches of strong echo peaks within 24 km.
    observed = cell_metrics.peaks(truth, match.valid, 35)
    objects = np.stack(
        [
            cell_metrics.match(cell_metrics.peaks(x, match.valid, 35), observed, 24)
            for x in forecasts
        ]
    )
    return totals, equal, objects


def locked(j: Path, pin: str) -> tuple:
    root = j / "unified/qc/astra/batch"
    receipt = r.read(root / "sealed.json", pin)
    if (
        receipt["program"] != r.SEAL
        or receipt["code"] != r.sha(Path(seal.__file__))
        or tuple(sorted(map(int, receipt["records"]))) != inputs.CALENDAR
    ):
        raise ValueError("All Astra forecasts must be verified first")
    plan = r.read(root / (receipt["spec"] + ".json"), receipt["spec"])
    if plan["plan"] != schedule.PLAN or plan["folder"] != "cases":
        raise ValueError("Wrong schedule")
    return root, receipt, plan


def atlas(j: Path, pin: str, t: int) -> tuple:
    root, receipt, plan = locked(j, pin)
    if t not in inputs.CALENDAR:
        raise ValueError("Wrong launch")
    data = receipt["records"][str(t)]
    stage = j / "unified/independent-pairs"
    trials = r.read(stage / "receipt.json", PAIRS)
    info = cases.load(j, "reserve", schedule.PLAN)
    _, h, at = archive.order(info, t)
    if plan["issues"][str(t)]["patches"] != np.column_stack((h, at)).tolist():
        raise ValueError("Moved sample")
    row, _ = portable_pairs.read_pair(
        stage / f"{t}.npz", trials["files"][str(t)], info, t, trials["method"]
    )
    where = blind_score.reserve(j) / "labels"
    truth = blind_score.observations(
        where, r.read(where / "receipt.json", FIELDS), info, t
    )
    maps = [row.b]
    for name in seal.MODES:
        sample, _ = seal.ensure_arrays(
            root / "results" / name / r.stamp(t) / "sample.npz", data[name]["sample"]
        )
        maps.append(sample)
    if np.any(np.isfinite(truth) & ~row.mask) or np.isinf(truth).any():
        raise ValueError("Out-of-domain measurement")
    held = set(map(tuple, blind_run.selected(j, info)))
    keep = np.array(
        [
            (str(s), t, int(lead)) in held
            for s, lead in zip(row.s[::3], row.h[::3], strict=True)
        ]
    ).repeat(3)
    return row.s, row.h, truth, np.stack(maps), keep


def frames(job: tuple) -> tuple:
    cv2.setNumThreads(1)
    j, folder, pin, t = job
    names, leads, y, maps, keep = atlas(j, pin, t)
    original = j / "unified/independent-pairs"
    ref = r.read(original / "report.json", OFFICIAL)["files"][str(t)]
    path = original / "verification" / f"{t}.npz"
    if r.sha(path) != ref["sha"]:
        raise ValueError("Original verification changed")
    used = np.flatnonzero(np.isfinite(y).any((1, 2)))
    totals, equal, objects = (
        np.stack(a) for a in zip(*(paired(y[i], maps[:, i]) for i in used), strict=True)
    )
    with np.load(path, allow_pickle=False) as z:
        if (
            len(used) != ref["frames"]
            or not np.array_equal(z["site"], names[used])
            or not np.array_equal(z["base"], leads[used])
            or not np.array_equal(z["scores"][:, 0], totals[:, 0])
        ):
            raise ValueError("r29a did not reproduce the original verification")
        n = len(z["pair_base"])
    pairs = []
    for start in range(0, len(y), 3):
        for a, b in LAGS:
            ix = [start + a, start + b]
            if np.isfinite(y[ix]).all(0).any():
                pairs.append((ix[1], b - a, track(y[ix], maps[:, ix])))
    if len(pairs) != n:
        raise ValueError("Missing observed transitions")
    at, delta, state = zip(*pairs, strict=True)
    return str(t), f.arrays(
        folder / f"{t}.npz",
        {
            "lead": leads[used],
            "scene": used,
            "legacy": keep[used],
            "totals": totals,
            "equal": equal,
            "objects": objects,
            "issue": np.array(t),
            "end": leads[list(at)],
            "lag": np.asarray(delta),
            "pair_legacy": keep[list(at)],
            "transition": np.stack(state),
        },
    )


def run(j: Path, pin: str, workers: int = 1) -> str:
    root, receipt, _ = locked(j, pin)
    folder = root / "scores"
    folder.mkdir(exist_ok=True)
    if not 1 <= workers <= 3:
        raise ValueError("Resource bounds")
    digests = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(j, folder, pin, t) for t in inputs.CALENDAR]
        for key, sig in pool.map(frames, jobs):
            digests[key] = sig
            LOG.info("Reproduced %s (%d of 30)", key, len(digests))
    return r.save(
        folder / "receipt.json",
        {
            "files": digests,
            "forecasts": pin,
            "plan": receipt["spec"],
            "reference": PAIRS,
            "observed": FIELDS,
            "prior": OFFICIAL,
            "scorer": r.sha(Path(__file__)),
            "names": NAMES,
            "versus": VERSUS,
            "states": STATES,
        },
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("j", type=Path)
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1)
    LOG.info("Matched archive %s", run(**vars(p.parse_args())))
