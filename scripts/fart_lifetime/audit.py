"""Recount the locked forecasts independently after the one radar decision.

Only the sealed file readers and scan projection are shared. Recompute the
threshold tables, common prior hit denominators, changes in time and the
primary neighborhood score without calling any operational scorer. Integral
images in float64 provide a second way to compute the neighborhood totals.
"""

from __future__ import annotations

import argparse
import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_lifetime import issue, roster, verify, weather
from scripts.fart_moisture import following_verify, sequence_run
from scripts.fart_moisture.forecasts import sha

LOG = logging.getLogger(__name__)


def squares(x: np.ndarray) -> np.ndarray:
    """Counts in 11-by-11 neighborhoods, clipping at each array edge."""
    a = np.pad(x, ((6, 5), (6, 5))).cumsum(0, dtype="i4").cumsum(1, dtype="i4")
    return a[11:, 11:] + a[:-11, :-11] - a[11:, :-11] - a[:-11, 11:]


def fractions(forecast: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(truth)
    wet = (truth >= 20) & valid
    area = squares(valid)
    take = (area >= 109) & valid
    divisor = area[take]
    y = squares(wet)[take] / divisor

    def parts(field: np.ndarray) -> tuple[float, float]:
        p = squares(field)[take] / divisor
        return 2 * np.sum(p * y), np.sum(p * p) + np.sum(y * y)

    active = (forecast >= 20) & valid
    normal = np.array([parts(a) for a in active])
    limit = int(min(a.sum() for a in active))
    equal = np.zeros(7)
    if limit:
        equal[0] = limit
        for i, a in enumerate(active):
            candidates = np.flatnonzero(a)
            if len(candidates) > limit:
                # Same tie convention as the frozen protocol, expressed
                # here as low bits of the multiplicative ordering.
                order = (candidates * 2654435761) & 0xFFFFFFFF
                by_strength = np.lexsort((order, -forecast[i].ravel()[candidates]))
                a.flat[candidates[by_strength[limit:]]] = False
            equal[i + 1] = (a & wet).sum()
            equal[i + 3], equal[i + 5] = parts(a)
    return normal, equal


def contingency(forecast: np.ndarray, truth: np.ndarray) -> np.ndarray:
    valid = np.isfinite(truth)
    y = truth[valid]
    f = forecast[:, valid]
    counts = np.empty((2, 4, 4), dtype="i8")
    for j, level in enumerate((5, 20, 35, 45)):
        target = y >= level
        yes = f >= level
        counts[:, j, 0] = len(y)
        counts[:, j, 1] = target.sum()
        counts[:, j, 2] = yes.sum(1)
        counts[:, j, 3] = (yes & target).sum(1)
    return counts


def motion(a: np.ndarray, b: np.ndarray, y: np.ndarray, z: np.ndarray) -> dict:
    valid = np.isfinite(y) & np.isfinite(z)
    # An integer encodes the previous and present states of both forecasts
    # and observations. Marginalizing the six-bit table gives each count.
    packed = np.zeros(int(valid.sum()), dtype="u1")
    for field in (y, z, *a, *b):
        packed = packed * 2 + (field[valid] >= 20).astype("u1")
    totals = np.bincount(packed, minlength=64)
    first, last, p0, p1, q0, q1 = np.indices((2,) * 6).reshape(6, 64)
    was = np.stack([p0, p1])
    now = np.stack([q0, q1])

    def n(m: np.ndarray) -> np.ndarray:
        return m @ totals

    def rates(use: np.ndarray) -> np.ndarray:
        return np.array([n(use), n(use & q0), n(use & q1)])

    ok = (first == p0) & (first == p1)
    shared = [
        rates(ok & (first == u) & (last == v))
        for u, v in [(1, 0), (1, 1), (0, 1), (0, 0)]
    ]
    prior = [rates((first == 1) & (p0 == 1) & (last == v)) for v in (0, 1)]
    transitions = []
    for step in (1, -1):
        target = (last - first) == step
        pred = (now - was) == step
        transitions.append(
            np.column_stack([np.repeat(n(target), 2), n(pred), n(target & pred)])
        )
    return {
        "common": np.array(shared),
        "fixed": np.array(prior),
        "transitions": np.stack(transitions, axis=1),
    }


def run(folder: Path, digest: str, dest: Path) -> None:
    root = folder / "sample"
    scores = folder / "decision"
    card = verify.checked(scores / "decision.json", digest)
    lock = verify.checked(root / "lock.json", card["lock"])
    protocol, files = verify.forecast(root, lock["issued"])
    if verify.registration(lock["issued"], protocol) != lock:
        raise ValueError("Different decision procedure")
    if sha(scores / "pairs.npz") != card["scores"] or dest.exists():
        raise ValueError("Changed results or repeated audit")
    with np.load(scores / "pairs.npz", allow_pickle=False) as f:
        if str(f["lock"]) != card["lock"]:
            raise ValueError("Unrecognized paired records")
        arrays = {k: f[k] for k in f.files if k != "lock"}
    plan = roster.order(root)
    found = verify.availability(root)
    identity = sequence_run.digest(protocol)
    seen = set()

    @lru_cache(maxsize=128)
    def observed(name: str, t: int, at: tuple) -> np.ndarray | None:
        key = f"{name}-{t}"
        value = following_verify.observed(root, name, t, at, 13)
        if value is None:
            if key in found:
                raise ValueError("Lost observation")
            return None
        if value[1] != found.get(key):
            raise ValueError("Changed observation")
        seen.add(key)
        return value[2]

    def match(row: dict, k: int, tag: str = "") -> None:
        j = int(row["offset"])
        for name, x in zip(
            ("site", "start", "base", "offset", "primary"),
            (row["name"], row["valid"] - j, row["lead"] - j, j, row["primary"]),
            strict=True,
        ):
            if arrays[tag + name][k] != x:
                raise ValueError(f"Wrong {tag}{name} at {k}")

    i = j = 0
    total = np.zeros((2, 2))
    largest = 0.0
    for k in range(0, len(plan), weather.BATCH):
        name = weather.filename(k)
        for window in issue.read(
            root / "issued" / name, plan[k : k + weather.BATCH], identity, files[name]
        ):
            truth = []
            for row in window:
                y = observed(
                    str(row["name"]), int(row["valid"]), tuple(row["at"].tolist())
                )
                truth.append(y)
                if y is None:
                    continue
                match(row, i)
                counts = contingency(row["maps"], y)
                if not np.array_equal(counts, arrays["scores"][i, :, :, :4]):
                    raise ValueError(f"Grid counts differ at {i}")
                raw, equal = fractions(row["maps"], y)
                for a, b in [
                    (raw, arrays["scores"][i, :, 1, 4:6]),
                    (equal, arrays["placed"][i]),
                ]:
                    if not np.allclose(a, b, rtol=4e-7, atol=1e-7):
                        raise ValueError(f"Neighborhood totals differ at {i}")
                    largest = max(largest, float(np.max(np.abs(a - b))))
                if row["primary"] and row["lead"] >= 36:
                    total += raw
                i += 1
            for l, r in ((0, 1), (1, 2), (0, 2)):
                if truth[l] is None or truth[r] is None:
                    continue
                match(window[r], j, "pair_")
                if arrays["pair_span"][j] != r - l:
                    raise ValueError("Different hourly interval")
                tables = motion(
                    window[l]["maps"], window[r]["maps"], truth[l], truth[r]
                )
                for key, v in tables.items():
                    if not np.array_equal(v, arrays["pair_" + key][j]):
                        raise ValueError(f"Transition counts differ at {j}")
                j += 1
        if k % 1000 == 0:
            LOG.info("Recounted %d maps, %d transitions", i, j)
    score = total[:, 0] / total[:, 1]
    expected = card["primary"]["late"]["thresholds"]["20"]["fss33"]
    if (
        i != card["compared"]
        or j != card["transitions"]
        or i != len(arrays["base"])
        or j != len(arrays["pair_base"])
        or seen != set(found)
        or not np.allclose(
            score,
            [expected["reference"], expected["candidate"]],
            rtol=1.0e-7,
            atol=1.0e-8,
        )
    ):
        raise ValueError("Incomplete independent recount")
    weather.keyfile(
        dest,
        {
            "code": sha(Path(__file__)),
            "decision": digest,
            "maps": i,
            "transitions": j,
            "scans": len(seen),
            "late_fss33": score.tolist(),
            "max_total_error": largest,
        },
    )
    LOG.info("Recount passed %s", sha(dest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("digest")
    cli.add_argument("out", type=Path)
    x = cli.parse_args()
    run(x.root, x.digest, x.out)
