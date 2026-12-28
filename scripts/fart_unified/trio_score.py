"""Verify sealed daily three-hour FART forecasts on a separate 2025 inventory.

Hold all uses of one radar volume together in week-block resampling. Endpoint
observations have been used for earlier 2025 development studies. The two
preceding verification hours are never read by a forecast program.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import scoring
from scripts.fart_moisture.following_inputs import center
from scripts.fart_moisture.following_verify import observed
from scripts.fart_storm import archive, cases, evaluation, score
from scripts.fart_unified import (
    arrays,
    daily,
    satellite,
    train,
    trio,
    trio_driver,
    trio_maps,
)

LOG = logging.getLogger(__name__)


def retrieve(
    root: Path, triplets: list, t: int, available: dict, prior: dict, mask: np.ndarray
) -> tuple:
    home = root / "unified"
    latest = home / "development" / "outcomes"
    folder = home / "triplets" / "radar"
    (s, h), y = arrays.read_file(latest, prior, t, "y")
    last = {(site, k): field for site, k, field in zip(s, h, y, strict=True) if k >= 15}
    if list(last) != [(site, k + 2) for site, k in triplets]:
        raise ValueError("Last frame mismatch")
    truth = np.full((len(triplets), 3, 128, 128), np.nan, "f")
    scans = {}
    for i, (site, k) in enumerate(triplets):
        truth[i, 2] = last[site, k + 2]
        for j in range(2):
            when = t + k + j
            key = f"{site}-{when}"
            if key not in available:
                continue
            frame = observed(folder, site, when, center(site), k + j)
            if frame is None or frame[1] != available[key]:
                raise ValueError("Changed timing scan")
            scans[key] = frame[0]
            truth[i, j] = frame[2]
    truth = truth.reshape(-1, 128, 128)
    ignored = int(np.count_nonzero(np.isfinite(truth) & ~mask))
    truth[~mask] = np.nan
    if not np.isfinite(truth[2::3]).any((1, 2)).all():
        raise ValueError("Lost original endpoint")
    return truth, scans, ignored


def additional(path: Path, meta: dict, t: int, row) -> np.ndarray:
    data = path / f"{t}.npz"
    if digest(data) != meta["files"][str(t)]:
        raise ValueError("Unregistered correction")
    with np.load(data, allow_pickle=False) as z:
        if (
            int(z["issue"]) != t
            or str(z["method"]) != meta["method"]
            or not np.array_equal(z["site"], row.s)
            or not np.array_equal(z["lead"], row.h)
            or not np.array_equal(z["mask"], row.mask[::3])
        ):
            raise ValueError("Different issue, site or hour")
        result = z["maps"]
    row.validate(result)
    return result


def collect(job: tuple) -> tuple:
    root, home, t, pairs, control, truth, prior, items = job
    cv2.setNumThreads(1)
    file = home / f"{t}.npz"
    if digest(file) != control["files"][str(t)]:
        raise ValueError("Control changed")
    with np.load(file, allow_pickle=False) as z:
        row = trio_maps.validate(z, t, control["method"], pairs)
        dry = z["dry"]
    y, scans, ignored = retrieve(root, pairs, t, truth, prior, row.mask)
    results = {}
    for name, (work, meta, sig) in items.items():
        candidate = row.m if name == "fixed" else additional(work, meta, t, row)
        dest = work / "timing" / f"{t}.npz"
        record = dest.with_suffix(".json")
        if record.exists():
            result = archive.read(record)
            if result["signature"] != sig or digest(dest) != result["sha"]:
                raise ValueError("Score changed")
            results[name] = result
            continue
        frames = []
        moves = []
        for j, (site, h) in enumerate(pairs):
            sl = slice(3 * j, 3 * j + 3)
            values = np.stack([row.b[sl], candidate[sl]], 1)
            a, c = evaluation.compare(
                y[sl], values, h, t, site, center(site), row.mask[sl.start], dry[sl]
            )
            for r in a + c:
                r["issue"] = t
                # Same end time for all forecast origins revisiting one storm.
                r["start"] = t + h + 2
            frames.extend(a)
            moves.extend(c)
        if len(frames) != int(np.isfinite(y).any((1, 2)).sum()):
            raise ValueError("Incomplete scoring")
        data = scoring.pack(frames)
        if moves:
            data.update(scoring.pack(moves, "pair_"))
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **data)
        dest.with_suffix(".part").replace(dest)
        result = {
            "signature": sig,
            "sha": digest(dest),
            "issue": t,
            "frames": len(frames),
            "transitions": len(moves),
        }
        freeze(record, result)
        results[name] = result
    return results, scans, ignored


def join(folder: Path, records: dict) -> dict:
    """An isolated measured frame contributes spatial scores, never an invented transition."""
    items = {}
    for key, record in sorted(records.items()):
        path = folder / f"{key}.npz"
        if digest(path) != record["sha"]:
            raise ValueError("Changed timing counts")
        with np.load(path, allow_pickle=False) as f:
            for k in f.files:
                items.setdefault(k, []).append(f[k])
    out = {k: np.concatenate(v) for k, v in items.items()}
    for prefix, name in [("", "frames"), ("pair_", "transitions")]:
        n = sum(v[name] for v in records.values())
        if (
            n == 0
            or len(out[prefix + "start"]) != n
            or any(
                len(v) != n
                for k, v in out.items()
                if k.startswith("pair_") == bool(prefix)
            )
        ):
            raise ValueError("Lost timing observations")
    return out


def separate(data: dict, previous: np.ndarray) -> dict:
    def keep(t: np.ndarray) -> np.ndarray:
        return (
            daily.distant(t, previous)
            & daily.distant(t - 1, previous)
            & daily.distant(t - 2, previous)
        )

    one = keep(data["start"])
    two = keep(data["pair_start"])
    return {k: v[two if k.startswith("pair_") else one] for k, v in data.items()}


def run(
    root: Path, trial: str, forecast: str, radar: str, extras: list[str], workers: int
) -> None:
    home = train.folder(root, trial) / "triplets"
    pairs = trio.read(root, trio_driver.PLAN)
    control = archive.read(home / "receipt.json", forecast)
    method = archive.read(home / "method.json", control["method"])
    if (
        method["plan"] != trio_driver.PLAN
        or method["trial"] != trial
        or method["code"] != digest(Path(trio_maps.__file__))
        or method["reference"] != cases.REF
        or set(map(int, control["files"])) != set(pairs)
        or control["count"] != 8505
    ):
        raise ValueError("Unregistered forecast")
    folder = root / "unified" / "triplets" / "radar"
    obs = archive.read(folder / "receipt.json", radar)
    if (
        obs["plan"] != trio_driver.PLAN
        or obs["method"] != digest(folder / "method.json")
        or not set(obs["files"]) <= {f"{s}-{h}" for s, h in trio.requested(pairs)}
    ):
        raise ValueError("Unregistered observations")
    prior = arrays.receipt(
        root, "development", "outcomes", arrays.OUTCOMES["development"]
    )
    previous = cases.load(root, "fit", satellite.PLANS["fit"])
    items = {}
    for key in extras or ["fixed=" + forecast]:
        name, pin = key.split("=", 1)
        if not name.replace("-", "").isalnum() or name in items:
            raise ValueError("Duplicate method")
        work = home if name == "fixed" else home / name
        rec = archive.read(work / "receipt.json", pin)
        if name != "fixed":
            spec = archive.read(work / "method.json", rec["method"])
            if (
                spec["parent"] != forecast
                or spec["name"] != name
                or rec["files"].keys() != control["files"].keys()
            ):
                raise ValueError("Missing map or different control")
        elif pin != forecast:
            raise ValueError("Wrong reference")
        dest = work / "timing"
        dest.mkdir(exist_ok=True)
        signature = freeze(
            dest / "method.json",
            {
                "trial": trial,
                "name": name,
                "maps": pin,
                "controls": forecast,
                "radar": radar,
                "known": arrays.OUTCOMES["development"],
                "code": digest(Path(__file__)),
                "plan": trio_driver.PLAN,
                "rules": score.rules(),
                "distant": satellite.PLANS["fit"],
                "gap": daily.GAP,
                "calendar": "2025 development only, resample weeks of last valid time",
            },
        )
        items[name] = (work, rec, signature)
    all_keys = sorted(pairs)
    summaries = {k: {} for k in items}
    scans = {}
    outside = 0
    jobs = [
        (root, home, t, pairs[t], control, obs["files"], prior, items) for t in all_keys
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (t, (records, ids, lost)) in enumerate(
            zip(all_keys, pool.map(collect, jobs), strict=True), 1
        ):
            for key, sha in ids.items():
                if scans.setdefault(key, sha) != sha:
                    raise ValueError("Inconsistent repeated radar")
            for k, rec in records.items():
                summaries[k][str(t)] = rec
            outside += lost
            if i in (1, 10, len(pairs)) or i % 60 == 0:
                LOG.info("Paired %d/%d", i, len(pairs))
    if scans.keys() != obs["files"].keys() or len(set(scans.values())) != len(scans):
        raise ValueError("Missing or duplicated verification times")
    for name, (work, _, sig) in items.items():
        merged = join(work / "timing", summaries[name])
        if len(merged["base"]) > 8505:
            raise ValueError("Excess frames")
        answer = evaluation.decision(merged, independent=False)
        away = separate(merged, np.asarray(cases.launches(previous)))
        filtered = evaluation.decision(away, independent=False, detail=False)
        result = freeze(
            work / "timing" / "report.json",
            {
                "signature": sig,
                "files": summaries[name],
                "excluded_outside": outside,
                "unique_additional_scans": len(scans),
                "original_windows": len(np.unique(merged["issue"])),
                "separate": filtered,
                **answer,
            },
        )
        score.show(name, answer)
        LOG.info("Timing %s %s %s", trial, name, result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("--forecast", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--extra", nargs="+")
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    a = ap.parse_args()
    run(a.root, a.trial, a.forecast, a.inventory, a.extra, a.workers)
