"""Score sealed development maps with the existing r29a comparison and gates.

Neither the forecast files nor the comparison thresholds can be changed at
verification time. Repeated launches, sites and verification hours are grouped
by issue week, and the archive is kept separate from all forecast stages.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_storm import archive, evaluation, product, score
from scripts.fart_unified import arrays, blend, compare, draft

LOG = logging.getLogger(__name__)


def assess(
    info: dict,
    t: int,
    sites: np.ndarray,
    h: np.ndarray,
    mask: np.ndarray,
    b: np.ndarray,
    m: np.ndarray,
    y: np.ndarray,
    dry: np.ndarray,
) -> dict:
    s0, h0, at = archive.order(info, t)
    if not (
        np.array_equal(np.repeat(s0, 3), sites)
        and np.array_equal(np.repeat(h0, 3) + np.tile(np.arange(3), len(h0)), h)
        and b.shape == m.shape == y.shape == dry.shape == (len(h), 128, 128)
        and mask.shape == (len(h0), 128, 128)
        and mask.dtype == bool
    ):
        raise ValueError("Unaligned native comparison")
    product.protect(m.reshape(-1, 3, 128, 128), b.reshape(-1, 3, 128, 128), mask, h0)
    frames, changes = [], []
    for j, (site, hour, center) in enumerate(zip(s0, h0, at, strict=True)):
        r = slice(3 * j, 3 * j + 3)
        a, c = evaluation.compare(
            y[r],
            np.stack((b[r], m[r]), axis=1),
            int(hour),
            t,
            str(site),
            center,
            mask[j],
            dry[r],
        )
        frames.extend(a)
        changes.extend(c)
    if len(frames) != int(np.isfinite(y).any(axis=(1, 2)).sum()):
        raise ValueError("Not all observations were used")
    return evaluation.aggregate(frames, changes)


def measure(job: tuple) -> dict:
    root, group, t, items, labels = job
    control = compare.Reference(root, group)
    sites, h, b, dry = control.load(t)
    _, y = arrays.read_file(
        root / "unified" / group / "outcomes", labels, t, "y", (sites, h)
    )
    results = {}
    for key, (folder, receipt, sig) in items.items():
        path = folder / f"{t}.npz"
        if digest(path) != receipt["files"][str(t)]:
            raise ValueError("Unsealed forecast")
        out = folder / "verification" / path.name
        done = out.with_suffix(".json")
        if done.exists():
            payload = archive.read(done)
            if (
                payload["issue"] != t
                or payload["signature"] != sig
                or payload["sha"] != digest(out)
            ):
                raise ValueError("Changed development counts")
            results[key] = payload
            continue
        with np.load(path, allow_pickle=False) as z:
            if (
                int(z["issue"]) != t
                or str(z["method"]) != receipt["method"]
                or not np.array_equal(z["site"], sites)
                or not np.array_equal(z["lead"], h)
            ):
                raise ValueError("Mixing launches")
            m, mask = z["maps"], z["mask"]
        data = assess(control.info, t, sites, h, mask, b, m, y, dry)
        with out.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **data)
        out.with_suffix(".part").replace(out)
        payload = {
            "issue": t,
            "signature": sig,
            "sha": digest(out),
            "frames": len(data["base"]),
        }
        freeze(done, payload)
        results[key] = payload
    return results


def join(folder: Path, files: dict) -> dict:
    fields = {}
    for key, item in sorted(files.items()):
        p = folder / f"{key}.npz"
        if digest(p) != item["sha"]:
            raise ValueError("Different scene scores")
        with np.load(p, allow_pickle=False) as z:
            if fields and set(fields) != set(z.files):
                raise ValueError("Different measures")
            for k in z.files:
                fields.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in fields.items()}


def verify(root: Path, group: str, items: dict, workers: int) -> None:
    if group not in compare.CONTROLS or not 1 <= workers <= 8 or not items:
        raise ValueError("Invalid development verification")
    labels = arrays.receipt(root, group, "outcomes", arrays.OUTCOMES[group])
    issues = sorted(map(int, labels["files"]))
    jobs = [(root, group, t, items, labels) for t in issues]
    compiled = {k: {} for k in items}
    with ProcessPoolExecutor(workers, initializer=score.setup) as pool:
        for i, (t, row) in enumerate(
            zip(issues, pool.map(measure, jobs), strict=True), 1
        ):
            for k in items:
                compiled[k][str(t)] = row[k]
            LOG.info("%s %d/%d paired days", group, i, len(issues))
    for k, (folder, _, sig) in items.items():
        data = join(folder / "verification", compiled[k])
        report = evaluation.decision(data, independent=False)
        score.show(k, report)
        receipt = freeze(
            folder / "report.json", {"signature": sig, "files": compiled[k], **report}
        )
        LOG.info("%s %s %s", group, k, receipt)


def lock(root: Path, group: str, folder: Path, pin: str, expected: dict) -> tuple:
    if group not in compare.CONTROLS:
        raise ValueError("No independent tests in development")
    receipt = archive.read(folder / "receipt.json", pin)
    policy = archive.read(folder / "method.json", receipt["method"])
    control = compare.Reference(root, group)
    if (
        receipt["files"].keys() != control.meta["files"].keys()
        or policy["control"] != compare.CONTROLS[group]
        or policy["group"] != group
        or any(policy[k] != v for k, v in expected.items())
    ):
        raise ValueError("Wrong method or control")
    location = folder / "verification"
    location.mkdir(exist_ok=True)
    sig = freeze(
        location / "method.json",
        {
            "maps": pin,
            "group": group,
            "labels": arrays.OUTCOMES[group],
            "criteria": score.rules(),
            "code": digest(Path(__file__)),
            "control": compare.CONTROLS[group],
            "type": "development",
            "independent": False,
        },
    )
    return folder, receipt, sig


def run(
    root: Path,
    trial: str,
    group: str,
    member: str,
    recipes: list[str],
    pins: list[str],
    workers: int,
) -> None:
    if not recipes or len(set(recipes)) != len(recipes):
        raise ValueError("Choose distinct maps")
    items = {}
    for key, pin in zip(recipes, pins, strict=True):
        target = blend.directory(root, trial, group, member, key)
        items[key] = lock(
            root,
            group,
            target,
            pin,
            {
                "member": member,
                "recipe": key,
                "source": digest(Path(blend.__file__)),
                "parameters": list(blend.RECIPES[key]),
            },
        )
    verify(root, group, items, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("trial")
    ap.add_argument("group", choices=tuple(compare.CONTROLS))
    ap.add_argument("--member", choices=blend.MEMBERS, default=draft.PRIMARY)
    ap.add_argument("--recipes", choices=tuple(blend.RECIPES), nargs="+", required=True)
    ap.add_argument("--pins", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.root, a.trial, a.group, a.member, a.recipes, a.pins, a.workers)
