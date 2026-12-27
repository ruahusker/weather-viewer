"""Score fixed early-hour cell experiments. The older radar labels have been used before."""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis import cell_data, cell_issue, outflow
from scripts.fart_analysis import cell_metrics as cells
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_analysis.ingredients import read
from scripts.fart_moisture import late_decision, metrics, surface_scores, tracked_score

LOG = logging.getLogger(__name__)
PIN = "e571f99cae5f375892ddfe4f4c64e6b53024b577ec7855abcd6ab38544460912"
LABELS = {
    "development": tracked_score.DEV,
    "v2a": "579bc2140ba754af92c968bc969c0ff5e035db9973eb7a8044b88a91da6683e2",
    "v2b": "7a246bfb4f9f103a46b33476da95b887db1e1e9122fe9caae29558a2c70cb9a2",
}


def jobs(
    work: Path, pin: str = PIN, version: str = "outflow", parts: tuple = tuple(LABELS)
) -> list:
    out = work / version
    if digest(out / "receipt.json") != pin:
        raise ValueError("Missing or changed forecast")
    rec = read(out / "receipt.json")
    if digest(out / "method.json") != rec["method"]:
        raise ValueError("Issue method mismatch")
    tasks = []
    for part in parts:
        cases = rec["files"][part]
        src = work / part / "sharpen-2574/receipt.json"
        obs = work / part / "observed-2574/labels.json"
        if digest(src) != cell_data.FORECASTS[part] or digest(obs) != LABELS[part]:
            raise ValueError("Wrong measurements or time")
        index = read(obs)
        files = read(src)["files"]
        truth = index["records"]
        if (
            index["prediction"] != digest(src)
            or set(files) != set(cases)
            or set(files) != set(truth)
        ):
            raise ValueError("Missing cases")
        tasks.extend(
            (work, part, k, v, truth[k], cases[k], rec["method"], version)
            for k, v in sorted(files.items())
        )
    return tasks


def unpack(job: tuple) -> tuple:
    work, part, k, src, yhash, pin, method, version = job
    d = work / part
    a = cell_issue.load(d / "sharpen-2574" / k, src)
    z = cell_issue.load(work / version / part / k, pin)
    y = cell_issue.load(d / "observed-2574" / k, yhash)
    if (
        str(z["identity"]) != method
        or str(z["source"]) != src
        or str(y["source"]) != src
        or int(y["verified"]) != int(a["issue"]) + int(a["lead"])
        or not 4 <= int(a["lead"]) <= 12
        or not np.array_equal(z["values"][0], a["public"])
    ):
        raise ValueError("Unpaired forecast")
    valid = a["mask"] & a["eligible"]
    truth = tracked_score.image(
        a, np.where(valid, y["measured"][:, 0].astype("f"), np.nan), np.nan
    )
    maps = tracked_score.image(a, z["values"].astype("f") / 100)
    return a, truth, maps, z["stats"]


def case(job: tuple) -> dict:
    a, y, maps, stats = unpack(job)
    row = {
        "part": job[1],
        "key": job[2],
        "site": str(a["site"]),
        "valid": int(a["issue"]) + int(a["lead"]),
        "lead": int(a["lead"]),
        "state": stats,
    }
    if np.isfinite(y).any():
        m = metrics.Match(y, maps[0])
        scores = np.stack([m.score(x) for x in maps])
    else:
        scores = np.zeros((len(maps), len(metrics.LEVELS), len(metrics.TOTALS)))
    return {**row, "scores": scores, "cores": cells.evaluate(y, maps)}


def both(terms: np.ndarray, names: tuple, control: int = 0) -> dict:
    return {
        k: late_decision.paired(terms[:, [control, i]]) for i, k in enumerate(names)
    }


def stats(
    a: dict,
    mask: np.ndarray,
    names: tuple,
    level: int = 35,
    radius: int = 24,
    control: int = 0,
) -> dict:
    blocks, matrix = surface_scores.records(a["valid"][mask], draws=4000)
    count = a["cores"][mask, :, cells.LEVELS.index(level), cells.RADII.index(radius)]
    terms = late_decision.combine(count, blocks, matrix)
    if (terms[:, :, 1] != terms[:, :1, 1]).any():
        raise ValueError("Unmatched support")
    events = {k: both(q, names, control) for k, q in cells.scores(terms).items()}
    report = {
        "frames": int(mask.sum()),
        "weeks": int(matrix.shape[1]),
        "threshold": level,
        "km": radius,
        "control": names[control],
        "objects": events,
        "counts": {k: terms[0, i].tolist() for i, k in enumerate(names)},
    }
    for dbz in (20, 35):
        field = a["scores"][mask, :, list(metrics.LEVELS).index(dbz), :8]
        # Compute FSS directly from cross-products, using identical valid masks.
        totals = late_decision.combine(field, blocks, matrix)
        n, y, p, h, c, d, _, _ = np.moveaxis(totals, -1, 0)
        rates = {
            "fss33": metrics.ratio(c, d),
            "csi": metrics.ratio(h, p + y - h),
            "detection": metrics.ratio(h, y),
            "far": metrics.ratio(p - h, p),
            "false_per_1000": metrics.ratio(1000 * (p - h), n - y),
        }
        report[str(dbz)] = {k: both(q, names, control) for k, q in rates.items()}
    return report


def report(a: dict, names: tuple) -> dict:
    result = {}
    h = a["lead"]
    for name, use in (
        ("development", a["part"] == "development"),
        ("later", a["part"] != "development"),
    ):
        if not use.any():
            continue
        primary = use & (h <= 9)
        g = {"F4-9": primary, "F10-12": use & (h >= 10), "F4-12": use}
        g.update({f"F{k}": use & (h == k) for k in range(4, 13)})
        cases = {k: stats(a, m, names) for k, m in g.items() if m.any()}
        for level, km in ((35, 12), (35, 48), (25, 24), (40, 24)):
            cases[f"{level}-{km}"] = stats(a, primary, names, level, km)
        for k in ("track", "recover"):
            if k in names:
                cases["vs_" + k] = stats(a, primary, names, control=names.index(k))
        result[name] = cases
    return result


def run(root: Path, workers: int) -> None:
    work = root / "early"
    folder = work / "outflow"
    names = tuple(read(folder / "method.json")["arms"])
    if names != outflow.METHODS:
        raise ValueError("Arm order")
    rows = []
    with ProcessPoolExecutor(
        max_workers=workers, initializer=cv2.setNumThreads, initargs=(1,)
    ) as pool:
        for i, row in enumerate(pool.map(case, jobs(work), chunksize=5), 1):
            rows.append(row)
            if i % 400 == 0:
                LOG.info("Scored %d", i)
    a = {k: np.stack([x[k] for x in rows]) for k in rows[0]}
    path = folder / "scores.npz"
    if not path.exists():
        with path.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, **a)
        path.with_suffix(".part").replace(path)
    with np.load(path, allow_pickle=False) as f:
        if any(not np.array_equal(f[k], v) for k, v in a.items()):
            raise ValueError("Score drift")
    r = report(a, names)
    LOG.info(
        "Scores %s",
        freeze(
            folder / "report.json",
            {
                "forecasts": PIN,
                "score_file": digest(path),
                "labels": LABELS,
                "score_code": digest(Path(__file__)),
                "geometry": digest(Path(cells.__file__)),
                "results": r,
            },
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=7)
    a = p.parse_args()
    run(a.root, a.workers)
