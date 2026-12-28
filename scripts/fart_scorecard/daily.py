"""Verification only. Compare two locked 2025 forecasts to HRRR on common radar.

Reads a one-way export. Never opens a training workspace or writes an external
field. All three forecasts must have the same issue, lead, and measured area.
Keep repeated verification times together in the weekly resampling.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_scorecard import offline, placement, summary

LOG = logging.getLogger(__name__)
BANDS = ((13, 18), (19, 35), (36, 48), (13, 48))
EXPECTED = (449, 1104, 902)
FIELDS = ("scores", "objects", "support", "site")


def root(path: Path, *, year: int = 2025) -> None:
    if (
        year not in (2025, 2026)
        or path.absolute() != path.resolve()
        or path.name != ("late" if year == 2025 else "independent")
        or path.parent.name != "fart-scorecard-20261228"
        or any(
            (path / k).is_symlink()
            for k in (
                "cases",
                "scores",
                "selection.json",
                "protocol.json",
                "results.json",
                "summary.json",
            )
        )
    ):
        raise ValueError("A dedicated verification directory is required")


def read(file: Path, pin: str) -> dict:
    if file.is_symlink() or digest(file) != pin:
        raise ValueError(f"Changed comparison file {file}")
    return json.loads(file.read_bytes())


def inputs(path: Path, pin: str) -> tuple[dict, str]:
    root(path)
    rec = read(path / "cases/receipt.json", pin)
    files = rec["files"]
    proof = rec["selection"]
    result = read(path / "selection.json", proof)
    choice = result["verdict"]
    if (
        choice["locked"] is not True
        or choice["comparison_only"] is not True
        or choice["reference"] != "r29a"
        or choice["name"] not in ("survival-constant", "label90")
        or choice["decision"]
        not in ("reject", "independent check", "operational review")
        or not re.fullmatch(r"[a-f0-9]{64}", result["decision"])
        or len(files) != 508
        or tuple(rec["frames"]) != EXPECTED
        or rec["issues"] != 126
    ):
        raise ValueError("Incomplete daily selection")
    for name, sha in files.items():
        if not re.fullmatch(r"\d{6}-\d{2}\.npz", name) or not re.fullmatch(
            r"[0-9a-f]{64}", sha
        ):
            raise ValueError("Unexpected file name or digest")
        src = path / "cases" / name
        if src.is_symlink() or digest(src) != sha:
            raise ValueError("Export was altered")
    return rec, choice["name"]


def validate_clock(t: int, h: int, name: str, *, year: int = 2025) -> None:
    if (
        year not in (2025, 2026)
        or name != f"{t}-{h:02d}.npz"
        or not 13 <= h <= (18 if t % 6 else 48)
        or offline.stamp(t).year != year
        or offline.stamp(t + h).year != year
    ):
        raise ValueError("Mismatched cycle or lead")


def validate(values: dict, counts: np.ndarray) -> None:
    scores = values["scores"]
    support = values["support"]
    objects = values["objects"]
    n = len(support)
    if not n or any(
        not np.isfinite(f).all() or np.any(f < 0) for f in (scores, support, objects)
    ):
        raise ValueError("Invalid comparison totals")
    if (
        support.shape != (n, 3)
        or scores.shape != (n, 3, 4, 17)
        or objects.shape != (n, 3, 3, 3, 7)
        or counts.shape != (n, 2, 4)
        or (support[:, 0] != support[:, 1]).any()
        or (support[:, 0] <= 0).any()
        or not np.all(scores[..., 0] == support[:, 1, None, None])
        or not np.all(scores[:, :, :, 1] == scores[:, 0:1, :, 1])
        or not np.all(objects[..., 1] == objects[:, 0:1, :, :, 1])
        or not np.array_equal(scores[:, :2, 1, :4], counts)
    ):
        raise ValueError("Changed radar support, forecasts or truth")


def compare(job: tuple, *, year: int = 2025) -> tuple[str, str]:
    path, name, sha, proof, version = job
    root(path, year=year)
    if not re.fullmatch(r"\d{6}-\d{2}\.npz", name):
        raise ValueError("Invalid issue or lead")
    cv2.setNumThreads(1)
    source = path / "cases" / name
    if source.is_symlink() or digest(source) != sha:
        raise ValueError("Altered source")
    out = path / "scores" / name
    tmp = out.with_suffix(".part")
    if out.is_symlink() or tmp.is_symlink():
        raise ValueError("Invalid output")
    with np.load(source, allow_pickle=False) as x:
        t = int(x["time"])
        h = int(x["lead"])
        validate_clock(t, h, name, year=year)
        counts = x["counts"]
        sites = x["site"]
        if str(x["method"]) != proof or len(sites) != len(set(sites)) or not len(sites):
            raise ValueError("Unmatched export")
        if not out.exists():
            stamp = offline.stamp(t)
            message, meta = offline.download(stamp, h)
            field, grid = offline.decode(message, stamp, h)
            values = placement.shared(x["centers"], x["radar"], x["forecasts"], field)
            validate(values, counts)
            with tmp.open("wb") as f:
                np.savez_compressed(
                    f,
                    version=version,
                    source=sha,
                    time=t,
                    lead=h,
                    site=sites,
                    meta=json.dumps({**meta, "grid": grid}, sort_keys=True),
                    **values,
                )
            tmp.replace(out)
        with np.load(out, allow_pickle=False) as z:
            if (
                str(z["version"]) != version
                or str(z["source"]) != sha
                or int(z["time"]) != t
                or int(z["lead"]) != h
                or not np.array_equal(z["site"], sites)
            ):
                raise ValueError("Stale comparison")
            validate(z, counts)
    return name, digest(out)


def aggregate(path: Path, files: dict) -> dict:
    rows = []
    grids = set()
    times = set()
    for name, pin in sorted(files.items()):
        out = path / "scores" / name
        if out.is_symlink() or digest(out) != pin:
            raise ValueError("Changed result")
        with np.load(out, allow_pickle=False) as z:
            grids.add(json.loads(str(z["meta"]))["grid"])
            t, h = int(z["time"]), int(z["lead"])
            validate_clock(t, h, name)
            a = {k: z[k] for k in FIELDS}
            n = len(a["site"])
            times.add(t)
            rows.append({**a, "valid": np.full(n, t + h), "lead": np.full(n, h)})
    data = {key: np.concatenate([a[key] for a in rows]) for key in rows[0]}
    s, t, h = (data[k] for k in ("site", "valid", "lead"))
    if (
        len(set(zip(s, t, h, strict=True))) != sum(EXPECTED)
        or len(t) != sum(EXPECTED)
        or len(set(zip(s, t, strict=True))) != 2228
        or len(set(s)) != 105
        or len(times) != 126
        or tuple(int(((h >= i) & (h <= j)).sum()) for i, j in BANDS[:3]) != EXPECTED
        or len(grids) != 1
    ):
        raise ValueError("Incomplete or duplicated daily sample")
    return data


def groups(data: dict, name: str, *, by_issue: bool = False) -> dict:
    names = ("r29a", name, "HRRR")
    result = {}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pair = {
            k: v[:, [a, b]] if k in ("scores", "objects") else v
            for k, v in data.items()
        }
        result[f"{names[b]} minus {names[a]}"] = {
            f"F{i:02d}-{j:02d}": summary.group(pair, i, j, by_issue=by_issue)
            for i, j in BANDS
        }
    return result


def run_jobs(
    path: Path,
    pin: str,
    workers: int,
    rec: dict,
    trial: str,
    *,
    year: int,
    reader: Path,
) -> tuple[dict, str]:
    """Verify every measured hour of an already checked one-way export."""
    root(path, year=year)
    if workers not in (1, 2):
        raise ValueError("Use one or two processes")
    code = {
        m.__name__: digest(Path(m.__file__))
        for m in (
            offline,
            placement,
            summary,
            summary.metrics,
            summary.stats,
            summary.cells,
            summary.surface_scores,
        )
    }
    version = freeze(
        path / "protocol.json",
        {
            "export": pin,
            "year": year,
            "reader": digest(reader),
            "program": digest(Path(__file__)),
            "source": code,
            "bands": BANDS,
            "trial": trial,
            "draws": 8000,
        },
    )
    (path / "scores").mkdir(exist_ok=True)
    jobs = [
        (path, f, sha, rec["selection"], version)
        for f, sha in sorted(rec["files"].items())
    ]
    files = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, sha in pool.map(partial(compare, year=year), jobs):
            files[name] = sha
            if len(files) in (1, len(jobs)) or not len(files) % 50:
                LOG.info("Checked %d/%d issue and lead pairs", len(files), len(jobs))
    if set(files) != set(rec["files"]):
        raise ValueError("Missing cases")
    receipt = freeze(path / "results.json", {"protocol": version, "files": files})
    return files, receipt


def main(path: Path, pin: str, workers: int) -> str:
    rec, trial = inputs(path, pin)
    files, receipt = run_jobs(
        path, pin, workers, rec, trial, year=2025, reader=Path(__file__)
    )
    return freeze(
        path / "summary.json",
        {"receipt": receipt, "groups": groups(aggregate(path, files), trial)},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("pin")
    p.add_argument("--workers", type=int, default=1, choices=(1, 2))
    LOG.info("Verification receipt %s", main(**vars(p.parse_args())))
