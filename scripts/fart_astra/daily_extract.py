"""Recover original liquid and snow amounts from the frozen M5 archive.

The forecast process receives the same observations and optional issue
decision as before. Calendar files contain only lead hours and pixel numbers.
Every full numerical grid must match the original pre-verification digest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LOG = logging.getLogger(__name__)
FIELDS = ("qpf", "snow10", "kuchera")
MODES = ("auto", "operator")
ARCHIVE = "9b6d100b1ec956f55caaba03da587a1d0794986c44aeb626827466c267356798"
RUNNER = "b77ff1946e80ea822d07702582f9aeec6b63885b1ba60efa77fe165d74e19075"


def runner(root: Path):
    """Import only the original local runner when called with python -I."""
    src = root / "runner.py"
    if src.is_symlink() or hashlib.sha256(src.read_bytes()).hexdigest() != RUNNER:
        raise ValueError("Changed replay driver")
    spec = importlib.util.spec_from_file_location("original_issue", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def positions(path: Path, shape: tuple[int, int]) -> tuple:
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != {"lead", "pixel"}:
            raise ValueError("Only time and location allowed")
        lead = z["lead"]
        pixel = z["pixel"]
    if (
        lead.ndim != 1
        or lead.shape != pixel.shape
        or not lead.size
        or lead.dtype.kind not in "iu"
        or pixel.dtype.kind not in "iu"
        or lead.min() < 24
        or lead.max() > 60
        or pixel.min() < 0
        or pixel.max() >= shape[0] * shape[1]
    ):
        raise ValueError("Invalid daily forecast request")
    return lead.astype("i"), pixel.astype("i")


class Sample:
    """Collect only the two numeric endpoints for each complete day."""

    def __init__(self, lead: np.ndarray, pixel: np.ndarray):
        self.pixel = pixel
        self.endpoints = np.stack((lead - 24, lead))
        self.values = np.full((2, len(lead), len(FIELDS)), np.nan, np.float64)

    def accept(self, h: int, g: dict) -> None:
        for j, ends in enumerate(self.endpoints):
            select = np.flatnonzero(ends == h)
            if not select.size:
                continue
            if np.isfinite(self.values[j, select]).any():
                raise ValueError("Duplicate endpoint")
            for i, k in enumerate(FIELDS):
                a = g[k].ravel()[self.pixel[select]]
                if not np.isfinite(a).all() or a.min() < 0:
                    raise ValueError("Missing or negative amount")
                self.values[j, select, i] = a

    def totals(self) -> np.ndarray:
        if not np.isfinite(self.values).all():
            raise ValueError("Incomplete observation windows")
        mm = self.values[1] - self.values[0]
        if mm.min() < 0:
            raise ValueError("Decreasing accumulation")
        return mm / 25.4


def save(path: Path, totals: np.ndarray) -> None:
    if path.is_symlink():
        raise ValueError("Unexpected link")
    if not path.exists():
        with path.with_suffix(".part").open("wb") as fp:
            np.save(fp, totals, allow_pickle=False)
        path.with_suffix(".part").replace(path)
    if not np.array_equal(np.load(path, allow_pickle=False), totals):
        raise ValueError("Result differs from saved amount")


def issue(root: Path, sig: str, key: str, mode: str) -> str:
    r = runner(root)
    start = time.monotonic()
    home = root / "daily"
    job = r.read(home / "plan.json", sig)
    if (
        job["extract"] != r.sha(Path(__file__))
        or job["archive"] != ARCHIVE
        or mode not in MODES
    ):
        raise ValueError("Changed archive request")
    spec = job["spec"]
    name = r.stamp(int(key))
    cfg = job["issues"][key]
    work = r.read(root / f"{spec}.json", spec)
    case = root / "cases" / name
    receipt = r.read(case / "receipt.json", work["issues"][key]["receipt"])
    original = r.read(root / "results" / mode / name / "record.json", cfg[mode])
    digests = original["all_fields_blake2b128"]
    if (
        original["spec"] != spec
        or original["issue"] != int(key)
        or original["mode"] != mode
        or original["receipt"] != work["issues"][key]["receipt"]
        or original["program"] != r.SEAL
        or original["runner"] != RUNNER
        or original["fields"] != r.KEYS
        or len(digests) != 85
        or receipt["stamp"] != name
        or receipt["packet"] != r.sha(case / "weather.npz")
    ):
        raise ValueError("Mismatched delivery")
    sel = home / "locations" / f"{key}.npz"
    if r.sha(sel) != cfg["locations"]:
        raise ValueError("Locations changed")
    lead, pixel = positions(sel, r.SHAPE)
    with np.load(case / "weather.npz", allow_pickle=False) as z:
        if not z["active"].ravel()[pixel].all() or int(z["epoch"]) != int(key) * 3600:
            raise ValueError("Inactive forecast cell or issue mismatch")
    out = home / "sample" / mode
    out.mkdir(exist_ok=True, parents=True)
    proof = out / f"{key}.json"
    data = out / f"{key}.npy"
    if proof.exists():
        import json

        prev = json.loads(proof.read_bytes())
        if (
            prev["spec"] != sig
            or prev["receipt"] != cfg[mode]
            or prev["file"] != r.sha(data)
            or prev["verified"] != 85
            or prev["mode"] != mode
            or prev["issue"] != key
        ):
            raise ValueError("Foreign output")
        return r.sha(proof)
    prog = r.engine(root)
    decision = None
    if mode == "operator":
        choice = r.read(case / "decision.json", cfg["decision"])
        if (
            choice["issue"] != int(key)
            or choice["receipt"] != original["receipt"]
            or choice["program"] != r.SEAL
            or cfg["decision"] != original["choice"]
        ):
            raise ValueError("Wrong operator decisions")
        decision = choice["decision"]
        prog.validate(decision)
    elif original["choice"] is not None:
        raise ValueError("Unexpected decision")
    outputs = prog.generate(case, decision)
    sample = Sample(lead, pixel)
    for h in range(85):
        tag, g = next(outputs)
        if tag != h or set(g) != set(r.KEYS):
            raise ValueError("Wrong hour or keys")
        digest = hashlib.blake2b(digest_size=16)
        for k in r.KEYS:
            arr = g[k]
            if arr.shape != r.SHAPE or arr.dtype.kind != "f":
                raise ValueError("Invalid grid")
            digest.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
        if digest.hexdigest() != digests[h]:
            raise ValueError(f"Different forecast {key} {mode} F{h:02}")
        sample.accept(h, g)
    if next(outputs, None) is not None:
        raise ValueError("Extra forecast lead")
    save(data, sample.totals())
    return r.save(
        proof,
        {
            "issue": key,
            "mode": mode,
            "spec": sig,
            "receipt": cfg[mode],
            "verified": 85,
            "fields": list(FIELDS),
            "n": len(pixel),
            "file": r.sha(data),
            "elapsed": time.monotonic() - start,
        },
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("plan")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    p.add_argument("--first", action="store_true")
    args = p.parse_args()
    root = args.root
    r = runner(root)
    folder = root / "daily"
    plan = r.read(folder / "plan.json", args.plan)
    keys = sorted(plan["issues"])
    if len(keys) != 30:
        raise ValueError("Incomplete calendar")
    keys = [k for k in keys if plan["issues"][k]["n"]]
    if not keys:
        raise ValueError("No verification observations")
    if args.first:
        keys = keys[:1]
    dest = folder / "sample"
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = [
            (key, m, workers.submit(issue, root, args.plan, key, m))
            for key in keys
            for m in MODES
        ]
        records = {k: {} for k in keys}
        for i, (key, mode, job) in enumerate(jobs):
            records[key][mode] = job.result()
            LOG.info("Verified %d/%d %s %s", i + 1, len(jobs), key, mode)
    proof = dest / ("first.json" if args.first else "all.json")
    LOG.info("Re-extraction %s", r.save(proof, {"spec": args.plan, "records": records}))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
