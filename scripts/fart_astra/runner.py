"""Run a frozen Astra forecast on measurement packets. No access to scores is needed.

Run with python -I -B on a forecast host. Only saved output selection depends
on static station and radar locations. Both modes simulate the full domain.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import numpy as np

LOG = logging.getLogger(__name__)
SEAL = "488a3f5c8c175061adb8cbfb989bba91cd08edb66db1512148a587910259e48d"
PRACTICE = 477070
KEYS = [
    "refl",
    "refl1",
    "temp",
    "dew",
    "u",
    "v",
    "gust",
    "mslp",
    "rain",
    "qpf",
    "snow10",
    "kuchera",
    "snowfrac",
]
SHAPE = (1077, 1805)
SITES = 655
ACTIVE = 1867520


def sha(path: Path) -> str:
    if path.is_symlink():
        raise ValueError("No linked files")
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path: Path, pin: str) -> dict:
    if sha(path) != pin:
        raise ValueError(f"Unrecognized input {path.name}")
    return json.loads(path.read_bytes())


def save(path: Path, data: dict) -> str:
    buf = (json.dumps(data, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()
    if path.is_symlink():
        raise ValueError("Linked record")
    if path.exists():
        if buf != path.read_bytes():
            raise ValueError("Changed record")
    else:
        with path.open("xb") as dst:
            dst.write(buf)
    return sha(path)


def engine(root: Path) -> ModuleType:
    path = root / "engine.sha256"
    if sha(path) != SEAL:
        raise ValueError("Changed program list")
    for line in path.read_text().splitlines():
        checksum, name = line.split("  ")
        if sha(root / name) != checksum:
            raise ValueError(f"Astra program changed {name}")
    spec = importlib.util.spec_from_file_location(
        "case_forecast", root / "engine/forecast.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def stamp(t: int) -> str:
    return datetime.fromtimestamp(t * 3600, UTC).strftime("%Y%m%d%H")


def check_fields(g: dict, h: int, mask: np.ndarray, state: tuple) -> tuple:
    """Check every active point and account for every increment, including F00."""
    if set(g) != set(KEYS):
        raise ValueError("Wrong weather fields")
    for k in KEYS:
        a = g[k]
        if (
            a.dtype != np.float32
            or a.shape != mask.shape
            or not np.array_equal(np.isfinite(a), mask)
            or not np.isnan(a[~mask]).all()
        ):
            raise ValueError(f"Bad domain at {h}: {k}")
    if (
        np.nanmax(g["dew"] - g["temp"]) > 0
        or np.nanmax(np.hypot(g["u"], g["v"]) - g["gust"]) > 1e-5
    ):
        raise ValueError("Dewpoint or gust")
    rain = g["rain"]
    frac = g["snowfrac"]
    if (
        np.nanmin(rain) < 0
        or (not h and np.nanmax(rain) > 0)
        or np.nanmin(frac) < 0
        or np.nanmax(frac) > 1
    ):
        raise ValueError("Precipitation")
    q, s, k = state
    frozen = rain * frac
    q = q + rain
    s = s + 10 * frozen
    if not np.array_equal(q, g["qpf"], equal_nan=True) or not np.array_equal(
        s, g["snow10"], equal_nan=True
    ):
        raise ValueError("Liquid or 10 to 1 accumulation")
    incr = g["kuchera"] - k
    # Allow up to one ULP on the accumulated depth after float32 addition.
    tol = np.spacing(g["kuchera"])
    if (
        np.nanmin(incr) < 0
        or np.nanmin(incr - 4 * frozen + tol) < 0
        or np.nanmax(incr - 30 * frozen - tol) > 0
        or (not h and np.nanmax(incr) > 0)
    ):
        raise ValueError("Snow ratio limits")
    return q, s, g["kuchera"].copy()


def targets(item: dict) -> dict:
    """Map forecast hour to fixed 384 km cutouts, avoiding any input to the engine."""
    parts = {}
    frames = item["patches"]
    if len(frames) != 112:
        raise ValueError("112 scheduled triples expected")
    for i, (h, r, c) in enumerate(frames):
        if not (
            13 <= h <= 58 and 64 <= r <= SHAPE[0] - 64 and 64 <= c <= SHAPE[1] - 64
        ):
            raise ValueError("Bad window")
        for lag in range(3):
            parts.setdefault(h + lag, []).append(
                (3 * i + lag, np.s_[r - 64 : r + 64, c - 64 : c + 64])
            )
    return parts


def issue(
    root: Path, work: dict, t: int, mode: str, choices: dict | None, spec: str
) -> str:
    name = stamp(t)
    plan = work["issues"][str(t)]
    case = root / work["folder"] / name
    if read(case / "receipt.json", plan["receipt"])["stamp"] != name:
        raise ValueError("Wrong input clock")
    program = engine(root)
    job = root / "results" / mode / name
    job.mkdir(parents=True, exist_ok=True)
    proof = job / "record.json"
    selection = None
    if mode == "operator":
        path = root / work["folder"] / name / "decision.json"
        selection = read(path, choices[str(t)])
        if (
            selection["issue"] != t
            or selection["receipt"] != plan["receipt"]
            or selection["program"] != SEAL
        ):
            raise ValueError("Foreign decision")
        program.validate(selection["decision"])
    trace = {
        "spec": spec,
        "issue": t,
        "mode": mode,
        "program": SEAL,
        "receipt": plan["receipt"],
        "runner": sha(Path(__file__)),
        "choice": choices[str(t)] if selection else None,
    }
    if proof.exists():
        item = json.loads(proof.read_bytes())
        if any(item[k] != v for k, v in trace.items()) or any(
            sha(job / n) != v for n, v in item["files"].items()
        ):
            raise ValueError("Cannot resume changed output")
        return sha(proof)
    before = time.monotonic()
    if mode == "brief":
        program.brief(case, job)
        files = {n: sha(job / n) for n in ("brief.txt", "weather.png")}
        return save(proof, dict(trace, files=files, seconds=time.monotonic() - before))
    if mode not in ("auto", "operator"):
        raise ValueError("Unsupported mode")
    with np.load(case / "weather.npz", allow_pickle=False) as src:
        mask = src["active"]
        if (
            mask.dtype != bool
            or mask.shape != SHAPE
            or mask.sum() != ACTIVE
            or int(src["epoch"]) != t * 3600
        ):
            raise ValueError("Bad domain")
    points = np.array(work["station_pixels"])
    if points.shape != (SITES,) or not mask.ravel()[points].all():
        raise ValueError("Bad station locations")
    schedule = targets(plan)
    windows = np.empty((336, 128, 128), "f")
    saved = np.zeros(336, bool)
    visits = np.empty((85, len(KEYS), SITES), "f")
    counts = []
    files = {}
    zero = np.zeros(SHAPE, "f")
    state = (zero, zero, zero)
    numerical = 0.0
    gtime = 0.0
    signatures = []
    generated = program.generate(case, selection["decision"] if selection else None)
    for h in range(85):
        start = time.monotonic()
        hour, g = next(generated)
        numerical += time.monotonic() - start
        if hour != h:
            raise ValueError("Unordered output")
        state = check_fields(g, h, mask, state)
        digest = hashlib.blake2b(digest_size=16)
        for j, k in enumerate(KEYS):
            digest.update(memoryview(np.ascontiguousarray(g[k])).cast("B"))
            visits[h, j] = g[k].ravel()[points]
        signatures.append(digest.hexdigest())
        for i, where in schedule.get(h, ()):
            windows[i] = g["refl"][where]
            saved[i] = True
        counts.append([int(np.count_nonzero(g["refl"] >= k)) for k in (5, 20, 35, 45)])
        if h in plan["maps"]:
            start = time.monotonic()
            p = job / f"F{h:02d}.png"
            program.draw(case, h, g, p)
            files[p.name] = sha(p)
            gtime += time.monotonic() - start
    if next(generated, None) is not None or not saved.all():
        raise ValueError("Incomplete simulation")
    p = job / "sample.npz"
    with p.with_suffix(".part").open("wb") as dst:
        np.savez_compressed(dst, windows=windows, stations=visits)
    os.replace(p.with_suffix(".part"), p)
    files[p.name] = sha(p)
    return save(
        proof,
        dict(
            trace,
            files=files,
            hours=len(counts),
            counts=counts,
            fields=KEYS,
            active=ACTIVE,
            all_fields_blake2b128=signatures,
            seconds=time.monotonic() - before,
            solver_s=numerical,
            graphics_s=gtime,
            host=platform.machine(),
            numpy=np.__version__,
        ),
    )


def run(
    root: Path, spec: str, mode: str, workers: int, decisions: str | None = None
) -> str:
    work = read(root / f"{spec}.json", spec)
    if work["program"] != SEAL or work["runner"] != sha(Path(__file__)):
        raise ValueError("Run signature")
    calendar = sorted(map(int, work["issues"]))
    if work["folder"] == "test":
        if calendar != [PRACTICE]:
            raise ValueError("Practice only")
    elif work["folder"] != "cases" or len(calendar) != 30 or PRACTICE in calendar:
        raise ValueError("Require the complete replay list")
    if bool(decisions) != (mode == "operator") or not 1 <= workers <= 5:
        raise ValueError("Check mode and resource bounds")
    choices = read(root / f"{decisions}.json", decisions) if decisions else None
    if choices and (
        choices["spec"] != spec or set(choices["decisions"]) != set(work["issues"])
    ):
        raise ValueError("Incomplete decision index")
    if choices:
        choices = choices["decisions"]
    output = {}
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            t: pool.submit(issue, root, work, t, mode, choices, spec) for t in calendar
        }
        for t, job in jobs.items():
            output[str(t)] = job.result()
            LOG.info(
                "%s %s %d/%d after %.2fs",
                mode,
                stamp(t),
                len(output),
                len(calendar),
                time.monotonic() - start,
            )
    return save(
        root / "results" / mode / (work["folder"] + ".json"),
        {"records": output, "schedule": spec, "mode": mode, "decisions": decisions},
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("spec")
    p.add_argument("mode", choices=["auto", "operator", "brief"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--decisions")
    LOG.info("Completion %s", run(**vars(p.parse_args())))
