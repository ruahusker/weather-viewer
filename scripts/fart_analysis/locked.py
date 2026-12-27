"""Issue a single pair of FART forecasts before allowing access to future radar.

The same calendar can never be reused for selection. The registration binds
both arms, all frames (even if later unobserved), and the verification code.
Only the weather predictors already sealed on the M5 can be opened at issue.
"""

from __future__ import annotations

import argparse
import logging
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from scripts.fart_analysis import (
    calendar,
    column_replay,
    radar_archive,
    radar_plan,
    saturation,
    screen,
    withdraw,
)
from scripts.fart_analysis import ingredients as data
from scripts.fart_analysis.calendar import digest, freeze
from scripts.fart_lifetime import render
from scripts.fart_moisture import (
    following_inputs,
    following_verify,
    samples,
    storm_holdout,
    surface_scores,
)

LOG = logging.getLogger(__name__)
INPUTS = "eb058b250aad54381a1f4e15ce2228269a73a87483c315dea97514c4fc5da3ab"
CURVE = "f74a050b5d80a918b8dcbe3d8b363441bcc735cdfcb3130c17f406a27380d5e7"
DEVELOPMENT = {
    "extended-dev/trials/withdraw/report.json": "3bb99abb33a85329986b2d5013a996749427aa43676bb284fc22a7c20238b081",
    "repeat/trial-withdraw/report.json": "7f05f53b384f684c569be9239b0a5b62b389c1e482a0896c8ce06a203108304e",
}
NAME = "near"
RULE = withdraw.candidates()[NAME]
META = ("name", "at", "lead", "valid", "offset", "support")
COUNT = 13824
STATE = None


def signature() -> dict:
    more = (
        calendar,
        column_replay,
        radar_archive,
        radar_plan,
        screen,
        render,
        following_inputs,
        following_verify,
        samples,
        storm_holdout,
        surface_scores,
    )
    parent = Path(__file__).parent
    return {
        **screen.code(withdraw),
        **{m.__name__: digest(Path(m.__file__)) for m in more},
        **{n: digest(parent / n) for n in ("locked.py", "confirm.py")},
    }


def plan(root: Path) -> dict:
    jobs = column_replay.roster(root, 2026)
    groups = column_replay.groups(jobs)
    if len(groups) != 848 or len(jobs) * 3 != COUNT:
        raise ValueError("Changed radar calendar")
    return groups


def inputs(root: Path) -> dict:
    files = data.source(root, 2026)
    if (
        digest(files / "receipt.json") != INPUTS
        or digest(root / "saturation/curves.json") != CURVE
    ):
        raise ValueError("Changed inputs")
    rec = data.read(files / "receipt.json")
    if (
        rec["manifest"] != digest(files / "manifest.json")
        or rec["count"] != COUNT
        or set(rec["files"]) != set(plan(root))
    ):
        raise ValueError("Missing forecast inputs")
    return rec


def protocol(root: Path) -> dict:
    for path, pin in DEVELOPMENT.items():
        report = root / path
        if (
            digest(report) != pin
            or data.read(report)["results"][NAME]["card"]["summary"]["failed"]
        ):
            raise ValueError("Unqualified development choice")
    return {
        "plan": radar_archive.PLAN,
        "year": 2026,
        "forecasts": COUNT,
        "windows": COUNT // 3,
        "issues": 288,
        "sites_per_window": 8,
        "observation_requests": 12280,
        "observations": "NEXRAD Level II only. Measured cells within the validated scan mask.",
        "development": DEVELOPMENT,
        "inputs": INPUTS,
        "humidity": CURVE,
        "code": signature(),
        "arms": ["unchanged r29 replay", "withdraw." + NAME],
        "rule": asdict(RULE),
        "primary": "F36-60, 20 dBZ 33 km FSS delta >= 0.010. Lower paired 95% limit > 0 in 8000 weather-week draws.",
        "gates": [
            "Use the complete lifetime.scoring.card independent decision. One attempt, no refit.",
            "Earlier F13-35 CSI and FSS cannot fall. Preserve F13-15 and every core >=35 dBZ exactly.",
            "Late CSI, detection and equal-area FSS must improve. No late 5 dBZ FSS loss.",
            "No larger false fraction at 20 dBZ late. At most 3 extra false per 1000 below 20 dBZ in each lead group.",
            "Late stale increase and retention loss each <=1 percentage point at 1 and 2 hours.",
            "Require improved total separation of continued from cleared, and a positive onset or exit CSI change.",
            "Also require positive lower FSS gain limit using launch clusters merged across overlapping observation dates.",
            "At least 90% of planned frames in both lead groups and all planned lead hours represented.",
            "A pass qualifies only for a private full-domain trial. Review earlier onset, trails and false fraction separately before live use.",
        ],
        "risk": "Early F13-35 stale fraction rose in development. Older early false coverage also increased by 3.27 per 1000.",
        "secondary": "F13-15, F16-24, F25-35, F36-47, F48-60. Report all, including null outcomes.",
    }


def validate(a: dict, jobs: list) -> None:
    expected = [
        (s, following_inputs.center(s), h + j, t + h + j, j)
        for s, t, h, n in jobs
        for j in range(n)
    ]
    seen = list(
        zip(
            a["name"],
            map(tuple, a["at"]),
            a["lead"],
            a["valid"],
            a["offset"],
            strict=True,
        )
    )
    n = len(expected)
    if (
        seen != expected
        or n % 3
        or a["maps"].shape != (n, 2, 128, 128)
        or a["maps"].dtype != np.float32
        or a["support"].shape != (n, 128, 128)
        or a["support"].dtype != bool
        or not np.isfinite(a["maps"]).all()
    ):
        raise ValueError("Wrong case, grid or data type")
    for j, (old, new) in enumerate(a["maps"]):
        if not np.array_equal(a["support"][j - j % 3], a["support"][j]):
            raise ValueError("Changed forecast domain")
        render.check(old, new, a["support"][j])
        if a["lead"][j] <= 15 and not np.array_equal(old, new):
            raise ValueError("Earlier forecast changed")


def sealed(root: Path) -> None:
    for name in ("responses.json", "observed"):
        path = root / name
        if path.exists() or path.is_symlink():
            raise ValueError("Future observations present. Never issue again.")


def init(root: Path, sig: str) -> None:
    global STATE
    sealed(root)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    STATE = (
        root,
        sig,
        data.source(root, 2026),
        inputs(root),
        saturation.Moisture(saturation.load(root)),
    )


def one(item: tuple) -> tuple:
    key, jobs = item
    root, sig, folder, rec, m = STATE
    sealed(root)
    a = data.load(folder, key, rec)
    proposals = [RULE.apply(e) for e in withdraw.weather(a, m)]
    z = {k: a[k] for k in META}
    z["maps"] = np.stack((a["base"], np.stack(proposals)), 1)
    validate(z, jobs)
    dest = root / "final/issued" / key
    if not dest.exists():
        with dest.with_suffix(".part").open("wb") as f:
            np.savez_compressed(f, identity=sig, **z)
        dest.with_suffix(".part").replace(dest)
    with np.load(dest, allow_pickle=False) as q:
        if str(q["identity"]) != sig or any(
            not np.array_equal(q[k], v) for k, v in z.items()
        ):
            raise ValueError("Historical maps changed")
    return key, digest(dest), len(proposals)


def run(root: Path, workers: int) -> None:
    sealed(root)
    jobs = plan(root)
    inputs(root)
    output = root / "final"
    if (output / "registration.json").exists():
        raise FileExistsError("Already sealed")
    (output / "issued").mkdir(exist_ok=True, parents=True)
    info = protocol(root)
    sig = freeze(output / "protocol.json", info)
    files = {}
    count = 0
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root, sig)
    ) as pool:
        for i, (k, h, n) in enumerate(pool.map(one, jobs.items()), 1):
            files[k] = h
            count += n
            if i == 1 or i % 100 == 0 or i == len(jobs):
                LOG.info(
                    "%d/%d files, %d maps %.1fs",
                    i,
                    len(jobs),
                    count,
                    time.monotonic() - start,
                )
    sealed(root)
    if count != COUNT or set(files) != set(jobs) or info != protocol(root):
        raise ValueError("Incomplete run or changed method")
    rec = freeze(
        output / "receipt.json", {"manifest": sig, "files": files, "count": count}
    )
    lock = freeze(
        output / "registration.json",
        {"protocol": info, "manifest": sig, "receipt": rec},
    )
    LOG.info("Locked forecast and procedure %s", lock)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    a = p.parse_args()
    run(a.root, a.workers)
