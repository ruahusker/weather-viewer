"""Project the radar survival estimate and verify its development behavior.

Calibration uses the primary 2025 sample exclusively. Use a fixed operating
point on the alternate clock before opening one new confirmation calendar.
No code path here reads later observations on either 2026 sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.plains import pacific_echo as echo
from pipeline.plains import pacific_survival as survival
from pipeline.plains.pacific_feed import Samples
from scripts.r38_confidence_inputs import CALENDAR, FIXED
from scripts.r38_direct import ensure_manifest
from scripts.r38_examples import initial
from scripts.r38_windows import OBS, issue_hour, layout

LOG = logging.getLogger(__name__)
# Input and output identifiers. No reuse of a development split for validation.
ROOTS = {"primary": ".", "alternate": "offhours", "confirmation": "confirmation"}


def fallback(folder: Path, stamp: str, control: Path, output: Path) -> bool:
    """Reproduce the launch guard and retain the operational FART field if needed.

    Never make a decision based on verifying radar or silently substitute a
    forecast if a training artifact is missing. Read only the two launch scans.
    """
    issue = issue_hour(stamp)
    radar = initial(folder, stamp)
    with np.load(control) as c:
        if (
            int(c["issue"]) != issue
            or tuple(c["arms"]) != ("r36c", "r37")
            or not np.array_equal(c["t0"], radar.seconds[1])
        ):
            raise ValueError("Wrong reference forecast")
        try:
            with (
                np.load(folder / "archive/goes" / control.name) as g,
                np.load(folder / "archive/history" / control.name) as h,
            ):
                Samples(g, h, radar, (), 0.0).check(issue)
        except (FileNotFoundError, ValueError) as exc:
            LOG.warning("Using original r37 for %s, %s", stamp, exc)
            temp = output.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp, issue=issue, t0=c["t0"], dbz=c["dbz"][:, 1], fallback=str(exc)
            )
            temp.replace(output)
            return True
    return False


def paths(root: Path, which: str) -> tuple[Path, list[str]]:
    dest = root / ROOTS[which]
    year = 2026 if which == "confirmation" else 2025
    data = (dest / "obs" / f"origins-{year}.json").read_bytes()
    if year == 2026 and hashlib.sha256(data).hexdigest() != CALENDAR:
        raise ValueError("Wrong independent calendar")
    return dest, [a["stamp"] for a in json.loads(data)]


def geometry() -> tuple:
    row, col, *_, water, _ = layout()
    wet = water[OBS].astype("f")
    weights = np.stack([survival.taper(h, wet) for h in range(1, 19)])
    return row[OBS], col[OBS], wet, weights


def layer(s: dict, model: survival.Survival, grid: tuple, stamp: str) -> np.ndarray:
    if (
        str(s["base"]) != FIXED
        or int(s["issue"]) != issue_hour(stamp)
        or str(s["version"]) != "pacific-confidence-1"
        or len(s["features"]) != 18
    ):
        raise ValueError("Bad radar input")
    return survival.reconstruct(
        s["cells"], survival.evidence(model, s["features"]), *grid[:3]
    )


def prepare(
    folder: Path,
    stamp: str,
    grid: tuple,
    model: survival.Survival,
    which: str,
    prev: str,
) -> dict:
    """Produce the time-ordered fields for calibration, before reading radar."""
    with (
        np.load(folder / "confidence" / which / f"{stamp}.npz") as f,
        np.load(folder / "fixed" / prev / f"{stamp}.npz") as a,
    ):
        if int(a["issue"]) != issue_hour(stamp) or not np.array_equal(
            f["t0"][1], a["t0"]
        ):
            raise ValueError("Wrong issue or radar pair")
        scores = layer(f, model, grid, stamp)
        return {"score": scores, "base": a["dbz"], "t0": a["t0"]}


def samples(
    folder: Path, records: list[str], model: survival.Survival, which: str, grid: tuple
) -> np.ndarray:
    if which not in ("primary", "alternate") or any(
        not s.startswith("2025") for s in records
    ):
        raise ValueError("Development year only")
    prev = "harborNative" if which == "primary" else "harborClock"
    data = []
    for i, s in enumerate(records):
        packet = folder / "confidence" / which / f"{s}.npz"
        if not packet.is_file():
            continue
        pred = prepare(folder, s, grid, model, which, prev)
        with np.load(folder / "truth" / packet.name) as t:
            if not np.array_equal(pred["t0"], t["times"][0]) or int(
                t["issue"]
            ) != issue_hour(s):
                raise ValueError("Unmatched trial origin")
            y = t["dbz"]
            valid = y[1:] > -100
            signal = pred["base"]
            keep = valid & (signal >= 500) & (signal < 3500) & (grid[-1] > 0)
            z = np.column_stack(
                (
                    pred["score"][keep],
                    signal[keep] * 0.01,
                    grid[-1][keep],
                    y[1:][keep],
                    y[:-1][keep],
                    np.where(keep)[0] + 1,
                    np.full(keep.sum(), i),
                )
            )
            data.append(z.astype("f"))
        if i % 25 == 0:
            LOG.info("Prepared %s", s)
    if len(data) != (104 if which == "primary" else 75):
        raise ValueError(f"Incomplete {which} sample: {len(data)}")
    return np.concatenate(data)


def experiment(root: Path, model: survival.Survival) -> None:
    """Measure changes in fixed coverage and recall on development only."""
    folder, records = paths(root, "primary")
    grid = geometry()
    data = samples(folder, records, model, "primary", grid)
    out = root / "confidence/tuning"
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / "support.npz", values=data)
    LOG.info("Primary sample %d adjustable 3 km cells", len(data))


def write(
    root: Path,
    model: survival.Survival,
    file: Path,
    which: str,
    name: str,
    point: tuple,
    limit: int = 0,
) -> None:
    folder, records = paths(root, which)
    if not name.isalnum():
        raise ValueError("Use a plain experiment identifier")
    if which == "confirmation":
        declared = json.loads((root / "confidence/freeze.json").read_text())
        if limit or declared != {
            "point": list(point),
            "base": FIXED,
            "version": survival.VERSION,
            "net": hashlib.sha256(file.read_bytes()).hexdigest(),
            "candidate": name,
            "calendar": CALENDAR,
        }:
            raise ValueError("Frozen revision required")
    settings = echo.Settings.read(root / "settings/harbor.json")
    if (
        hashlib.sha256((root / "settings/harbor.json").read_bytes()).hexdigest()
        != "7d06f55276dd98954e71e4eae43e8eb7c3e72fcc8bea83da3404acda3853353d"
    ):
        raise ValueError("Different Harbor settings")
    dest = folder / "fixed" / name
    dest.mkdir(parents=True, exist_ok=True)
    ensure_manifest(
        dest,
        {
            "base": FIXED,
            "point": list(point),
            "net": hashlib.sha256(file.read_bytes()).hexdigest(),
            "version": survival.VERSION,
        },
    )
    grid = geometry()
    start = time.monotonic()
    count = 0
    for s in records:
        packet = folder / "confidence" / which / f"{s}.npz"
        result = dest / packet.name
        if result.is_file():
            continue
        ctrl = folder / "controls" / packet.name
        if not ctrl.is_file():
            continue
        if which == "confirmation" and fallback(folder, s, ctrl, result):
            continue
        if not packet.is_file():
            if which == "confirmation":
                raise FileNotFoundError(packet)
            continue
        with np.load(packet) as f, np.load(ctrl) as c:
            if (
                int(c["issue"]) != issue_hour(s)
                or not np.array_equal(f["t0"][1], c["t0"])
                or tuple(c["arms"]) != ("r36c", "r37")
            ):
                raise ValueError("Incorrect atmospheric baseline clock")
            offset = survival.shift(layer(f, model, grid, s), grid[-1], *point)
            raw = f["dbz"]
            base = c["dbz"][:, 0].astype("f") / 100.0
            mixed = np.stack(
                [
                    settings.combine(a, b, settings.region(h, grid[2]))
                    for h, (a, b) in enumerate(zip(base, raw, strict=True), 1)
                ]
            )
            z = np.round(mixed, 2)
            if which != "confirmation":
                parent = "harborNative" if which == "primary" else "harborClock"
                with np.load(folder / "fixed" / parent / packet.name) as original:
                    np.testing.assert_array_equal(
                        np.rint(z * 100).astype("i2"), original["dbz"]
                    )
            final = survival.correct(z, offset)
            if not np.array_equal(final[z >= 35], z[z >= 35]) or not np.array_equal(
                final[0], z[0]
            ):
                raise ValueError("Protected fields changed")
            if (
                np.any((final >= 35) != (z >= 35))
                or np.any((final >= 5) & (z < 5))
                or not np.array_equal(z[grid[-1] == 0], final[grid[-1] == 0])
            ):
                raise ValueError("New echoes or boundary changes")
            tmp = result.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp, issue=c["issue"], t0=c["t0"], dbz=np.rint(final * 100).astype("i2")
            )
            tmp.replace(result)
        count += 1
        if count % 25 == 0:
            LOG.info("Completed %d in %.1fs", count, time.monotonic() - start)
        if limit and count >= limit:
            break
    LOG.info(
        "Completed %d new %s forecasts in %.1fs", count, which, time.monotonic() - start
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("network", type=Path)
    p.add_argument("--primary", action="store_true")
    p.add_argument("--write", choices=tuple(ROOTS))
    p.add_argument("--point", nargs=4, type=float)
    p.add_argument("--name")
    p.add_argument("--limit", type=int, default=0)
    opt = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net = survival.load(opt.network)
    if opt.primary:
        experiment(opt.root, net)
    if opt.write:
        write(
            opt.root, net, opt.network, opt.write, opt.name, tuple(opt.point), opt.limit
        )
