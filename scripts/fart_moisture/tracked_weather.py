"""Issue F04–12 station weather for the short-range sharpening comparison."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch

from pipeline.plains.forecast import interpolate_profiles
from scripts.fart_moisture import tracked_cases
from scripts.fart_moisture.forecasts import PINS, Frozen, Inputs, sha

LOG = logging.getLogger(__name__)


def plan(root: Path, sample: str) -> list[tuple[int, int, int]]:
    directory = root / sample / "tracked"
    body = json.loads((directory / "forecasts.json").read_bytes())
    if (
        body["cohort"] != sample
        or body["source"] != sha(Path(tracked_cases.__file__))
        or body["locks"] != {p.name: v for p, v in tracked_cases.LOCKS.items()}
    ):
        raise ValueError("Unknown radar forecast")
    files = dict(body["files"])
    expected = []
    for day, t, h, path, _ in tracked_cases.inputs(sample):
        f = directory / path.name
        if sha(f) != files[path.name]:
            raise ValueError("Changed predictors")
        with np.load(f, allow_pickle=False) as z:
            if (int(z["day"]), int(z["issue"]), int(z["lead"])) != (day, t, h):
                raise ValueError("Forecast timing changed")
        expected.append((day, t, h))
    if len(files) != len(expected) or len(set(expected)) != len(expected):
        raise ValueError("Incomplete or duplicated calendar")
    return sorted(expected)


def run(root: Path, sample: str, device: str, batch: int) -> None:
    if batch < 1 or batch > 24:
        raise ValueError("Batch size out of range")
    jobs = plan(root, sample)
    directory = root / sample / "stations"
    directory.mkdir(exist_ok=True)
    times = np.arange(13)
    torch.set_num_threads(2)
    model = Frozen(device)
    start = time.monotonic()
    history = Inputs(min(j[1] for j in jobs), max(j[1] for j in jobs))
    for offset in range(0, len(jobs), batch):
        block = [
            j
            for j in jobs[offset : offset + batch]
            if not (directory / f"{j[0]}.npz").exists()
        ]
        if not block:
            continue
        clock = np.array([j[1] for j in block])
        w = history.hist.inputs(clock)
        surface, anchors, air = model.predict(history, clock, times)
        raw = interpolate_profiles(w, anchors)
        up = interpolate_profiles(w, air)
        for i, (day, t, h) in enumerate(block):
            dest = directory / f"{day}.npz"
            with dest.with_suffix(".part").open("wb") as fp:
                np.savez(
                    fp,
                    day=day,
                    issue=t,
                    lead=h,
                    surface=surface[i, h],
                    raw=raw[i, h],
                    air=up[i, h],
                    wet=w.surface[i, 0, :, 12:16],
                )
            dest.with_suffix(".part").replace(dest)
        if offset % (4 * batch) == 0 or offset + batch >= len(jobs):
            LOG.info(
                "%s through %d/%d in %.1fs",
                sample,
                min(offset + batch, len(jobs)),
                len(jobs),
                time.monotonic() - start,
            )
    manifest = {
        "cohort": sample,
        "code": sha(Path(__file__)),
        "frozen": {p.name: v for p, v in PINS.items()},
        "files": {f"{day}.npz": sha(directory / f"{day}.npz") for day, _, _ in jobs},
    }
    f = directory / "weather.json"
    contents = json.dumps(manifest, sort_keys=True, indent=1)
    if f.exists() and f.read_text() != contents:
        raise ValueError("Different weather in directory")
    f.write_text(contents)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("sample", choices=tracked_cases.SAMPLES)
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--batch", type=int, default=12)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run(a.root, a.sample, a.device, a.batch)
